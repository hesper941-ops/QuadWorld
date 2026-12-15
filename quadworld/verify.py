"""Reopen saved trajectories and independently validate timing, actions and labels."""

import argparse
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path

import numpy as np

from .labels import Boundary, classify
from .pilot import measure, write_json
from .sim import A1


def boundary_examples():
    dt = 0.005
    time = np.arange(1201) * dt
    grid = np.isclose(time % 0.02, 0, atol=1e-9) | np.isclose(time % 0.02, 0.02, atol=1e-9)
    state = np.zeros((len(time), 30), np.float32)
    # A recovered excursion followed by a different condition cannot confirm a sustained event.
    transient = Boundary(45, 0.14, 0.1)
    for i, t in enumerate(time[:31]):
        transient.update(t, 0.13 if 12 <= i < 24 else 0.25, [46 if i < 12 else 0, 0], False)
    assert transient.onset is None and transient.run_start is None
    assert np.isclose(transient.longest_recovered_excursion_s, 0.06)
    # Exactly H is positive. An event at the observation timestamp excludes the sample.
    event = Boundary(45, 0.14, 0.1)
    event.update(5.50, 0.25, [0, 0], True)
    assert event.onset == event.confirmed == 5.50
    label, valid, history, *_ = classify(time, grid, state, event, [0.2, 0.5, 1], 25)
    assert label[1000].tolist() == [0, 1, 1] and valid[1000].all()
    assert not history[1100] and not valid[1100].any()
    # An ordinary timeout supports only the fully observed horizons.
    timeout = Boundary(45, 0.14, 0.1)
    label, *_ = classify(time[:1121], grid[:1121], state[:1121], timeout, [0.2, 0.5, 1], 25)
    assert label[1000].tolist() == [0, 0, -1]
    # Censor the unconfirmed tail even for a horizon ending before timeout.
    timeout.update(5.50, 0.13, [0, 0], False)
    label, *_ = classify(time[:1121], grid[:1121], state[:1121], timeout, [0.2, 0.5, 1], 25)
    assert label[1000].tolist() == [0, -1, -1]
    return ["short_separate_excursions", "immediate_trunk_contact", "inclusive_horizon",
            "exclude_at_event_onset", "normal_timeout_censoring", "unconfirmed_tail_censoring"]


def check_event(a, row, config, summary):
    dt = summary["physics_dt_s"]
    at = a["sim_end_s"]
    boundary = config["boundary"]
    duration_steps = round(boundary["duration_s"] / dt)
    candidates = []
    for cause, exceeded in (
        ("attitude", np.max(np.abs(a["sim_roll_pitch_deg"]), axis=1) > boundary["angle_deg"]),
        ("height", a["sim_height_m"] < summary["height_threshold_m"]),
    ):
        changes = np.diff(np.r_[False, exceeded, False].astype(np.int8))
        for start, stop in zip(np.flatnonzero(changes == 1), np.flatnonzero(changes == -1)):
            if stop - start > duration_steps:
                candidates.append((at[start + duration_steps], at[start], cause))
    hits = at[a["sim_trunk_contact"]]
    if len(hits):
        candidates.append((hits[0], hits[0], "trunk_contact"))
    if candidates:
        confirmed, onset, cause = min(candidates)
        assert np.isclose(row["event_onset_s"], onset) and np.isclose(row["event_confirmed_s"], confirmed)
        assert np.isclose(a["time_s"][-1], confirmed) and row["event_cause"] == cause
        assert row["termination"] == "physical_instability"
    else:
        assert row["event_onset_s"] is None and row["termination"] == "normal_timeout"
        assert np.isclose(a["time_s"][-1], config["episode_s"])


def check_labels(a, row, config):
    times = a["time_s"]
    event = row["event_onset_s"]
    tail = row["unconfirmed_tail_s"]
    eps = 1e-9
    points = {round(float(t), 8): i for i, t in enumerate(times)}
    examples = {}
    for i, (t, grid) in enumerate(zip(times, a["on_control_grid"])):
        pre_event = event is None or t < event - eps
        eligible = grid and pre_event and i >= config["history_frames"] - 1
        eligible = eligible and (tail is None or t < tail - eps)
        assert a["history_eligible"][i] == eligible
        for j, h in enumerate(config["horizons_s"]):
            deadline = t + h
            expected = -1
            if grid and pre_event:
                if event is not None and deadline + eps >= event:
                    expected = 1
                elif deadline <= times[-1] + eps and (tail is None or deadline < tail - eps):
                    expected = 0
            assert a["label"][i, j] == expected
            assert a["label_valid"][i, j] == (expected != -1)
            target = points.get(round(float(deadline), 8))
            state_valid = eligible and target is not None
            assert a["future_state_valid"][i, j] == state_valid
            if state_valid:
                np.testing.assert_array_equal(a["future_state_30"][i, j], a["input_45"][target, :30])
            else:
                assert np.isnan(a["future_state_30"][i, j]).all()
        labels = a["label"][i].tolist()
        if eligible and labels not in ([0, 0, 0], [-1, -1, -1]):
            examples.setdefault(str(labels), round(float(t), 6))
    return examples


def verify(root):
    config = json.loads((root / "config.json").read_text(encoding="utf-8"))
    summary = json.loads((root / "summary.json").read_text(encoding="utf-8"))
    rows = [json.loads(line) for line in (root / "run.jsonl").read_text(encoding="utf-8").splitlines()]
    sim = A1()
    counts = Counter()
    examples = {}
    max_gaps = []
    matched = {}
    for row in rows:
        path = root / row["file"]
        assert sha256(path.read_bytes()).hexdigest() == row["sha256"]
        with np.load(path, allow_pickle=False) as archive:
            a = dict(archive)
        x = a["input_45"]
        assert (len(x), 45) == x.shape and np.isfinite(x).all()
        np.testing.assert_allclose(x[:, 42:45], np.broadcast_to(row["command"], x[:, 42:45].shape), atol=1e-7)
        np.testing.assert_allclose(np.linalg.norm(x[:, :3], axis=1), 1, atol=1e-7)
        np.testing.assert_allclose(x[:, 6:18], a["qpos"][:, sim.qadr], atol=1e-7)
        np.testing.assert_allclose(x[:, 18:30], a["qvel"][:, sim.vadr], atol=1e-6)
        controls = len(a["act_action_12"])
        assert len(x) == controls + 1 and controls == row["control_updates"]
        np.testing.assert_array_equal(x[0, 30:42], 0)
        np.testing.assert_array_equal(x[1:, 30:42], a["act_action_12"])
        times = a["time_s"]
        assert a["on_control_grid"][:-1].all() and np.all(np.diff(times) > 0)
        dt = sim.control_dt
        max_gaps.append(np.max(np.abs(times[:-1] - dt * np.arange(controls))))
        np.testing.assert_allclose(times[:-1], dt * np.arange(controls), atol=1e-8)
        nominal_times = dt * a["sim_control_index"] + sim.physics_dt * a["sim_substep"]
        np.testing.assert_allclose(a["sim_start_s"], nominal_times, atol=1e-8)
        np.testing.assert_allclose(a["sim_end_s"] - a["sim_start_s"], sim.physics_dt, atol=1e-8)
        assert a["act_substeps"].sum() == row["physics_steps"]
        assert np.isclose(a["sim_end_s"][-1], times[-1])
        per_obs = np.c_[x[:-1, 3:6] * 0.25, x[:-1, :3], x[:-1, 42:45] * [2, 2, 0.25],
                        x[:-1, 6:18] - sim.default, x[:-1, 18:30] * 0.05, x[:-1, 30:42]]
        padded = np.vstack((np.zeros((5, 45)), np.clip(per_obs, -100, 100)))
        packed = np.asarray([padded[i:i + 6].flatten() for i in range(controls)])
        np.testing.assert_allclose(a["act_policy_input_270"], packed, atol=1e-7)
        np.testing.assert_allclose(a["act_target_rad"],
                                   sim.default + a["act_action_12"] * sim.cfg["action_scale"], atol=1e-8)
        np.testing.assert_allclose(a["act_action_12"], np.clip(a["act_policy_raw_12"], -100, 100))
        np.testing.assert_allclose(a["sim_actual_nm"], a["sim_ctrl_nm"], atol=1e-10)
        if row["kind"] == "none":
            matched[row["seed"]] = a
        else:
            assert measure(a, row, matched[row["seed"]])["verified"]
        check_event(a, row, config, summary)
        example = check_labels(a, row, config)
        if row["outcome"] not in examples:
            examples[row["outcome"]] = {"trajectory": row["trajectory_id"], "t_by_label_vector_s": example}
        counts[row["outcome"]] += 1
    assert counts == Counter(summary["outcomes"])
    assert all(counts[name] for name in ["normal", "disturbed_stable", "instability"])

    # Exercise resets after each perturbation with an exact observed normal reference.
    baseline = rows[0]
    for disturbance in config["disturbances"]:
        case = dict(config["groups"][0], **disturbance)
        sim.run(case, config, summary["reference_height_m"])
        restored, *_ = sim.run(baseline, config, summary["reference_height_m"])
        for key, expected in matched[baseline["seed"]].items():
            np.testing.assert_array_equal(restored[key], expected)
    result = dict(passed=True, trajectories=len(rows), counts=dict(counts),
                  verified_resets=len(config["disturbances"]),
                  max_control_grid_error_s=float(max(max_gaps)),
                  rule_edge_checks=boundary_examples(), actual_label_examples=examples)
    write_json(root / "verification.json", result)
    print(json.dumps(result, ensure_ascii=False))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("run_dir", type=Path)
    verify(cli.parse_args().run_dir)
