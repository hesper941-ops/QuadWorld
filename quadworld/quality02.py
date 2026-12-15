"""Audit persisted rollouts and create a compact index of targets and valid anchors."""

import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from functools import partial
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from .collect02 import case_for, canonical, disturbance_evidence, file_hash, load_json, read_rows
from .labels import classify
from .pilot import write_json
from .sim import A1
from .verify import boundary_examples, check_event


def compile_index(times, x, event_time, tail_time, frozen, dt=0.02):
    horizon_steps = np.rint(np.asarray(frozen["horizons_s"]) / dt).astype(int)
    physical_dt = dt / 4
    phys_ticks = np.rint(times / physical_dt).astype(int)
    assert np.allclose(times, phys_ticks * physical_dt, rtol=0, atol=1e-8)
    grid = phys_ticks % 4 == 0
    future_ticks = phys_ticks[:, None] + horizon_steps * 4
    event = None if event_time is None else round(event_time / physical_dt)
    tail = None if tail_time is None else round(tail_time / physical_dt)
    if event is None:
        pre_event = np.ones(len(times), dtype=bool)
        negative = future_ticks <= phys_ticks[-1]
        if tail is not None:
            negative &= future_ticks < tail
        positive = np.zeros_like(negative)
    else:
        pre_event = phys_ticks < event
        negative = future_ticks < event
        positive = future_ticks >= event
    length = frozen["history_frames"]
    starts = np.arange(len(times)) - length + 1
    in_range = starts >= 0
    joint_finite = np.isfinite(x).all(axis=1)
    bad_window = np.r_[0, np.cumsum(~joint_finite)]
    has_nonfinite = (bad_window[1:] - bad_window[starts.clip(min=0)]) > 0
    # No edge can span a gap, duplicate tick, off-grid point or different NPZ file.
    bad_edges = np.r_[0, np.cumsum(np.diff(phys_ticks) != 4)]
    has_gap = (bad_edges - bad_edges[starts.clip(min=0)]) > 0
    history = grid & pre_event & in_range & ~has_gap & ~has_nonfinite
    if tail is not None and event is None:
        history &= phys_ticks < tail
    target = np.searchsorted(phys_ticks, future_ticks)
    bounded_target = target.clip(max=len(times) - 1)
    has_target_time = phys_ticks[bounded_target] == future_ticks
    future_contiguous = (bad_edges[bounded_target] == bad_edges[:, None]) & has_target_time
    label_valid = (positive | (negative & future_contiguous)) & (grid & pre_event)[:, None]
    result_y = np.where(history[:, None] & label_valid, positive.astype(np.int8), np.int8(-1))
    target_valid = has_target_time & history[:, None]
    target_valid &= joint_finite[bounded_target]
    target_index = np.where(target_valid, target, -1).astype(np.int32)
    rejection = dict(off_grid=int((~grid).sum()), at_or_after_event=int((grid & ~pre_event).sum()),
                     short_history=int((grid & pre_event & ~in_range).sum()),
                     discontinuous_history=int((grid & pre_event & in_range & has_gap).sum()),
                     nonfinite_history=int((grid & pre_event & in_range & has_nonfinite).sum()),
                     unconfirmed_tail_anchor=int((grid & (phys_ticks >= tail)).sum()) if event is None and tail is not None else 0,
                     censored_negative_gaps=int((history[:, None] & negative & ~future_contiguous).sum()),
                     all_class_horizons_censored=int((history & ~label_valid.any(axis=1)).sum()),
                     cross_episode_windows_constructed=0)
    return dict(label=result_y, label_valid=result_y != -1, history_eligible=history,
                future_state_index=target_index, future_state_valid=target_valid), rejection


def tail_from_raw(a, frozen, limit):
    z = np.r_[a["height_m"][0], a["sim_height_m"]]
    angles = np.vstack((a["roll_pitch_deg"][:1], a["sim_roll_pitch_deg"]))
    times = np.r_[0.0, a["sim_end_s"]]
    current = []
    for exceeded in (z < limit, np.abs(angles).max(axis=1) > frozen["boundary"]["angle_deg"]):
        if exceeded[-1]:
            safe = np.flatnonzero(~exceeded)
            current.append(times[safe[-1] + 1] if len(safe) else times[0])
    return float(min(current)) if current else None


def ticks_assert(a, row, sim, cfg):
    x = a["input_45"]
    times = a["time_s"]
    controls = row["control_updates"]
    physics = row["physics_steps"]
    assert x.shape == (controls + 1, 45) and len(times) == len(x)
    np.testing.assert_allclose(times[:-1], np.arange(controls) * sim.control_dt, rtol=0, atol=1e-8)
    assert np.all(np.diff(times) > 0) and np.isclose(times[-1], row["trajectory_duration_s"])
    assert len(a["sim_start_s"]) == physics
    np.testing.assert_allclose(a["sim_start_s"], np.arange(physics) * sim.physics_dt, rtol=0, atol=1e-8)
    np.testing.assert_allclose(a["sim_end_s"], np.arange(1, physics + 1) * sim.physics_dt, rtol=0, atol=1e-8)
    np.testing.assert_array_equal(a["sim_control_index"], np.arange(physics) // sim.decimation)
    np.testing.assert_array_equal(a["sim_substep"], np.arange(physics) % sim.decimation)
    assert a["act_substeps"].sum() == physics and np.isclose(a["sim_end_s"][-1], times[-1])
    np.testing.assert_array_equal(x[0, 30:42], 0)
    np.testing.assert_array_equal(x[1:, 30:42], a["act_action_12"])
    np.testing.assert_allclose(x[:, 42:], np.broadcast_to(row["command"], (len(x), 3)), atol=1e-7)
    np.testing.assert_allclose(x[:, 6:18], a["qpos"][:, sim.qadr], atol=1e-7)
    np.testing.assert_allclose(x[:, 18:30], a["qvel"][:, sim.vadr], atol=1e-6)
    np.testing.assert_allclose(np.linalg.norm(x[:, :3], axis=1), 1, atol=1e-7)
    np.testing.assert_allclose(a["act_target_rad"],
                               sim.default + a["act_action_12"] * sim.cfg["action_scale"], atol=1e-8)
    assert np.isfinite(x).all()
    limit = cfg["reference_height_m"] * cfg["boundary"]["height_fraction"]
    check_event(a, row, cfg, dict(physics_dt_s=sim.physics_dt, height_threshold_m=limit))
    if row["termination"] == "normal_timeout":
        assert tail_from_raw(a, cfg, limit) == row["unconfirmed_tail_s"]
    evidence = disturbance_evidence(a, row, sim)
    assert evidence == row["evidence"] and evidence["passed"]


def splitting_input_audit(root, manifest, rows):
    assert Counter(row["kind"] for row in rows) == manifest["counts"]
    for field in ("trajectory_id", "slot", "seed", "source_group", "initial_pose_sha256"):
        assert len(set(row[field] for row in rows)) == len(rows), f"duplicate {field}"
    assert len({row["sha256"] for row in rows}) == len(rows)
    for row in rows:
        case = case_for(row["kind"], row["slot"], row["attempt"], manifest["design"], manifest["pilot"])
        assert all(row[k] == v for k, v in case.items())
    pilot_path = root.parent / "pilot/run.jsonl"
    if not manifest["pilot"]:
        pilot = read_rows(pilot_path)
        for key in ("source_group", "seed", "initial_pose_sha256"):
            assert not {r[key] for r in pilot} & {r[key] for r in rows}, f"Pilot overlap {key}"
    groups = {row["seed"] for row in rows}
    frozen_seeds = {g["seed"] for g in manifest["frozen"]["groups"]}
    phase01 = read_rows(Path("stage01/calibration/run.jsonl"))
    assert not groups & (frozen_seeds | {row["seed"] for row in phase01})


def check_reused_simulator(sim, root, rows, cfg):
    frozen_root = Path("stage01/validated")
    legacy_rows = read_rows(frozen_root / "run.jsonl")
    legacy = [next(row for row in legacy_rows if row["trajectory_id"] == name)
              for name in ("53_normal", "53_pushDown1400")]
    for row in legacy:
        current, *_ = sim.run(row, cfg, cfg["reference_height_m"])
        with np.load(frozen_root / row["file"], allow_pickle=False) as old:
            for key in old.files:
                np.testing.assert_array_equal(current[key], old[key], err_msg=f"Stage 01: {key}")
    normal = next(row for row in rows if row["kind"] == "normal")
    for kind in ("push", "low_friction", "torque_bias", "unknown_combination"):
        perturbed = next(row for row in rows if row["kind"] == kind)
        sim.run(perturbed, cfg, cfg["reference_height_m"])
        restored, *_ = sim.run(normal, cfg, cfg["reference_height_m"])
        with np.load(root / normal["file"], allow_pickle=False) as raw:
            for key in raw.files:
                np.testing.assert_array_equal(restored[key], raw[key], err_msg=f"Reset after {kind}: {key}")
    return dict(stage01_exact_array_replays=[row["trajectory_id"] for row in legacy],
                reset_reference=normal["trajectory_id"], verified_reset_conditions=4)


def cleaning_examples(frozen):
    times = np.arange(100) * .02
    x = np.zeros((100, 45))
    x[30, 0] = np.nan
    a, rejected = compile_index(times, x, None, None, frozen)
    assert not a["history_eligible"][30:55].any() and a["history_eligible"][55]
    assert rejected["nonfinite_history"] == 25
    times = np.delete(times, 30)
    a, rejected = compile_index(times, np.zeros((99, 45)), None, None, frozen)
    assert not a["history_eligible"][30:54].any() and a["history_eligible"][54]
    assert a["history_eligible"][24] and a["label"][24, 0] == -1
    assert rejected["discontinuous_history"] == 24
    return ["nonfinite_history_excluded", "control_gap_history_excluded", "negative_horizon_censored_at_gap"]


def measured_coverage(rows):
    commands = np.asarray([row["command"] for row in rows])
    started = []
    intervals = []
    magnitudes = []
    vertical = Counter()
    mu = []
    bias = []
    for row in rows:
        for effect in row["effects"]:
            started.append(effect["start_s"])
            intervals.append(effect["duration_s"])
            if effect["kind"] == "push":
                force = effect["force_world_n"]
                magnitudes.append(float(np.linalg.norm(force)))
                vertical[row["kind"] + ("_downward" if force[2] < 0 else "_horizontal")] += 1
            elif effect["kind"] == "low_friction":
                mu.append(effect["sliding_mu"])
            elif effect["kind"] == "torque_bias":
                bias.extend(value for value in effect["bias_nm"] if value)
    return dict(distinct_initial_poses=len({row["initial_pose_sha256"] for row in rows}),
                distinct_commands=len({tuple(row["command"]) for row in rows}),
                min_command=commands.min(axis=0).tolist(), max_command=commands.max(axis=0).tolist(),
                positive_yaw_commands=int((commands[:, 2] > 0).sum()),
                negative_yaw_commands=int((commands[:, 2] < 0).sum()),
                disturbance_start_range_s=[min(started), max(started)],
                disturbance_duration_range_s=[min(intervals), max(intervals)],
                push_force_magnitude_range_n=[min(magnitudes), max(magnitudes)],
                push_direction_counts=vertical, friction_range=[min(mu), max(mu)],
                signed_bias_range_nm=[min(bias), max(bias)])


def audit_episode(row, root, cfg, sim):
    path = root / row["file"]
    if file_hash(path) != row["sha256"]:
        raise ValueError(f"Corrupted file: {path}")
    with np.load(path, allow_pickle=False) as archive:
        a = dict(archive)
    ticks_assert(a, row, sim, cfg)
    times = a["time_s"]
    event, tail = row["event_onset_s"], row["unconfirmed_tail_s"]
    block, cleaning = compile_index(times, a["input_45"], event, tail, cfg)
    boundary = SimpleNamespace(onset=event, run_start=tail)
    y, _, h, truth, truth_mask = classify(times, a["on_control_grid"], a["input_45"][:, :30],
                                           boundary, cfg["horizons_s"], cfg["history_frames"])
    np.testing.assert_array_equal(block["history_eligible"], h)
    np.testing.assert_array_equal(block["label"], np.where(h[:, None], y, -1))
    np.testing.assert_array_equal(block["future_state_valid"], truth_mask)
    np.testing.assert_array_equal(a["input_45"][block["future_state_index"][truth_mask], :30], truth[truth_mask])
    anchors = block["label_valid"].any(axis=1)
    assert row["usable_anchors"] == int(anchors.sum())
    cleaning["usable_anchors"] = int(anchors.sum())
    return block, cleaning


def audit(root):
    start = time.perf_counter()
    manifest = load_json(root / "config.json")
    cfg = manifest["frozen"]
    rows = read_rows(root / "run.jsonl")
    splitting_input_audit(root, manifest, rows)
    sim = A1()
    offset = [0]
    blocks = []
    totals = Counter()
    by_kind = {}
    threads = 1 if manifest["pilot"] else 4
    verify_one = partial(audit_episode, root=root, cfg=cfg, sim=sim)
    with ThreadPoolExecutor(max_workers=threads) as pool:
        for n, (row, (block, cleaning)) in enumerate(zip(rows, pool.map(verify_one, rows)), 1):
            blocks.append(block)
            offset.append(offset[-1] + len(block["label"]))
            totals.update(cleaning)
            kind = by_kind.setdefault(row["kind"], Counter())
            kind.update(trajectories=1, independent_events=int(row["event_onset_s"] is not None),
                        controls=row["control_updates"],
                        covered_components=sum(v["passed"] for v in row["evidence"]["components"].values()),
                        overlap_physics_steps=row["evidence"]["overlap_steps"])
            kind.update({row["outcome"]: 1})
            if n % 1000 == 0:
                print(f"audited {n}/{len(rows)} raw trajectories", flush=True)
    if manifest["pilot"]:
        assert by_kind["normal"]["normal"] == manifest["counts"]["normal"]
        for kind in ("push", "torque_bias"):
            assert by_kind[kind]["instability"] > 0 and by_kind[kind]["disturbed_stable"] > 0
        assert by_kind["unknown_combination"]["overlap_physics_steps"] > 0
    built = {key: np.concatenate([block[key] for block in blocks]) for key in blocks[0]}
    np.savez_compressed(root / "targets.npz", **built, episode_offsets=np.asarray(offset, dtype=np.int64),
                        episode_ids=np.asarray([row["trajectory_id"] for row in rows]))
    values = built["label"]
    reuse = check_reused_simulator(sim, root, rows, cfg)
    result = dict(passed=True, pilot=manifest["pilot"], audited_trajectories=len(rows), audit_threads=threads,
                  first_step_history_and_target_audit=True, raw_checksum_audit=True,
                  known_unknown_generation_audit=True, by_kind=by_kind, cleaning=totals,
                  measured_coverage=measured_coverage(rows),
                  horizon_positive=(values == 1).sum(axis=0).tolist(),
                  horizon_negative=(values == 0).sum(axis=0).tolist(),
                  horizon_unknown_at_usable_anchors=(values[(values != -1).any(axis=1)] == -1).sum(axis=0).tolist(),
                  state_targets=built["future_state_valid"].sum(axis=0).tolist(),
                  rule_edge_checks=boundary_examples() + cleaning_examples(cfg), simulator_compatibility=reuse,
                  elapsed_s=time.perf_counter()-start)
    pending = root / "quality.partial"
    write_json(pending, result)
    pending.replace(root / "quality.json")
    print(canonical(result), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run_dir", type=Path)
    audit(parser.parse_args().run_dir)
