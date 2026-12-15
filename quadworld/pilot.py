"""Collect timestamped pilot trajectories and measure complete serial collection."""

import argparse
from collections import Counter
from datetime import datetime, timezone
from hashlib import sha256
from importlib.metadata import version
import json
import os
from pathlib import Path
import platform
import time

import numpy as np
import psutil

from .sim import A1, FEET, ROOT, WEIGHT_SHA256


def write_json(output, data):
    output.write_text(json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def measure(a, case, matched):
    interval = a["sim_disturbance_active"]
    if case["kind"] == "none":
        assert not np.any(interval)
        assert not np.any(a["sim_wrench_world"])
        return {}
    if not interval.any():
        return {"verified": False, "reason": "disturbance_window_not_reached"}
    sim_time = a["sim_start_s"]
    assert np.allclose(a["sim_ctrl_nm"], a["sim_actual_nm"], atol=1e-10)
    assert np.array_equal(interval, (sim_time >= case["start_s"] - 1e-9)
                          & (sim_time < case["start_s"] + case["duration_s"] - 1e-9))
    common = min(len(a["time_s"]), len(matched["time_s"]))
    before = a["time_s"][:common] <= case["start_s"] + 1e-9
    assert np.array_equal(a["qpos"][:common][before], matched["qpos"][:common][before])
    delta = np.linalg.norm(a["qpos"][:common, :3] - matched["qpos"][:common, :3], axis=1)
    proof = dict(active_physics_steps=int(interval.sum()), max_matched_position_delta_m=float(delta.max()))
    if case["kind"] == "push":
        assert np.allclose(a["sim_wrench_world"][interval, :3], case["force_world_n"])
        assert not np.any(a["sim_wrench_world"][~interval])
        applied = a["sim_wrench_world"][interval, :3]
        durations = (a["sim_end_s"] - a["sim_start_s"])[interval]
        proof["impulse_world_ns"] = (applied * durations[:, None]).sum(axis=0).tolist()
        proof["verified"] = bool(np.any(applied) and delta.max() > 0)
    elif case["kind"] == "low_friction":
        mu = a["sim_foot_contact_mu"][interval]
        mu = mu[np.isfinite(mu)]
        baseline = matched["sim_foot_contact_mu"]
        baseline = baseline[np.isfinite(baseline)]
        proof.update(loaded_foot_contacts=int(len(mu)), contact_mu=np.unique(mu).tolist(),
                     baseline_contact_mu=np.unique(baseline).tolist())
        proof["verified"] = bool(len(mu) and len(baseline) and np.allclose(mu, case["sliding_mu"])
                                 and mu.max() < baseline.min() and delta.max() > 0)
    elif case["kind"] == "torque_bias":
        nominal = a["sim_nominal_nm"]
        actual = a["sim_actual_nm"]
        expected = nominal + interval[:, None] * np.asarray(case["bias_nm"])
        assert np.allclose(np.clip(expected, -33.5, 33.5), actual)
        proof["max_actuator_difference_nm"] = float(np.abs(actual - nominal).max())
        proof["verified"] = bool(proof["max_actuator_difference_nm"] > 0 and delta.max() > 0)
    return proof


def run(settings_path, output):
    process = psutil.Process()
    start = time.perf_counter()
    settings = json.loads(settings_path.read_text(encoding="utf-8"))
    output.mkdir(parents=True, exist_ok=False)
    (output / "trajectories").mkdir()
    write_json(output / "config.json", settings)
    sim = A1()
    assert sim.control_dt == 0.02
    assert np.allclose(np.asarray(settings["horizons_s"]) / sim.control_dt, [10, 25, 50])
    nominal_cases = [dict(group, kind="none", id="normal") for group in settings["groups"]]
    reference_height = settings.get("reference_height_m")
    if reference_height is None:
        heights = []
        for case in nominal_cases:
            data, _, reason, _ = sim.run(case, settings, 0.27)
            assert reason == "normal_timeout"
            heights.extend(data["height_m"][data["time_s"] >= settings["reference_start_s"]])
        reference_height = float(np.median(heights))
    print(f"reference_height_m={reference_height:.9f}", flush=True)
    rows, max_rss = [], process.memory_info().rss
    collection_start = time.perf_counter()
    with (output / "run.jsonl").open("w", encoding="utf-8") as log:
        for group, baseline_case in zip(settings["groups"], nominal_cases):
            matched = None
            cases = [baseline_case] + [dict(group, **spec) for spec in settings["disturbances"]]
            for case in cases:
                tic = time.perf_counter()
                a, event, reason, steps = sim.run(case, settings, reference_height)
                if case["kind"] == "none" and reason == "normal_timeout":
                    matched = a
                if reason == "system_anomaly":
                    proof = {"verified": False, "reason": "system_anomaly"}
                    label = "system_anomaly"
                elif matched is None:
                    proof = {"verified": False, "reason": "normal_reference_failed"}
                    label = "disturbance_unverified"
                else:
                    proof = measure(a, case, matched)
                    if reason == "physical_instability":
                        label = "instability"
                    elif case["kind"] == "none":
                        label = "normal"
                    elif proof["verified"]:
                        label = "disturbed_stable"
                    else:
                        label = "disturbance_unverified"
                name = f'{case["seed"]}_{case["id"]}'
                data_path = output / "trajectories" / f"{name}.npz"
                np.savez_compressed(data_path, **a)
                eligible = a["history_eligible"][:, None] & a["label_valid"]
                after_startup = a["time_s"] >= settings["reference_start_s"]
                if not after_startup.any():
                    after_startup = np.ones(len(a["time_s"]), bool)
                row = dict(case, trajectory_id=name, file=data_path.relative_to(output).as_posix(),
                           sha256=sha256(data_path.read_bytes()).hexdigest(), termination=reason,
                           outcome=label, control_updates=steps, physics_steps=len(a.get("sim_end_s", [])),
                           trajectory_duration_s=float(a["time_s"][-1]),
                           event_onset_s=event.onset, event_confirmed_s=event.confirmed, event_cause=event.cause,
                           unconfirmed_tail_s=event.run_start if event.onset is None else None,
                           longest_recovered_excursion_s=event.longest_recovered_excursion_s,
                           min_height_m=float(a.get("sim_height_m", a["height_m"]).min()),
                           max_tilt_deg=float(np.abs(a.get("sim_roll_pitch_deg", a["roll_pitch_deg"])).max()),
                           mean_forward_mps=float(a["body_linear_mps"][after_startup, 0].mean()),
                           mean_yaw_rate_rad_s=float(a["input_45"][after_startup, 5].mean()),
                           positive_counts=(eligible & (a["label"] == 1)).sum(axis=0).tolist(),
                           negative_counts=(eligible & (a["label"] == 0)).sum(axis=0).tolist(),
                           evidence=proof, wall_s=time.perf_counter() - tic, bytes=data_path.stat().st_size)
                rows.append(row)
                max_rss = max(max_rss, process.memory_info().rss)
                log.write(json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n")
                log.flush()
                print(f"{name:<16} {label:<17} {steps:>3} controls "
                      f"tilt={row['max_tilt_deg']:.1f} end={row['trajectory_duration_s']:.3f} "
                      f"cause={event.cause} {row['wall_s']:.3f}s", flush=True)
    wall = time.perf_counter() - collection_start
    steps = sum(row["control_updates"] for row in rows)
    bytes_written = sum(row["bytes"] for row in rows)
    mem = process.memory_info()
    model_files = {p.relative_to(ROOT).as_posix(): sha256(p.read_bytes()).hexdigest()
                   for p in sorted((ROOT / "assets").rglob("*")) if p.is_file()}
    summary = dict(
        started_utc=datetime.fromtimestamp(time.time() - (time.perf_counter() - start), timezone.utc).isoformat(),
        package_versions={p: version(p) for p in ["mujoco", "numpy", "torch", "PyYAML", "psutil"]},
        platform=platform.platform(), cpu=platform.processor() or os.environ.get("PROCESSOR_IDENTIFIER", platform.machine()),
        logical_cpus=psutil.cpu_count(), physical_cpus=psutil.cpu_count(logical=False),
        host_ram_bytes=psutil.virtual_memory().total,
        policy_device="cpu", torch_threads=1, renderer=False,
        input_dt_s=sim.control_dt, physics_dt_s=sim.physics_dt,
        pd_updates_per_policy=sim.decimation, joints=sim.names, feet=FEET,
        weight_sha256=WEIGHT_SHA256, assets_sha256=model_files,
        horizon_control_steps=[10, 25, 50], reference_height_m=reference_height,
        height_threshold_m=reference_height * settings["boundary"]["height_fraction"],
        outcomes=dict(Counter(row["outcome"] for row in rows)),
        event_causes=dict(Counter(row["event_cause"] for row in rows if row["event_cause"])),
        control_updates=steps, physics_steps=sum(row["physics_steps"] for row in rows),
        control_updates_per_wall_second=steps / wall, physics_steps_per_wall_second=sum(
            row["physics_steps"] for row in rows
        ) / wall,
        sim_seconds_per_wall_second=sum(row["trajectory_duration_s"] for row in rows) / wall,
        collection_wall_s=wall, total_wall_s=time.perf_counter() - start,
        rss_after_episodes_sampled_max_bytes=max_rss, peak_working_set_bytes=getattr(mem, "peak_wset", None),
        trajectory_bytes=bytes_written,
        estimated_1m_control_updates_wall_s=wall * 1_000_000 / steps,
        estimated_1m_control_updates_trajectory_bytes=bytes_written * 1_000_000 / steps,
    )
    write_json(output / "summary.json", summary)
    print(json.dumps(summary, ensure_ascii=False), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    run(args.config, args.out)


if __name__ == "__main__":
    main()
