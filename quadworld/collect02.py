"""Generate and resume local, independent A1 trajectories for QuadWorld stage 02."""

import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from datetime import datetime, timezone
from hashlib import sha256
import json
from pathlib import Path
import shutil
import time
from zipfile import ZIP_DEFLATED, ZipFile

import numpy as np
import psutil

from .pilot import write_json
from .sim import A1, EFFECT_BITS, ROOT, effect_schedule


def load_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def canonical(obj):
    return json.dumps(obj, sort_keys=True, ensure_ascii=False, allow_nan=False)


def file_hash(path):
    with path.open("rb") as handle:
        from hashlib import file_digest
        return file_digest(handle, "sha256").hexdigest()


def load_config(path):
    config = load_json(path)
    frozen_path = ROOT / config["stage01_config"]
    frozen = load_json(frozen_path)
    evidence = load_json(ROOT / "stage01/validated/summary.json")
    for name, digest in evidence["assets_sha256"].items():
        if file_hash(ROOT / name) != digest:
            raise ValueError(f"Frozen asset changed: {name}")
    if frozen != load_json(ROOT / "stage01/validated/config.json"):
        raise ValueError("Frozen configuration differs from the stage 01 validation copy")
    return config, frozen, dict(evidence["assets_sha256"], **{config["stage01_config"]: file_hash(frozen_path)})


def case_for(kind, slot, retry, config, pilot):
    held_out = kind == "unknown_combination"
    prefix = "pilot" if pilot else "formal"
    source = "unknown" if held_out else "known"
    seed = config["seed_bases"][f"{prefix}_{source}"] + slot + retry * 10000
    rng = np.random.default_rng(np.random.SeedSequence([seed, 1]))
    dt = 0.02

    def draw(key):
        return float(rng.uniform(*config[key]))

    def ticks(key):
        lo, hi = config[key]
        return int(rng.integers(lo, hi + 1))

    def effect(category, tick, duration, **values):
        return dict(kind=category, start_s=round(tick * dt, 2), duration_s=round(duration * dt, 2), **values)

    command = [draw("command_vx_mps"), draw("command_vy_mps"), draw("command_yaw_rad_s")]
    if rng.random() < 0.20:
        command[1:] = [0.0, 0.0]
    start = ticks("start_ticks")
    effects = []
    if kind == "push" or held_out:
        azimuth = rng.uniform(-np.pi, np.pi)
        vertical = 0.0
        if held_out:
            push_start = start + ticks_from(rng, config["combination"]["push_delay_ticks"])
            down_fraction = config["combination"]["push_down_fraction"]
        else:
            push_start = start
            down_fraction = config["push_down_fraction"]
        band = int(rng.choice(3, p=config["push_band_weights"]))
        if rng.random() < down_fraction:
            force = rng.uniform(*config["push_down_n_bands"][band])
            theta = np.deg2rad(draw("push_down_tilt_deg"))
            horizontal, vertical = force * np.sin(theta), -force * np.cos(theta)
        elif held_out:
            horizontal = float(rng.uniform(*config["combination"]["horizontal_force_n"]))
        else:
            horizontal = rng.uniform(*config["push_lateral_n_bands"][band])
        v = [float(horizontal * np.cos(azimuth)), float(horizontal * np.sin(azimuth)), float(vertical)]
        effects.append(effect("push", push_start, ticks("push_ticks"), force_world_n=v))
    if kind == "low_friction" or held_out:
        lo, hi = config["friction_mu"]
        mu = float(np.exp(rng.uniform(np.log(lo), np.log(hi))))
        effects.append(effect("low_friction", start, ticks("friction_ticks"), sliding_mu=mu))
    if kind == "torque_bias":
        band = int(rng.choice(3, p=config["bias_band_weights"]))
        magnitude = rng.uniform(*config["bias_nm_bands"][band])
        bias = np.zeros(12)
        bias[::3] = rng.choice([-1.0, 1.0]) * magnitude * rng.uniform(*config["bias_leg_multiplier"], size=4)
        effects.append(effect("torque_bias", start, ticks("bias_ticks"), bias_nm=bias.tolist()))
    effects.sort(key=lambda row: row["start_s"])
    return dict(kind=kind, command=command, effects=effects, seed=seed, source_group=f"a1-reset-{seed}",
                trajectory_id=f"{'p' if pilot else 'a'}{slot:05d}-r{retry}",
                slot=slot, attempt=retry)


def ticks_from(rng, bounds):
    return int(rng.integers(bounds[0], bounds[1] + 1))


def disturbance_evidence(a, case, sim):
    ticks = np.asarray(a.get("sim_control_index", []), dtype=int)
    effect, expected_wrench, bias, friction = effect_schedule(case, 300, sim.control_dt)
    bits = effect[ticks]
    if not len(ticks):
        return {"passed": False}
    np.testing.assert_array_equal(a["sim_effect_mask"], bits)
    np.testing.assert_array_equal(a["sim_disturbance_active"], bits != 0)
    np.testing.assert_allclose(a["sim_wrench_world"], expected_wrench[ticks], atol=1e-12)
    expected_nm = np.clip(a["sim_nominal_nm"] + bias[ticks], -sim.limit, sim.limit)
    np.testing.assert_allclose(a["sim_ctrl_nm"], expected_nm, atol=1e-10)
    np.testing.assert_allclose(a["sim_actual_nm"], expected_nm, atol=1e-10)
    nominal_mu = sim.original_friction[sim.floor, 0]
    expected_mu = np.where(np.isfinite(friction[ticks]), friction[ticks], nominal_mu)
    np.testing.assert_allclose(a["sim_floor_mu"], expected_mu, atol=1e-12)
    verified = {}
    for plan in case["effects"]:
        kind = plan["kind"]
        active = bits & EFFECT_BITS[kind] != 0
        samples = int(active.sum())
        proof = dict(steps=samples, passed=False)
        if kind == "push":
            w = a["sim_wrench_world"][active, :3]
            proof["impulse_world_ns"] = (w.sum(axis=0) * sim.physics_dt).tolist()
            proof["passed"] = bool(np.any(w))
        elif kind == "low_friction":
            mu = a["sim_foot_contact_mu"][active]
            mu = mu[np.isfinite(mu)]
            np.testing.assert_allclose(mu, plan["sliding_mu"], atol=1e-12)
            proof.update(contact_samples=len(mu), sliding_mu=plan["sliding_mu"], passed=bool(len(mu)))
        elif kind == "torque_bias":
            delta = np.abs(a["sim_actual_nm"] - a["sim_nominal_nm"])[active]
            maximum = float(delta.max(initial=0))
            proof.update(max_actual_delta_nm=maximum, passed=maximum > 0)
        verified[kind] = proof
    overlap = int(np.count_nonzero(bits == EFFECT_BITS["push"] | EFFECT_BITS["low_friction"]))
    passed = all(proof["passed"] for proof in verified.values())
    if case["kind"] == "unknown_combination":
        passed = passed and overlap > 0
    return dict(passed=passed, components=verified, overlap_steps=overlap)


def write_raw(path, arrays):
    # Per-episode ZIP with lightweight compression keeps both write time and random-access size low.
    temp = path.with_suffix(".partial")
    derived = {"label", "label_valid", "history_eligible", "future_state_30", "future_state_valid",
               "act_policy_input_270"}
    with ZipFile(temp, "w", compression=ZIP_DEFLATED, compresslevel=1) as archive:
        for name, values in arrays.items():
            if name not in derived:
                with archive.open(f"{name}.npy", "w") as member:
                    np.lib.format.write_array(member, values, allow_pickle=False)
    temp.replace(path)


def install_worker(settings, config, root, pilot):
    global SIM, FROZEN, DESIGN, OUTPUT, PILOT
    SIM, FROZEN, DESIGN, OUTPUT, PILOT = A1(), settings, config, root, pilot
    if SIM.control_dt != 0.02 or SIM.physics_dt != 0.005:
        raise ValueError("Controller timing drifted from stage 01")


def collect_slot(job):
    slot, kind = job
    results = []
    for attempt in range(DESIGN["max_replacements_per_slot"] + 1):
        case = case_for(kind, slot, attempt, DESIGN, PILOT)
        start = time.perf_counter()
        a, event, termination, controls = SIM.run(case, FROZEN, FROZEN["reference_height_m"])
        proof = disturbance_evidence(a, case, SIM)
        valid_windows = a["history_eligible"] & a["label_valid"].any(axis=1)
        accepted = termination != "system_anomaly" and proof["passed"] and bool(valid_windows.any())
        outcome = "instability" if event.onset is not None else ("normal" if kind == "normal" else "disturbed_stable")
        target = ("trajectories" if accepted else "rejected") + "/" + case["trajectory_id"] + ".npz"
        path = OUTPUT / target
        write_raw(path, a)
        row = dict(case, file=target, sha256=file_hash(path), bytes=path.stat().st_size,
                   accepted=accepted, evidence=proof, outcome=outcome, termination=termination,
                   event_onset_s=event.onset, event_confirmed_s=event.confirmed, event_cause=event.cause,
                   unconfirmed_tail_s=event.run_start if event.onset is None else None,
                   height_excursion_recovered_s=event.longest_recovered_excursion_s,
                   trajectory_duration_s=float(a["time_s"][-1]), control_updates=controls,
                   physics_steps=len(a.get("sim_end_s", [])), usable_anchors=int(valid_windows.sum()),
                   initial_pose_sha256=sha256(a["qpos"][0].tobytes()).hexdigest(),
                   max_tilt_deg=float(np.abs(a.get("sim_roll_pitch_deg", a["roll_pitch_deg"])).max()),
                   min_height_m=float(a.get("sim_height_m", a["height_m"]).min()),
                   worker_rss_bytes=psutil.Process().memory_info().rss, elapsed_s=time.perf_counter()-start)
        results.append(row)
        if accepted:
            break
    return results


def read_rows(path):
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def collect(config_file, out, workers, pilot):
    start = time.perf_counter()
    config, frozen, hashes = load_config(config_file)
    counts = config["pilot_counts"] if pilot else config["counts"]
    slots = [(idx, kind) for idx, kind in enumerate(kind for kind, count in counts.items() for _ in range(count))]
    order = np.random.default_rng(np.random.SeedSequence([config["split_seed"], 2])).permutation(len(slots))
    slots = [slots[i] for i in order]
    if not pilot:
        pilot_root = out.parent / "pilot"
        confirmation = load_json(pilot_root / "quality.json")
        if not confirmation["passed"] or not confirmation["pilot"]:
            raise ValueError("Formal collection requires completed small-batch validation")
        if load_json(pilot_root / "config.json")["design"] != config:
            raise ValueError("Formal sampling configuration differs from the validated pilot")
    manifest = dict(design=config, frozen=frozen, frozen_hashes=hashes, pilot=pilot, counts=counts)
    out.mkdir(parents=True, exist_ok=True)
    for folder in ("trajectories", "rejected"):
        (out / folder).mkdir(exist_ok=True)
    config_path = out / "config.json"
    if config_path.exists() and manifest != load_json(config_path):
        raise ValueError("The output directory already contains a different configuration")
    if not config_path.exists():
        write_json(config_path, manifest)
    runlog = out / "run.jsonl"
    rows = read_rows(runlog)
    rejected_ids = {row["trajectory_id"] for row in read_rows(out / "rejected.jsonl")}
    done = {row["slot"] for row in rows}
    if len(done) != len(rows) or any(not (out / row["file"]).is_file() for row in rows):
        raise ValueError("Incomplete or duplicated records in existing run log")
    pending = [job for job in slots if job[0] not in done]
    if pending and shutil.disk_usage(out).free < len(pending) * 1024 * 1024:
        raise OSError("Insufficient local free space for the remaining trajectories")
    with (out / "session.jsonl").open("a", encoding="utf-8", buffering=1) as session:
        session.write(canonical(dict(event="start", utc=datetime.now(timezone.utc).isoformat(),
                                     workers=workers, completed=len(rows), pending=len(pending))) + "\n")
        print(f"{out}: {len(rows)} complete, {len(pending)} pending, {workers} local CPU workers", flush=True)
        worker_args = (frozen, config, out, pilot)
        if pending:
            with ProcessPoolExecutor(max_workers=workers, initializer=install_worker, initargs=worker_args) as pool:
                with runlog.open("a", encoding="utf-8", buffering=1) as passed, (
                        out / "rejected.jsonl").open("a", encoding="utf-8", buffering=1) as rejected:
                    for attempts in pool.map(collect_slot, pending, chunksize=2):
                        for row in attempts:
                            if row["accepted"]:
                                passed.write(canonical(row) + "\n")
                            elif row["trajectory_id"] not in rejected_ids:
                                rejected.write(canonical(row) + "\n")
                                rejected_ids.add(row["trajectory_id"])
                        row = attempts[-1]
                        if not row["accepted"]:
                            raise RuntimeError(f"Repeated unusable trajectories at {row['slot']}")
                        rows.append(row)
                        if len(rows) % 100 == 0 or len(rows) == len(slots):
                            print(f"{len(rows)}/{len(slots)}  "
                                  f"{sum(r['control_updates'] for r in rows)} controls  "
                                  f"{sum(r['event_onset_s'] is not None for r in rows)} events  "
                                  f"{time.perf_counter()-start:.1f}s", flush=True)
    assert Counter(row["kind"] for row in rows) == counts
    controls = sum(row["control_updates"] for row in rows)
    physics = sum(row["physics_steps"] for row in rows)
    wall = time.perf_counter() - start
    summary = dict(tracks=len(rows), controls=controls, physics_steps=physics, counts=counts, workers=workers,
                   outcomes=dict(Counter(row["outcome"] for row in rows)),
                   terminations=dict(Counter(row["termination"] for row in rows)),
                   causes=dict(Counter(row["event_cause"] for row in rows if row["event_cause"])),
                   rejected_attempts=len(read_rows(out / "rejected.jsonl")),
                   last_session_wall_s=wall, controls_per_s=controls/wall if len(pending) == len(slots) else None,
                   raw_bytes=sum(row["bytes"] for row in rows),
                   sampled_per_worker_max_rss_bytes=max(row["worker_rss_bytes"] for row in rows))
    write_json(out / "summary.json", summary)
    print(canonical(summary), flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--config", type=Path, default=Path("configs/stage02.json"))
    cli.add_argument("--out", type=Path, required=True)
    cli.add_argument("--workers", type=int, default=6)
    cli.add_argument("--pilot", action="store_true")
    args = cli.parse_args()
    collect(args.config, args.out, args.workers, args.pilot)
