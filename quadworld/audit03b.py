"""Independently check 03B predictions against frozen trajectory files and masks."""

import argparse
from collections import Counter
from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path

import numpy as np
from sklearn.metrics import average_precision_score, precision_recall_curve

from .baseline_cache import count_labels, digest, read_json, write_csv, write_json
from .data02 import csv_rows


def require(test, message):
    if not test:
        raise ValueError(message)


def check_training(root, records, targets, freeze):
    epochs = csv_rows(root / "epochs.csv")
    require(len(epochs) == 180, "Incomplete train history")
    train = read_json(root / "train_episodes.json")
    weights = read_json(root / "class_weights.json")
    training_rows = [r for r in records if r["split"] == "train"]
    require(train["ids"] == [r["trajectory_id"] for r in training_rows], "Train membership changed")
    counts = np.zeros((3, 2), dtype=np.int64)
    kept_events = np.zeros(3, dtype=np.int64)
    for row in training_rows:
        episode = int(row["raw_index"])
        start, end = targets["episode_offsets"][episode:episode + 2]
        valid = targets["label_valid"][start:end].any(axis=1)
        phase = int.from_bytes(sha256(row["trajectory_id"].encode()).digest()[:4], "little") % 5
        labels = targets["label"][start:end][valid][phase::5]
        counts += count_labels(labels)
        kept_events += (labels == 1).any(axis=0)
    np.testing.assert_array_equal(kept_events, [927] * 3)
    np.testing.assert_array_equal(counts, weights["counts"])
    np.testing.assert_allclose(counts.sum(axis=1, keepdims=True) / (2 * counts), weights["weights"], rtol=1e-6)
    require(train["anchors"] == counts[0].sum() == 139736, "Train anchor count mismatch")
    combinations = {(model, seed) for model in ("classifier", "forecast", "auxiliary")
                    for seed in [2027, 2028, 2029]}
    require(len(freeze["models"]) == 9 and {(r["model"], r["seed"]) for r in freeze["models"]} == combinations,
            "Model inventory mismatch")
    resources = []
    for model in freeze["models"]:
        name, seed = model["model"], model["seed"]
        rows = [r for r in epochs if r["model"] == name and int(r["seed"]) == seed]
        require([int(r["epoch"]) for r in rows] == list(range(1, 21)), "Incomplete epoch sequence")
        if name == "forecast":
            best = min(rows, key=lambda r: float(r["val_mse"]))
        else:
            best = max(rows, key=lambda r: float(r["val_ap_1s"]))
        require(int(best["epoch"]) == model["best_epoch"], "Checkpoint selection mismatch")
        require(digest(root / model["weights"]) == model["weights_sha256"], "Weight file changed")
        require(model["causal_check"], "Causality check missing")
        resources.append(dict(model=name, seed=seed, best_epoch=model["best_epoch"],
                              best_ap=best["val_ap_1s"], best_mse=best["val_mse"],
                              train_s=sum(float(r["train_s"]) for r in rows),
                              validation_s=sum(float(r["validation_s"]) for r in rows),
                              max_allocated_bytes=max(int(r["cuda_peak_allocated_bytes"]) for r in rows),
                              max_reserved_bytes=max(int(r["cuda_peak_reserved_bytes"]) for r in rows)))
    return resources


def ground_truth(folder, dataset, records, targets):
    with np.load(folder / "index.npz") as archive:
        idx = dict(archive)
    split = folder.name
    rows = [r for r in records if r["split"] == split]
    saved = read_json(folder.parent / f"{split}_episodes.json")
    require(saved["ids"] == [r["trajectory_id"] for r in rows], "Episode order mismatch")
    count = len(idx["control_frame"])
    current = np.empty((count, 30), dtype=np.float32)
    truth = np.full((count, 3, 30), np.nan, dtype=np.float32)
    cursor = 0
    termination = np.empty(count, dtype=bool)
    for row in rows:
        episode = int(row["raw_index"])
        start, end = targets["episode_offsets"][episode:episode + 2]
        ticks = np.flatnonzero(targets["label_valid"][start:end].any(axis=1))
        positions = slice(cursor, cursor + len(ticks))
        np.testing.assert_array_equal(idx["episode_index"][positions], episode)
        np.testing.assert_array_equal(idx["control_frame"][positions], ticks)
        loc = start + ticks
        np.testing.assert_array_equal(idx["label"][positions], targets["label"][loc])
        np.testing.assert_array_equal(idx["label_valid"][positions], targets["label_valid"][loc])
        np.testing.assert_array_equal(idx["state_valid"][positions], targets["future_state_valid"][loc])
        raw = (dataset / row["file"]).read_bytes()
        require(sha256(raw).hexdigest() == row["sha256"], f"Bad raw hash {row['trajectory_id']}")
        with np.load(BytesIO(raw)) as source:
            states = source["input_45"][:, :30]
            times = source["time_s"]
        current[positions] = states[ticks]
        termination[positions] = row["termination"] == "physical_instability"
        for h, step in enumerate((10, 25, 50)):
            valid = idx["state_valid"][positions, h]
            future = ticks[valid] + step
            np.testing.assert_array_equal(targets["future_state_index"][loc[valid], h], future)
            np.testing.assert_allclose(times[future] - times[ticks[valid]], step / 50, atol=1e-8)
            truth[cursor + np.flatnonzero(valid), h] = states[future]
        cursor += len(ticks)
    require(count == cursor, "Unexpected extra predictions")
    with np.load(folder / "hold.npz") as hold:
        np.testing.assert_array_equal(current, hold["current_state"])
    return idx, current, truth, termination


def check_classification(folder, idx, record, scores, rows):
    name, seed = record["model"], record["seed"]
    require(scores.shape == idx["label"].shape and np.all((scores >= 0) & (scores <= 1)), "Bad scores")
    with np.load(folder / f"{name}_{seed}_pr.npz") as curve:
        for h, horizon in enumerate((0.2, 0.5, 1.0)):
            valid = idx["label_valid"][:, h]
            y = idx["label"][valid, h]
            risk = scores[valid, h]
            threshold = record["thresholds"][h]
            row = rows[name, str(seed), horizon]
            require(float(row["threshold"]) == threshold, "Threshold changed")
            p, r, cuts = precision_recall_curve(y, risk)
            for field, vector in zip(("precision", "recall", "thresholds"), (p, r, cuts)):
                np.testing.assert_array_equal(curve[f"{field}_{h}"], vector)
            if folder.name == "validation":
                f1 = 2 * p[:-1] * r[:-1] / np.maximum(p[:-1] + r[:-1], 1e-15)
                chosen = cuts[np.flatnonzero(np.isclose(f1, f1.max(), rtol=0, atol=1e-12))[-1]]
                require(chosen == threshold, "Validation threshold mismatch")
            guess = risk >= threshold
            tp = int(y[guess].sum())
            fp = int(guess.sum()) - tp
            fn = int(y.sum()) - tp
            tn = len(y) - tp - fp - fn
            fields = dict(n=len(y), positives=tp + fn, predicted_positives=tp + fp,
                          tp=tp, fp=fp, fn=fn, tn=tn, ap=average_precision_score(y, risk),
                          recall=tp / (tp + fn), f1=2 * tp / (2 * tp + fp + fn))
            if tp + fp:
                fields["precision"] = tp / (tp + fp)
            else:
                require(row["precision"] == "", "Undefined precision")
            for key, value in fields.items():
                np.testing.assert_allclose(float(row[key]), value, rtol=0, atol=1e-12)


def check_states(name, seed, prediction, truth, rows):
    require(prediction.shape == truth.shape and np.isfinite(prediction).all(), "Bad state values")
    for h, horizon in enumerate((0.2, 0.5, 1.0)):
        valid = np.isfinite(truth[:, h, 0])
        errors = prediction[valid, h].astype(float) - truth[valid, h]
        for key, part in zip(("gravity", "angular_velocity", "joint_position", "joint_velocity"),
                             np.split(errors, [3, 6, 18], axis=1)):
            row = rows[name, str(seed), horizon, key]
            require(len(errors) == int(row["windows"]) and int(row["scalars"]) == part.size, "Bad coverage")
            np.testing.assert_allclose(float(row["mae"]), np.abs(part).mean(), atol=1e-10, rtol=0)
            np.testing.assert_allclose(float(row["rmse"]), np.sqrt(np.square(part).mean()), atol=1e-10, rtol=0)


def verify_summary(rows, summary, fields, state=False):
    def group(row):
        key = (row["model"], float(row["horizon_s"]))
        return key + (row["group"],) if state else key
    require({group(r) for r in rows} == {group(r) for r in summary}, "Missing aggregate group")
    for row in summary:
        matches = [r for r in rows if group(r) == group(row)]
        require(int(row["runs"]) == len(matches), "Seed count mismatch")
        for field in fields:
            values = [float(r[field]) for r in matches if r[field] != ""]
            if values:
                np.testing.assert_allclose(float(row[field + "_mean"]), np.mean(values), rtol=1e-10)
            if len(values) > 1:
                np.testing.assert_allclose(float(row[field + "_sd"]), np.std(values, ddof=1), atol=1e-12)


def audit_split(folder, dataset, records, targets, freeze):
    idx, current, truth, events = ground_truth(folder, dataset, records, targets)
    classification = csv_rows(folder / "classification_by_seed.csv")
    states = csv_rows(folder / "state_by_seed.csv")
    scores_table = {(r["model"], r["seed"], float(r["horizon_s"])): r for r in classification}
    states_table = {(r["model"], r["seed"], float(r["horizon_s"]), r["group"]): r for r in states}
    require(len(scores_table) == len(classification) == 18, "Classification count mismatch")
    require(len(states_table) == len(states) == 84, "State count mismatch")
    check_states("hold", "", np.broadcast_to(current[:, None], truth.shape), truth, states_table)
    for record in freeze["models"]:
        name, seed = record["model"], record["seed"]
        with np.load(folder / f"{name}_{seed}.npz") as saved:
            if name != "forecast":
                check_classification(folder, idx, record, saved["scores"], scores_table)
            if name != "classifier":
                check_states(name, seed, saved["predicted_state"], truth, states_table)
    verify_summary(classification, csv_rows(folder / "classification_summary.csv"),
                   ("ap", "precision", "recall", "f1", "predicted_positives"))
    verify_summary(states, csv_rows(folder / "state_summary.csv"), ("mae", "rmse"), state=True)
    coverage = []
    for h, horizon in enumerate((0.2, 0.5, 1.0)):
        missing = ~idx["state_valid"][:, h]
        positive = idx["label"][:, h] == 1
        coverage.append(dict(split=folder.name, horizon_s=horizon, anchors=len(current),
                             state_valid=int((~missing).sum()), missing_instability=int((events & missing).sum()),
                             missing_timeout=int((~events & missing).sum()), class_valid=int(idx["label_valid"][:, h].sum()),
                             positive=int(positive.sum()), positive_with_state=int((positive & ~missing).sum())))
    return coverage


def risk_details(folder, freeze):
    """Descriptive window and episode counts at already frozen thresholds."""
    with np.load(folder / "index.npz") as index:
        labels = index["label"]
        episodes = index["episode_index"]
    for item in freeze["models"]:
        if "thresholds" not in item:
            continue
        name, seed = item["model"], item["seed"]
        with np.load(folder / f"{name}_{seed}.npz") as data:
            scores = data["scores"]
        for h, horizon in enumerate((0.2, 0.5, 1.0)):
            cut = item["thresholds"][h]
            for label in (0, 1):
                valid = labels[:, h] == label
                values = scores[valid, h]
                selected = values >= cut
                q = np.quantile(values, [0.05, 0.5, 0.95, 0.99])
                yield dict(split=folder.name, model=name, seed=seed, horizon_s=horizon, label=label,
                           threshold=cut, windows=len(values), flagged_windows=int(selected.sum()),
                           episodes=len(np.unique(episodes[valid])),
                           flagged_episodes=len(np.unique(episodes[valid][selected])),
                           mean=values.mean(dtype=float), p05=q[0], p50=q[1], p95=q[2], p99=q[3])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("outputs/stage03b/formal"))
    parser.add_argument("--out", type=Path, default=Path("outputs/stage03b/acceptance"))
    parser.add_argument("--baseline", type=Path, help="Optional directory with 03A prediction indices")
    args = parser.parse_args()
    root = args.root
    freeze = read_json(root / "frozen.json")
    receipt = read_json(root / "evaluation_complete.json")
    config = read_json("configs/stage03b.json")
    run = read_json(root / "run.json")
    spec = run["spec"]
    manifest = root.parent / "formal-files.sha256"
    if manifest.exists():
        for line in manifest.read_text(encoding="utf-8").splitlines():
            value, name = line.split("  ", 1)
            if name == "formal/.lock" and value == sha256(b"").hexdigest():
                continue  # Transient FileLock, not an experiment artifact.
            require(digest(root.parent / name) == value, f"Transfer mismatch: {name}")
    dataset = Path(config["dataset"])
    require(run["phase"] == "train" and config == spec["config"] == run["effective"], "Config mismatch")
    for key, file in [("run", root / "run.json"), ("weights", root / "class_weights.json"),
                      ("pilot", root.parent / "gpu-pilot/pilot_complete.json")]:
        require(digest(file) == freeze[key + "_sha256"], f"Changed {key}")
    require(digest(root / "frozen.json") == receipt["freeze_sha256"], "Freeze mismatch")
    require(set(receipt["results"]) == {"test", "unknown"}, "Missing held-out evaluation")
    require(digest(dataset / "delivery_checks.json") == spec["stage02_sha256"], "Dataset mismatch")
    reference = read_json(dataset / "delivery_checks.json")
    for name in ("splits.csv", "targets.npz", "normalization.json", "config.json", "split_checks.json"):
        require(digest(dataset / name) == reference["sha256"][name], f"Changed {name}")
    for name, value in spec["source_sha256"].items():
        require(digest(Path(__file__).with_name(name)) == value, f"Changed source {name}")
    log = [json.loads(line) for line in (root / "run.jsonl").read_text(encoding="utf-8").splitlines()]
    console = (root.parent / "train.log").read_text(encoding="utf-8").splitlines()
    require(log == [json.loads(line) for line in console if line.startswith("{")], "Logs disagree")
    actions = [(r["event"], r.get("command", r.get("split"))) for r in log if r["event"] != "epoch"]
    require(actions == [("start", "train"), ("read", "train"), ("read", "validation"), ("complete", "train"),
                        ("start", "evaluate"), ("read", "test"), ("read", "unknown"), ("complete", "evaluate")],
            "Unexpected split access sequence")
    require(len(log) == 188 and all(r["event"] == "epoch" for r in log[3:183]), "Incomplete epoch log")
    require(log[182]["utc"] <= freeze["completed_utc"] <= log[183]["utc"] <= log[184]["utc"], "Freeze timing")
    records = csv_rows(dataset / "splits.csv")
    require(Counter(r["split"] for r in records) == reference["formal_splits"], "Split count mismatch")
    require(len({r["source_group"] for r in records}) == len(records), "Repeated trajectory origin")
    with np.load(dataset / "targets.npz") as data:
        targets = dict(data)
    resources = check_training(root, records, targets, freeze)
    coverage = []
    risk = []
    splits = {"validation": freeze["validation_sha256"], **receipt["results"]}
    for split, hashes in splits.items():
        print("Checking", split, flush=True)
        if args.baseline:
            with np.load(args.baseline / f"{split}_prediction_index.npz") as base, np.load(
                    root / split / "index.npz") as index:
                for field in ("episode_index", "control_frame", "label", "valid"):
                    np.testing.assert_array_equal(base[field], index["label_valid" if field == "valid" else field])
        for name, value in hashes.items():
            require(digest(root / split / name) == value, f"Changed {split}/{name}")
        coverage.extend(audit_split(root / split, dataset, records, targets, freeze))
        risk.extend(risk_details(root / split, freeze))
    result = dict(passed=True, epochs=180, models=len(resources), freeze_sha256=receipt["freeze_sha256"],
                  formal_splits=reference["formal_splits"], result_files=sum(map(len, splits.values())),
                  classification_rows=54, state_rows=252, freeze_utc=freeze["completed_utc"],
                  evaluation_start_utc=log[184]["utc"], train_s=log[183]["seconds"], evaluation_s=log[-1]["seconds"],
                  peak_rss_bytes=max(r.get("process_peak_rss_bytes", 0) for r in log),
                  peak_allocated_bytes=max(r.get("cuda_peak_allocated_bytes", 0) for r in log),
                  peak_reserved_bytes=max(r.get("cuda_peak_reserved_bytes", 0) for r in log))
    result["stage03a_indices_checked"] = bool(args.baseline)
    result["transfer_manifest_sha256"] = digest(manifest) if manifest.exists() else None
    args.out.mkdir(parents=True, exist_ok=True)
    write_csv(args.out / "risk_by_label.csv", risk)
    write_csv(args.out / "resources.csv", resources)
    write_csv(args.out / "coverage.csv", coverage)
    write_json(args.out / "audit.json", result)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
