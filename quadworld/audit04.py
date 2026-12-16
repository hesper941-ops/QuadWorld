"""Replay all CPU smoke validation predictions. No fitting and no test access."""

import argparse
import json
from pathlib import Path

import numpy as np
from sklearn.metrics import average_precision_score, confusion_matrix, precision_recall_curve
import torch

from .baseline_cache import digest, read_json, write_json
from .data02 import csv_rows
from .report03b import GROUPS
from .rssm04 import RSSM, VARIANTS
from .sequence03b import Sequences
from .train03b import verify_freeze
from .train04 import predict


def require(test, message):
    if not test:
        raise ValueError(message)


def replay(root):
    run = read_json(root / "run.json")
    require(run["stage"] == "smoke", "CPU smoke only")
    cfg = run["effective"]
    torch.set_num_threads(cfg["threads"])
    for name, h in run["spec"]["source_sha256"].items():
        require(digest(Path(__file__).with_name(name)) == h, "Source mismatch " + name)
    log = [json.loads(line) for line in (root / "run.jsonl").read_text().splitlines()]
    require([r["split"] for r in log if r["event"] == "read"] == ["train", "validation"], "Unexpected splits")
    require(log[-1]["event"] == "complete", "Incomplete log")
    receipt = read_json(root / "smoke_complete.json")
    verify_freeze(root, receipt)
    data = Sequences(cfg, "validation", torch.device("cpu"), cfg["smoke"]["validation"])
    folder = root / "validation"
    with np.load(folder / "index.npz") as ix:
        for name, expected in (("episode_index", data.index[:, 0]), ("control_frame", data.index[:, 1]),
                               ("label", data.labels), ("label_valid", data.labels >= 0),
                               ("state_valid", data.valid_state)):
            np.testing.assert_array_equal(ix[name], expected)
    history = csv_rows(root / "epochs.csv")
    cls = csv_rows(folder / "classification_by_seed.csv")
    state = csv_rows(folder / "state_by_seed.csv")
    expected = {(name, seed) for seed in cfg["seeds"] for name in VARIANTS}
    require({(r["model"], r["seed"]) for r in receipt["models"]} == expected, "Missing model")
    require(len(cls) == 27 and len(state) == 120 and len(history) == 54, "Missing metrics")
    predictions = {("hold", ""): np.repeat(data.raw[data.index[:, 2], None, :30], 3, axis=1)}
    for r in receipt["models"]:
        name, seed = r["model"], str(r["seed"])
        rows = [v for v in history if v["model"] == name and v["seed"] == seed]
        require([int(v["epoch"]) for v in rows] == list(range(1, 7)), "Missing epoch")
        require(int(max(rows, key=lambda v: float(v["val_ap_1s"]))["epoch"]) == r["best_epoch"], "Wrong best")
        model = RSSM(cfg, name)
        model.load_state_dict(torch.load(root / r["weights"], map_location="cpu", weights_only=True))
        scores, forecast = predict(model, data, cfg["batch_size"])
        physical = forecast * data.scale[:30] + data.mean[:30]
        with np.load(folder / f"{name}_{seed}.npz") as saved:
            np.testing.assert_allclose(scores, saved["scores"], atol=1e-6, rtol=1e-5)
            np.testing.assert_allclose(physical, saved["predicted_state"], atol=1e-5, rtol=1e-5)
            scores = saved["scores"]
            predictions[name, seed] = saved["predicted_state"]
        for h, horizon in enumerate((0.2, 0.5, 1.0)):
            row = next(v for v in cls if v["model"] == name and v["seed"] == seed and float(v["horizon_s"]) == horizon)
            valid = data.labels[:, h] >= 0
            y, s = data.labels[valid, h], scores[valid, h]
            p, rec, ts = precision_recall_curve(y, s)
            f1 = (2 * p * rec / np.maximum(p + rec, 1e-15))[:-1]
            threshold = ts[np.flatnonzero(np.isclose(f1, f1.max(), atol=1e-12, rtol=0))[-1]]
            require(float(threshold) == r["thresholds"][h] == float(row["threshold"]), "Threshold")
            np.testing.assert_allclose(average_precision_score(y, s), float(row["ap"]), atol=1e-12)
            np.testing.assert_array_equal(confusion_matrix(y, s >= threshold).ravel(),
                                          [int(row[k]) for k in ("tn", "fp", "fn", "tp")])
    for row in state:
        h = [0.2, 0.5, 1.0].index(float(row["horizon_s"]))
        part = next(sl for key, _, sl in GROUPS if key == row["group"])
        valid = data.valid_state[:, h]
        truth = data.raw[data.future[valid, h], part]
        pred = predictions[row["model"], row["seed"]][valid, h, part]
        error = pred.astype(float) - truth
        np.testing.assert_allclose([float(row["mae"]), float(row["rmse"])],
                                   [np.abs(error).mean(), np.sqrt((error**2).mean())], rtol=1e-10)
    return dict(passed=True, replayed_models=len(receipt["models"]), classification_rows=len(cls),
                state_rows=len(state), validation_anchors=len(data.labels), epochs=len(history),
                smoke_sha256=digest(root / "smoke_complete.json"))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    args = parser.parse_args()
    report = replay(args.root)
    write_json(args.root.parent / "replay.json", report)
    print(json.dumps(report))
