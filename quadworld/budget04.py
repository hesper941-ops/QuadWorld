"""Project train/validation wall time from a finished pilot, excluding setup and exports."""

import argparse
import math
from pathlib import Path

from .baseline_cache import read_json, write_json
from .data02 import csv_rows


def estimate(path):
    run = read_json(path / "run.json")
    if run["stage"] not in ("smoke", "pilot"):
        raise ValueError("Expected CPU smoke or CUDA pilot")
    cfg = run["spec"]["config"]
    data = Path(cfg["dataset"])
    splits = {r["split"]: r for r in read_json(data / "split_checks.json")["split_checks"]}
    weights = read_json("stage03b/formal/class_weights.json")
    train_n = sum(weights["counts"][0])
    val_n = splits["validation"]["usable_anchors"]
    bs = cfg["batch_size"]
    train_batches, val_batches = math.ceil(train_n / bs), math.ceil(val_n / bs)
    tr, va = [read_json(path / (s + "_episodes.json"))["anchors"] for s in ("train", "validation")]
    rows = csv_rows(path / "epochs.csv")
    timings = {}
    for model in sorted(set(row["model"] for row in rows)):
        records = [row for row in rows if row["model"] == model]
        total = sum(float(r["train_s"]) * train_batches / math.ceil(tr/bs)
                    + float(r["validation_s"]) * val_batches / math.ceil(va/bs) for r in records)
        timings[model] = total / len(records)
    seconds = sum(timings.values()) * cfg["epochs"] * len(cfg["seeds"])
    return dict(source=run["spec"]["environment"]["device"], batch_size=bs,
                batches_per_epoch=dict(train=train_batches, validation=val_batches),
                estimate_epoch_seconds=timings, estimate_total_hours=seconds/3600,
                excludes=["setup", "checkpoint I/O", "reporting", "test", "unknown"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    args = parser.parse_args()
    result = estimate(args.root)
    write_json(args.root.parent / (args.root.name + "_budget.json"), result)
    print(result)
