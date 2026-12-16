"""Post-hoc description of positive windows around the push. No threshold fitting."""

import json
from pathlib import Path

import numpy as np

from .baseline_cache import digest, read_json, write_csv


def main():
    root = Path("outputs/stage03b/formal")
    dataset = Path("stage02/dataset")
    if digest(dataset / "run.jsonl") != read_json(dataset / "delivery_checks.json")["sha256"]["run.jsonl"]:
        raise ValueError("Stage 02 metadata changed")
    rows = [json.loads(line) for line in (dataset / "run.jsonl").read_text(encoding="utf-8").splitlines()]
    start = np.full(len(rows), np.nan)
    direction = np.full(len(rows), "none", dtype="U12")
    onset = np.array([r["event_onset_s"] for r in rows], dtype=float)
    for k, row in enumerate(rows):
        for effect in row["effects"]:
            if effect["kind"] == "push":
                start[k] = effect["start_s"]
                vertical = effect["force_world_n"][2]
                direction[k] = "downward" if vertical < 0 else "upward" if vertical > 0 else "horizontal"

    output = []
    for split in ("test", "unknown"):
        folder = root / split
        with np.load(folder / "index.npz") as archive:
            episodes = archive["episode_index"]
            ticks = archive["control_frame"]
            labels = archive["label"]
        for record in read_json(root / "frozen.json")["models"]:
            if "thresholds" not in record:
                continue
            model, seed = record["model"], record["seed"]
            with np.load(folder / f"{model}_{seed}.npz") as data:
                scores = data["scores"]
            for h, horizon in enumerate((0.2, 0.5, 1.0)):
                for group in ("downward", "horizontal"):
                    positive = (labels[:, h] == 1) & (direction[episodes] == group)
                    ids = np.unique(episodes[positive])
                    if not len(ids):
                        continue
                    delta = onset[ids] - start[ids]
                    after = ticks / 50 >= start[episodes] - 1e-9
                    flagged = positive & (scores[:, h] >= record["thresholds"][h])
                    output.append(dict(split=split, model=model, seed=seed, horizon_s=horizon,
                                       direction=group, events=len(ids), median_onset_minus_push_s=np.median(delta),
                                       positive=positive.sum(), before_push=(positive & ~after).sum(),
                                       on_or_after_push=(positive & after).sum(),
                                       flagged_before=(flagged & ~after).sum(), flagged_on_or_after=(flagged & after).sum(),
                                       events_any_flag=len(np.unique(episodes[flagged]))))
    dest = root.parent / "acceptance"
    dest.mkdir(exist_ok=True)
    write_csv(dest / "positive_push_timing.csv", output)


if __name__ == "__main__":
    main()
