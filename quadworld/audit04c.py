"""Read-only verification of RSSM runs, with strictly separated pilot/holdout paths."""

from pathlib import Path
import argparse
import json
import math

import numpy as np
from sklearn.metrics import average_precision_score, confusion_matrix, precision_recall_curve
import torch

from .baseline_cache import read_json, write_json, digest, write_csv
from .data02 import csv_rows
from .report03b import GROUPS
from .rssm04 import VARIANTS, RSSM, Supervision, STEPS
from .sequence03b import Sequences
from .train03b import verify_freeze, result_hashes
from .train04 import predict


def require(ok, detail):
    if not ok:
        raise ValueError(detail)


def coverage(data, sup):
    counts = sup.mask(slice(None)).sum(dim=0).tolist()
    for step, count in enumerate(counts, start=1):
        row = dict(split=data.split, step=step, horizon_s=step/50, anchors=len(data.labels),
                   valid=count, coverage=count/len(data.labels), missing=len(data.labels)-count,
                   supervised=step in STEPS)
        if step in STEPS:
            j = STEPS.index(step)
            y = data.labels[:, j]
            valid = data.valid_state[:, j]
            require(int(valid.sum()) == count, "Mask count")
            row.update(class_valid=int((y >= 0).sum()), positives=int((y == 1).sum()),
                       positives_with_state=int(((y == 1) & valid).sum()),
                       positives_without_state=int(((y == 1) & ~valid).sum()),
                       negatives_without_state=int(((y == 0) & ~valid).sum()))
        yield row


def check_split(folder, data, spec, records, replay, sample, comparisons):
    with np.load(folder / "index.npz") as index:
        for k, expected in (("label", data.labels), ("label_valid", data.labels >= 0),
                            ("control_frame", data.index[:, 1]), ("episode_index", data.index[:, 0]),
                            ("state_valid", data.valid_state)):
            np.testing.assert_array_equal(index[k], expected)
    summary, states = [], []
    cls = csv_rows(folder / "classification_by_seed.csv")
    errors = csv_rows(folder / "state_by_seed.csv")
    require(len(cls) == len(records)*3 and len(errors) == (len(records)+1)*12, "Missing rows")
    for item in [None]+records:
        if item is None:
            model, seed = "hold", ""
            with np.load(folder / "hold.npz") as hold:
                np.testing.assert_array_equal(hold["current_state"], data.raw[data.index[:, 2], :30])
                values = np.repeat(hold["current_state"][:, None], 3, axis=1)
        else:
            model, seed = item["model"], str(item["seed"])
            with np.load(folder / f"{model}_{seed}.npz") as saved:
                scores, values = saved["scores"], saved["predicted_state"]
            require(scores.shape == data.labels.shape and np.all((scores >= 0) & (scores <= 1)), "Invalid scores")
            if replay or sample:
                net = RSSM(spec, model)
                net.load_state_dict(torch.load(folder.parent / item["weights"], map_location="cpu", weights_only=True))
                if replay:
                    index = slice(None)
                    risk, norm = predict(net, data, spec["batch_size"])
                else:
                    index = np.linspace(0, len(scores)-1, min(spec["batch_size"], len(scores)), dtype=int)
                    with torch.inference_mode():
                        result = net.eval()(data.inputs(torch.from_numpy(index)))
                        risk, norm = result.logits.sigmoid().numpy(), result.states.numpy()
                state = norm*data.scale[:30]+data.mean[:30]
                np.testing.assert_allclose(risk, scores[index], atol=1e-4, rtol=1e-4)
                np.testing.assert_allclose(state, values[index], atol=1e-4, rtol=1e-4)
                comparisons.append(dict(split=data.split, model=model, seed=seed, windows=len(risk),
                                        max_abs_score=float(np.abs(risk-scores[index]).max()),
                                        max_abs_state=float(np.abs(state-values[index]).max())))
        require(values.shape == (len(data.labels), 3, 30) and np.isfinite(values).all(), "State array")
        for j, step in enumerate(STEPS):
            horizon = step/50
            def match(row):
                return row["model"] == model and row["seed"] == seed and float(row["horizon_s"]) == horizon
            valid = data.valid_state[:, j]
            err = values[valid, j].astype(float) - data.raw[data.future[valid, j], :30]
            for key, _, channels in GROUPS:
                row = next(r for r in errors if match(r) and r["group"] == key)
                part = err[:, channels]
                require(int(row["windows"]) == len(err) and int(row["scalars"]) == part.size, "Counts")
                np.testing.assert_allclose([float(row["mae"]), float(row["rmse"])],
                                           [np.abs(part).mean(), np.sqrt(np.square(part).mean())], atol=1e-10, rtol=0)
                states.append(row)
            if item is None:
                continue
            known = data.labels[:, j] >= 0
            y, s = data.labels[known, j], scores[known, j]
            cut = item["thresholds"][j]
            row = next(r for r in cls if match(r))
            require(int(row["n"]) == len(y) and int(row["positives"]) == int(y.sum()), "Label count")
            np.testing.assert_allclose(float(row["prevalence"]), y.mean(), atol=1e-12, rtol=0)
            require(float(row["threshold"]) == cut, "Threshold changed")
            p, r, thresholds = precision_recall_curve(y, s)
            with np.load(folder / f"{model}_{seed}_pr.npz") as curve:
                for field, vector in zip(("precision", "recall", "thresholds"), (p, r, thresholds)):
                    np.testing.assert_array_equal(curve[f"{field}_{j}"], vector)
            if data.split == "validation":
                f1 = (2*p*r / np.maximum(p+r, 1e-15))[:-1]
                best = thresholds[np.flatnonzero(np.isclose(f1, f1.max(), atol=1e-12, rtol=0))[-1]]
                require(float(best) == cut, "Validation threshold")
            tn, fp, fn, tp = confusion_matrix(y, s >= cut, labels=[0, 1]).ravel()
            np.testing.assert_array_equal([tn, fp, fn, tp, tp+fp], [int(row[k]) for k in
                                          ("tn", "fp", "fn", "tp", "predicted_positives")])
            np.testing.assert_allclose([float(row[k]) for k in ("ap", "recall", "f1")],
                                       [average_precision_score(y, s), tp/(tp+fn), 2*tp/(2*tp+fp+fn)], atol=1e-12)
            if tp+fp:
                np.testing.assert_allclose(float(row["precision"]), tp/(tp+fp), atol=1e-12)
            else:
                require(row["precision"] == "", "Undefined precision")
            for label in (0, 1):
                v = s[y == label]
                q = np.quantile(v, [.05, .25, .50, .75, .95, .99])
                summary.append(dict(split=data.split, model=model, seed=seed, horizon_s=horizon, label=label,
                                    count=len(v), threshold=cut, flagged=int((v >= cut).sum()), mean=v.mean(dtype=float),
                                    p05=q[0], p25=q[1], p50=q[2], p75=q[3], p95=q[4], p99=q[5]))
    require(len(states) == len(errors), "State table")
    return summary

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--replay", action="store_true")
    mode.add_argument("--sample-replay", action="store_true", help="Evenly spaced batch per model and split")
    args = parser.parse_args()
    root = args.root
    run = read_json(root / "run.json")
    cfg = run["effective"]
    torch.set_num_threads(cfg["threads"])
    require(run["spec"]["config"] == read_json("configs/stage04.json"), "Configuration changed")
    for file, value in run["spec"]["source_sha256"].items():
        require(digest(Path(__file__).with_name(file)) == value, "Source mismatch " + file)
    pilot = run["stage"] == "pilot"
    require(pilot or run["stage"] == "train", "Expected CUDA run")
    require(run["spec"]["environment"]["device"] == "cuda", "Expected CUDA")
    marker = root / ("pilot_complete.json" if pilot else "frozen.json")
    receipt = read_json(marker)
    verify_freeze(root, receipt)
    splits = ["train", "validation"]
    if not pilot:
        held = read_json(root / "evaluation_complete.json")
        require(held["freeze_sha256"] == digest(marker), "Holdout mismatch")
        require(receipt["pilot_sha256"] == digest(root.parent/"gpu-pilot/pilot_complete.json"), "Pilot changed")
        for name in ("test", "unknown"):
            require(held["results"][name] == result_hashes(root/name), "Changed results")
            splits.append(name)
    logs = [json.loads(l) for l in (root / "run.jsonl").read_text().splitlines()]
    require(logs[-1]["event"] == "complete", "Run incomplete")
    require(list(dict.fromkeys(r["split"] for r in logs if r["event"] == "read")) == splits, "Split order")
    if not pilot:
        require(all(r["utc"] > receipt["completed_utc"] for r in logs if r.get("split") in splits[2:]), "Early test")
    rows = csv_rows(root / "epochs.csv")
    expected = {(m, s) for m in VARIANTS for s in cfg["seeds"]}
    require(len(rows) == len(expected)*cfg["epochs"], "Missing epochs")
    require({(r["model"], r["seed"]) for r in receipt["models"]} == expected, "Model list")
    resources = []
    for rec in receipt["models"]:
        group = [r for r in rows if r["model"] == rec["model"] and int(r["seed"]) == rec["seed"]]
        require([int(r["epoch"]) for r in group] == list(range(1, cfg["epochs"]+1)), "Epoch order")
        require(all(math.isfinite(float(v)) for r in group for k, v in r.items() if k != "model"), "Nonfinite")
        require(int(max(group, key=lambda x:float(x["val_ap_1s"]))["epoch"]) == rec["best_epoch"], "Selection")
        require(float(group[rec["best_epoch"]-1]["val_ap_1s"]) == rec["best_ap_1s"], "Best AP")
        last = torch.load((root / rec["weights"]).with_name("latest.pt"), map_location="cpu", weights_only=True)
        require(last["best"]["epoch"] == rec["best_epoch"] and last["best"]["ap"] == rec["best_ap_1s"],
                "Checkpoint selection")
        require(len(last["history"]) == len(group) and all(
            all(str(h[k]) == v for k,v in r.items()) for h, r in zip(last["history"], group)), "Checkpoint log")
        best = torch.load(root / rec["weights"], map_location="cpu", weights_only=True)
        require(best.keys() == last["best"]["model"].keys() and all(
            torch.equal(t, last["best"]["model"][k]) for k,t in best.items()), "Checkpoint weights")
        resources.append(dict(model=rec["model"], seed=rec["seed"], best_epoch=rec["best_epoch"],
                              train_s=sum(float(r["train_s"]) for r in group),
                              validation_s=sum(float(r["validation_s"]) for r in group),
                              max_gradient_norm=max(float(r["max_gradient_norm"]) for r in group),
                              peak_allocated=max(int(r["cuda_peak_allocated_bytes"]) for r in group),
                              peak_reserved=max(int(r["cuda_peak_reserved_bytes"]) for r in group)))
    cover, scores, comparisons = [], [], []
    for split in splits:
        data = Sequences(cfg, split, torch.device("cpu"), cfg["pilot"][split] if pilot else None)
        record = read_json(root / f"{split}_episodes.json")
        require(data.ids == record["ids"], "Different IDs")
        require(all(record[k] == v for k, v in data.summary.items()), "Split summary")
        cover.extend(coverage(data, Supervision(data)))
        if split == "train":
            w = read_json(root / "class_weights.json")
            np.testing.assert_allclose(data.weights(), w["weights"], rtol=1e-6)
            np.testing.assert_array_equal(data.counts, w["counts"])
        else:
            scores.extend(check_split(root / split, data, cfg, receipt["models"], args.replay,
                                      args.sample_replay, comparisons))
        print(split, data.summary, flush=True)
        del data
    out = args.out
    out.mkdir(exist_ok=True, parents=True)
    write_csv(out / "coverage.csv", cover)
    write_csv(out / "scores_by_label.csv", scores)
    write_csv(out / "resources.csv", resources)
    if comparisons:
        write_csv(out / "replay.csv", comparisons)
    write_json(out / "checks.json", dict(passed=True, splits=splits, sha256=digest(marker),
               models=len(expected), epochs=len(rows), checked_scores=len(scores)//2, cpu_replay=args.replay,
               sample_replay=args.sample_replay, replay_model_windows=sum(x["windows"] for x in comparisons),
               checked_state_rows=(len(splits)-1)*(len(expected)+1)*12))


if __name__ == "__main__":
    main()
