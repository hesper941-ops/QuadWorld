"""Stage 03B metrics, per-window evidence and plots."""

from collections import defaultdict
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import average_precision_score, precision_recall_curve

from .baseline_cache import write_csv
from .sequence03b import HORIZONS

GROUPS = (
    ("gravity", "dimensionless", slice(0, 3)),
    ("angular_velocity", "rad/s", slice(3, 6)),
    ("joint_position", "rad", slice(6, 18)),
    ("joint_velocity", "rad/s", slice(18, 30)),
)


def validation_thresholds(data, scores):
    if data.split != "validation":
        raise ValueError("Threshold selection requires validation")
    thresholds = []
    for h in range(3):
        valid = data.labels[:, h] >= 0
        precision, recall, cuts = precision_recall_curve(data.labels[valid, h], scores[valid, h])
        p, r = precision[:-1], recall[:-1]
        f1 = np.divide(2 * p * r, p + r, out=np.zeros_like(p), where=p + r > 0)
        best = np.flatnonzero(np.isclose(f1, f1.max(), rtol=0, atol=1e-12))[-1]
        thresholds.append(float(cuts[best]))
    return thresholds


def classify(data, scores, thresholds, folder, name, seed):
    rows = []
    curves = {}
    for h, horizon in enumerate(HORIZONS):
        valid = data.labels[:, h] >= 0
        actual = data.labels[valid, h] == 1
        risk = scores[valid, h]
        predicted = risk >= thresholds[h]
        tp = int((actual & predicted).sum())
        fp = int((~actual & predicted).sum())
        fn = int((actual & ~predicted).sum())
        tn = len(actual) - tp - fp - fn
        rows.append(dict(split=data.split, model=name, seed=seed, horizon_s=horizon,
                         n=len(actual), positives=tp + fn, prevalence=(tp + fn) / len(actual),
                         threshold=thresholds[h], predicted_positives=tp + fp,
                         ap=float(average_precision_score(actual, risk)),
                         precision=tp / (tp + fp) if tp + fp else None,
                         recall=tp / (tp + fn), f1=2 * tp / (2 * tp + fp + fn),
                         tn=tn, fp=fp, fn=fn, tp=tp))
        p, r, cuts = precision_recall_curve(actual, risk)
        curves.update({f"precision_{h}": p, f"recall_{h}": r, f"thresholds_{h}": cuts})
    np.savez_compressed(folder / f"{name}_{seed}_pr.npz", **curves)
    return rows


def state_errors(data, prediction, name, seed):
    rows = []
    for h, horizon in enumerate(HORIZONS):
        valid = data.valid_state[:, h]
        truth = data.raw[data.future[valid, h], :30]
        diff = prediction[valid, h].astype(np.float64) - truth
        for group, units, channels in GROUPS:
            values = diff[:, channels]
            rows.append(dict(split=data.split, model=name, seed=seed, horizon_s=horizon,
                             group=group, unit=units, windows=len(diff), scalars=values.size,
                             missing=len(valid) - len(diff), coverage=float(valid.mean()),
                             mae=float(np.abs(values).mean()), rmse=float(np.sqrt(np.square(values).mean()))))
    return rows


def save_index(folder, data):
    np.savez_compressed(folder / "index.npz", episode_index=data.index[:, 0],
                        control_frame=data.index[:, 1], label=data.labels,
                        label_valid=data.labels >= 0, state_valid=data.valid_state)
    # The state-hold baseline has no fitted parameters or seed.
    current = data.raw[data.index[:, 2], :30]
    np.savez_compressed(folder / "hold.npz", current_state=current)
    return state_errors(data, np.broadcast_to(current[:, None], (len(current), 3, 30)), "hold", None)


def aggregate(rows, keys, fields):
    groups = defaultdict(list)
    for row in rows:
        groups[tuple(row[k] for k in keys)].append(row)
    summary = []
    for group, records in groups.items():
        values = dict(zip(keys, group))
        values["runs"] = len(records)
        for field in fields:
            vector = [r[field] for r in records if r[field] is not None]
            values[field + "_mean"] = float(np.mean(vector)) if vector else None
            values[field + "_sd"] = float(np.std(vector, ddof=1)) if len(vector) > 1 else None
            values[field + "_count"] = len(vector)
        summary.append(values)
    return summary


def finish_split(folder, classification, regression):
    keys = ["split", "model", "horizon_s"]
    write_csv(folder / "classification_by_seed.csv", classification)
    write_csv(folder / "state_by_seed.csv", regression)
    summary = aggregate(classification, keys, ["ap", "precision", "recall", "f1", "predicted_positives"])
    write_csv(folder / "classification_summary.csv", summary)
    write_csv(folder / "state_summary.csv", aggregate(
        regression, keys + ["group", "unit", "windows", "coverage"], ["mae", "rmse"]))
    fig, axes = plt.subplots(2, 3, figsize=(11, 6), sharex=True, sharey=True, layout="constrained")
    for i, name in enumerate(("classifier", "auxiliary")):
        for h, horizon in enumerate(HORIZONS):
            ax = axes[i, h]
            for row in classification:
                if row["model"] != name or row["horizon_s"] != horizon:
                    continue
                with np.load(folder / f"{name}_{row['seed']}_pr.npz") as curve:
                    recall, precision = curve[f"recall_{h}"], curve[f"precision_{h}"]
                step = max(1, len(recall) // 3000)
                ax.step(recall[::-step], precision[::-step], where="post", lw=1,
                        label=f"{row['seed']}   AP {row['ap']:.3f}")
                prevalence = row["prevalence"]
            ax.axhline(prevalence, color="0.4", linestyle="--", lw=0.8)
            ax.set(title=f"{name} / {horizon:.1f} s", xlim=(0, 1), ylim=(0, 1.02))
            ax.legend(fontsize=8, frameon=False)
    fig.supxlabel("Recall")
    fig.supylabel("Precision")
    fig.suptitle(f"{folder.name}   |   PR curves, dashed line = prevalence")
    fig.savefig(folder / "pr.png", dpi=150)
    plt.close(fig)
    for row in summary:
        if row["horizon_s"] == 1.0:
            print(f"{folder.name} {row['model']} 1 s AP {row['ap_mean']:.5f}", flush=True)


def training_curves(root, histories):
    rows = [row for history in histories for row in history]
    write_csv(root / "epochs.csv", rows)
    tasks = list(dict.fromkeys(row["model"] for row in rows))
    fig, axes = plt.subplots(2, len(tasks), figsize=(11, 6), layout="constrained")
    for i, name in enumerate(tasks):
        metric = "val_mse" if name == "forecast" else "val_ap_1s"
        for history in histories:
            if history[0]["model"] != name:
                continue
            for axis, field in zip(axes[:, i], ("train_loss", metric)):
                axis.plot([r["epoch"] for r in history], [r[field] for r in history],
                          marker=".", label=str(history[0]["seed"]))
                axis.set_ylabel(field)
        axes[0, i].set_title(name)
        axes[0, i].legend(frameon=False)
        axes[1, i].set_xlabel("Epoch")
    fig.savefig(Path(root) / "learning.png", dpi=150)
    plt.close(fig)
