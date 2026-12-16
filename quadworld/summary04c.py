"""Review frozen 04C CSV tables and export an independently paired comparison."""
import argparse
from pathlib import Path
import json
import numpy as np

from .baseline_cache import read_json, write_csv, write_json, digest
from .data02 import csv_rows

VARIANTS = ("full", "history_only", "no_future_loss")


def ensure(value, message):
    if not value:
        raise ValueError(message)


def check_summary(rows, summary, keys, fields):
    def key(row):
        return tuple(row[k] for k in keys)
    ensure({key(r) for r in rows} == {key(r) for r in summary}, "Aggregate groups")
    for row in summary:
        same = [v for v in rows if key(row) == key(v)]
        ensure(len(same) == int(row["runs"]), "Seed count")
        for field in fields:
            x = [float(r[field]) for r in same if r[field] != ""]
            ensure(len(x) == int(row[field + "_count"]), "Denominator")
            if x:
                np.testing.assert_allclose(float(row[field+"_mean"]), np.mean(x), atol=1e-12, rtol=0)
            if len(x) > 1:
                np.testing.assert_allclose(float(row[field+"_sd"]), np.std(x, ddof=1), atol=1e-12, rtol=0)


def check_tables(root, out):
    combined, paired, forecast, drift = [], [], [], []
    for split in ("validation", "test", "unknown"):
        folder = root / split
        rows = csv_rows(folder / "classification_by_seed.csv")
        ensure({r["model"] for r in rows} == set(VARIANTS), "Unexpected models")
        summary = csv_rows(folder / "classification_summary.csv")
        errors = csv_rows(folder / "state_by_seed.csv")
        states = csv_rows(folder / "state_summary.csv")
        keys = ["model", "horizon_s"]
        check_summary(rows, summary, keys, ["ap", "precision", "recall", "f1", "predicted_positives"])
        check_summary(errors, states, keys+["group"], ["mae", "rmse"])
        preds = {(r["model"], r["seed"], r["horizon_s"]): r for r in rows}
        for r in summary:
            v = preds[r["model"], "2027", r["horizon_s"]]
            combined.append(dict(**r, positives=v["positives"], valid=v["n"], prevalence=v["prevalence"]))
        pairs = csv_rows(folder / "paired_differences.csv")
        check_summary(pairs, csv_rows(folder / "paired_summary.csv"), keys, ["full_minus_ap", "full_minus_f1"])
        for r in pairs:
            full = preds["full", r["seed"], r["horizon_s"]]
            other = preds[r["model"], r["seed"], r["horizon_s"]]
            for field in ("ap", "f1"):
                np.testing.assert_allclose(float(r["full_minus_"+field]), float(full[field])-float(other[field]),
                                           rtol=0, atol=1e-12)
            paired.append(dict(split=split, **r))
        for r in states:
            if r["model"] == "hold":
                continue
            hold = next(u for u in states if u["model"] == "hold" and u["group"] == r["group"]
                        and u["horizon_s"] == r["horizon_s"])
            ensure(hold["windows"] == r["windows"], "Target population")
            forecast.append(dict(**r, hold_mae=hold["mae_mean"], hold_rmse=hold["rmse_mean"],
                                 mae_reduction=1-float(r["mae_mean"])/float(hold["mae_mean"]),
                                 rmse_reduction=1-float(r["rmse_mean"])/float(hold["rmse_mean"])))
        for item in errors:
            if item["model"] != "full":
                continue
            for comparison in VARIANTS[1:]:
                match = next(r for r in errors if r["model"] == comparison and
                             all(r[k] == item[k] for k in ("group", "horizon_s", "seed", "unit", "windows")))
                drift.append(dict(split=split, model=comparison, seed=item["seed"], horizon_s=item["horizon_s"],
                                  group=item["group"], unit=item["unit"],
                                  full_minus_mae=float(item["mae"])-float(match["mae"]),
                                  full_minus_rmse=float(item["rmse"])-float(match["rmse"])))
    write_csv(out / "classification_all.csv", combined)
    write_csv(out / "paired_classification.csv", paired)
    write_csv(out / "forecast_vs_hold.csv", forecast)
    write_csv(out / "paired_forecast.csv", drift)


def verify_run(parent):
    data = parent / "formal"
    raw = (parent / "formal.log").read_text(encoding="utf-8").splitlines()
    logs = [json.loads(r) for r in (data / "run.jsonl").read_text(encoding="utf-8").splitlines()]
    ensure(logs == [json.loads(r) for r in raw if r.startswith("{")] and "FORMAL_DONE" in raw, "Logs")
    freeze = read_json(data / "frozen.json")
    epochs = csv_rows(data / "epochs.csv")
    saved_epochs = [r for r in logs if r["event"] == "epoch"]
    ensure(len(epochs) == len(saved_epochs) == 180, "Epoch number")
    for row, event in zip(epochs, saved_epochs):
        ensure(all(str(event[k]) == v for k,v in row.items()), "Log disagrees with epochs.csv")
    ends = {r["command"]:r for r in logs if r["event"] == "complete"}
    starts = {r["command"]:r for r in logs if r["event"] == "start"}
    ensure(saved_epochs[-1]["utc"] <= freeze["completed_utc"] <= ends["train"]["utc"]
           < starts["evaluate"]["utc"] < ends["evaluate"]["utc"], "Chronology")
    info = {r["split"]:r for r in logs if r["event"] == "read"}
    n = info["train"]["anchors"]
    samples = csv_rows(parent / "formal_gpu.csv")
    return dict(train_start_utc=starts["train"]["utc"], frozen_utc=freeze["completed_utc"],
                evaluation_start_utc=starts["evaluate"]["utc"], end_utc=ends["evaluate"]["utc"],
                train_wall_s=ends["train"]["seconds"], evaluation_wall_s=ends["evaluate"]["seconds"],
                epoch_training_s=sum(float(r["train_s"]) for r in epochs),
                epoch_validation_s=sum(float(r["validation_s"]) for r in epochs),
                throughput_windows_per_s=180*n/sum(float(r["train_s"]) for r in epochs),
                peak_process_bytes=max(r.get("process_peak_rss_bytes", 0) for r in logs),
                peak_allocated_bytes=max(r.get("cuda_peak_allocated_bytes", 0) for r in logs),
                peak_reserved_bytes=max(r.get("cuda_peak_reserved_bytes", 0) for r in logs),
                gpu_samples=len(samples), gpu_sample_last=samples[-1]["timestamp"],
                gpu_partial_max_mib=max(int(r[" memory.used [MiB]"].split()[0]) for r in samples),
                freeze_sha256=digest(data/"frozen.json"))


def plot_differences(out):
    """Plot raw paired differences, not standard errors of independent runs."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    rows = csv_rows(out / "paired_classification.csv")
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.65), sharey=True)
    fig.subplots_adjust(left=.215, bottom=.165, right=.965, top=.78, wspace=.12)
    bands = [(m,h) for h in ("0.2","0.5","1.0") for m in VARIANTS[1:]]
    shades = ["#315FAD", "#159187", "#B85525"]
    for ax, split, title in zip(axes, ("test","unknown"), ("Regular test", "Unseen combinations")):
        ax.set_title(title, fontsize=12, color="#203349", pad=12, loc="left")
        ax.axvline(0, color="#66778D", lw=1.1)
        ax.axhspan(1.5, 3.5, color="#F3F6FA", zorder=-1)
        for i, (variant, horizon) in enumerate(bands):
            pair = {r["seed"]:float(r["full_minus_ap"]) for r in rows if
                    (r["split"],r["model"],r["horizon_s"]) == (split, variant, horizon)}
            ensure(set(pair) == {"2027","2028","2029"}, "Unpaired seeds")
            y = 5-i
            ax.plot([min(pair.values()), max(pair.values())], [y,y], color="#B1C0D1", lw=1.5)
            for j, seed in enumerate(sorted(pair)):
                ax.scatter(pair[seed], y+.11*(1-j), color=shades[j], s=29, lw=.5,
                           edgecolors="white", label=seed if not i else None, zorder=4)
            avg = np.mean(list(pair.values()))
            ax.scatter(avg, y, marker="|", s=200, color="#162C42", lw=1.6, zorder=5,
                       label="Mean" if not i else None)
        ax.set(xlim=(-.034,.052), ylim=(-.55,5.55), xticks=[-.02,0,.02,.04])
        ax.set_yticks(range(5,-1,-1), [h+" s    "+("History only" if m=="history_only" else
                                                   "No future loss") for m,h in bands])
        ax.tick_params(length=0, labelsize=9, colors="#314960", pad=7)
        ax.spines[:].set_visible(False)
        ax.grid(axis="x", color="#E2E9F0", lw=.7)
        ax.set_axisbelow(True)
    fig.text(.039,.91,"Paired AP difference", size=15, color="#152C45", weight="bold")
    fig.text(.039,.036,"Full RSSM minus the indicated ablation. Positive values favor the full model.",
             color="#3F556B", size=10)
    fig.legend(*axes[0].get_legend_handles_labels(), loc="upper right", bbox_to_anchor=(.974,.985),
               ncol=4, frameon=False, handletextpad=.2, columnspacing=1.1, fontsize=9)
    fig.savefig(out / "paired_ap.png", dpi=165)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dir", type=Path, default=Path("outputs/stage04c"))
    args = parser.parse_args()
    out = args.dir / "review"
    out.mkdir(exist_ok=True, parents=True)
    timing = verify_run(args.dir)
    check_tables(args.dir / "formal", out)
    plot_differences(out)
    write_json(out / "run_summary.json", timing)
    print(json.dumps(timing, indent=2))


if __name__ == "__main__":
    main()
