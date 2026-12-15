"""Plot audited stage 02 outcomes and a fixed sample of causal training features."""

import argparse
from collections import Counter
import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.colors import TwoSlopeNorm
import numpy as np

from .data02 import ALL_SPLITS, STATS_FIELDS, csv_rows, history_view, statistics


KINDS = ["normal", "push", "low_friction", "torque_bias", "unknown_combination"]
OUTCOMES = ["normal", "disturbed_stable", "instability"]
PALETTE = ["#61738b", "#117c78", "#bc5337"]
LABELS = {
    "kind": ["正常运动", "外力冲击", "低摩擦", "执行器异常", "未知组合"],
    "outcome": ["正常", "受扰后未失稳", "失稳"],
    "split": ["训练", "验证", "测试", "未知组合"],
    "selected": ["重力投影 Z 末值", "横滚角速度均值", "俯仰角速度标准差", "偏航角速度均值",
                 "左前髋关节位置均值", "右前髋关节速度标准差", "左后髋上一动作均值",
                 "前进速度指令", "偏航角速度指令"],
}
ENGLISH = {
    "kind": ["Normal", "External push", "Low friction", "Actuator bias", "Held-out combination"],
    "outcome": ["Normal", "Disturbed and stable", "Instability"],
    "split": ["Train", "Validation", "Test", "Held-out combination"],
    "selected": ["Gravity Z, last", "Roll rate, mean", "Pitch rate, std", "Yaw rate, mean",
                 "FL hip position, mean", "FR hip velocity, std", "RL hip action, mean",
                 "Forward command", "Yaw command"],
}
FIELDS = [
    "gravity_z__last", "body_omega_x_rad_s__mean", "body_omega_y_rad_s__std", "body_omega_z_rad_s__mean",
    "position_FL_hip_rad__mean", "velocity_FR_hip_rad_s__std", "previous_action_RL_hip__mean",
    "command_vx_mps", "command_yaw_rad_s",
]


def style():
    candidates = (Path("C:/Windows/Fonts/msyh.ttc"), Path("C:/Windows/Fonts/simhei.ttf"),
                  Path("/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc"))
    chinese = False
    for font in candidates:
        if font.is_file():
            font_manager.fontManager.addfont(font)
            name = font_manager.FontProperties(fname=str(font)).get_name()
            plt.rcParams["font.family"] = [name, "DejaVu Sans"]
            chinese = True
            break
    plt.rcParams.update({"axes.spines.top": False, "axes.spines.right": False,
                         "axes.labelcolor": "#273242", "axes.titlecolor": "#273242",
                         "xtick.color": "#273242", "ytick.color": "#273242",
                         "axes.unicode_minus": False, "font.size": 10})
    return chinese


def export(fig, out, name):
    fig.savefig(out / f"{name}.png", dpi=170, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def track_counts(rows, out, zh):
    l = LABELS if zh else ENGLISH
    counts = Counter((r["kind"], r["outcome"]) for r in rows)
    fig, ax = plt.subplots(figsize=(8.2, 3.9), layout="constrained")
    y = np.arange(len(KINDS))
    left = np.zeros(len(KINDS))
    max_count = max(sum(counts[k, o] for o in OUTCOMES) for k in KINDS)
    for outcome, color, title in zip(OUTCOMES, PALETTE, l["outcome"]):
        vals = np.array([counts[k, outcome] for k in KINDS])
        ax.barh(y, vals, left=left, color=color, label=title, height=.58, zorder=3)
        for i, count in enumerate(vals):
            if count >= max_count * .065:
                ax.text(left[i]+count/2, i, f"{count:,}", color="white", ha="center", va="center")
            elif count:
                ax.text(left[i]+count+max_count*.012, i, f"{count:,}", color="#273242", ha="left", va="center")
        left += vals
    ax.set_yticks(y, l["kind"])
    ax.invert_yaxis()
    ax.grid(axis="x", color="#e3e9f0", zorder=0)
    ax.set_xlabel("独立轨迹数" if zh else "Independent rollouts")
    ax.set_title("工况覆盖与轨迹结局" if zh else "Rollout coverage and outcomes", loc="left", pad=10)
    fig.legend(loc="outside lower center", ncol=3, frameon=False)
    export(fig, out, "01_trajectory_outcomes")


def horizon_chart(root, out, zh):
    l = LABELS if zh else ENGLISH
    by_split = {}
    for row in csv_rows(root / "coverage.csv"):
        total = by_split.setdefault(row["split"], Counter())
        total.update({key: int(v) for key, v in row.items() if key not in {"split", "kind"}})
    fig, axes = plt.subplots(1, 4, sharey=True, figsize=(11, 3.6))
    fig.subplots_adjust(left=.08, right=.98, top=.78, bottom=.25, wspace=.19)
    for ax, split, title in zip(axes, ALL_SPLITS, l["split"]):
        total = by_split[split]
        p = np.asarray([total[f"positive_{i}"] for i in ("02", "05", "10")], dtype=float)
        n = np.asarray([total[f"negative_{i}"] for i in ("02", "05", "10")], dtype=float)
        den = total["usable_anchors"]
        assert den > 0
        p, n = 100*p/den, 100*n/den
        x = np.arange(3)
        for v, start, color in zip((p, n, np.maximum(100 - p - n, 0)), (0, p, p+n),
                                   (PALETTE[2], "#51768e", "#d9e1e8")):
            ax.bar(x, v, bottom=start, width=.62, color=color, zorder=3)
        for xj, pj in zip(x, p):
            if pj >= 3:
                ax.text(xj, pj/2, f"{pj:.1f}%", color="white", ha="center", va="center", fontsize=8)
        ax.set_xticks(x, ["0.2", "0.5", "1.0"])
        ax.set_title(title)
        ax.set_ylim(0, 100)
        ax.grid(axis="y", color="#e3e9f0", zorder=0)
    axes[0].set_ylabel("占可用锚点 (%)" if zh else "Share of usable anchors (%)")
    fig.supxlabel("预测时距 (s)" if zh else "Forecast horizon (s)", y=.12)
    fig.suptitle("逐时距标签和掩码覆盖" if zh else "Horizon-specific label and mask coverage", x=.09, ha="left")
    values = ("正标签", "负标签", "已屏蔽") if zh else ("Positive", "Negative", "Masked")
    patches = [plt.Rectangle((0, 0), 1, 1, color=color) for color in (PALETTE[2], "#51768e", "#d9e1e8")]
    fig.legend(patches, values, loc="lower center", bbox_to_anchor=(.5, .006), ncol=3, frameon=False)
    export(fig, out, "02_horizon_masks")


def median_row(rows, key):
    ordered = sorted(rows, key=lambda row: (row[key], row["trajectory_id"]))
    return ordered[len(ordered)//2]


def select_motion_cases(rows, splits):
    pool = [row for row in rows if splits[row["trajectory_id"]] == "train"]
    return [
        median_row([row for row in pool if row["outcome"] == "normal"], "max_tilt_deg"),
        median_row([row for row in pool if row["kind"] == "push" and row["outcome"] == "disturbed_stable"], "max_tilt_deg"),
        median_row([row for row in pool if row["event_cause"] == "attitude"], "event_onset_s"),
    ]


def motion_chart(root, out, examples, zh):
    l = LABELS if zh else ENGLISH
    f, axs = plt.subplots(3, 3, figsize=(10.7, 6.2), sharex=True, sharey="row")
    f.subplots_adjust(left=.075, right=.984, top=.88, bottom=.17, hspace=.1, wspace=.12)
    cfg = json.loads((root / "config.json").read_text(encoding="utf-8"))["frozen"]
    ylab = ("机身高度 (m)", "最大倾角 (°)", "前向速度 (m/s)") if zh else (
        "Trunk height (m)", "Max absolute tilt (°)", "Forward speed (m/s)")
    for j, row in enumerate(examples):
        with np.load(root / row["file"], allow_pickle=False) as raw:
            t = raw["time_s"]
            signals = [raw["height_m"], np.max(np.abs(raw["roll_pitch_deg"]), axis=1),
                       raw["body_linear_mps"][:, 0]]
        for i, (ax, line) in enumerate(zip(axs[:, j], signals)):
            for e in row["effects"]:
                start = e["start_s"]
                ax.axvspan(start, min(start + e["duration_s"], t[-1]), color="#e8c36f", alpha=.35, linewidth=0)
            ax.plot(t, line, color="#225f7b", linewidth=1.05, zorder=3)
            if row["event_onset_s"] is not None:
                ax.axvline(row["event_onset_s"], color=PALETTE[2], linewidth=1.1, linestyle="--", zorder=4)
                ax.axvline(row["event_confirmed_s"], color=PALETTE[2], linewidth=1, linestyle=":", zorder=4)
            ax.grid(axis="y", color="#e3e9f0", linewidth=.6)
            if j == 0:
                ax.set_ylabel(ylab[i])
        threshold = cfg["reference_height_m"] * cfg["boundary"]["height_fraction"]
        for i, ref in enumerate((threshold, cfg["boundary"]["angle_deg"], row["command"][0])):
            axs[i, j].axhline(ref, color="#7d8996", linewidth=.8, alpha=.9, linestyle="--", zorder=2)
        axs[0, j].set_title(f"{l['outcome'][j]} · {row['trajectory_id']}")
        axs[-1, j].set_xlim(0, 6)
    f.suptitle("三类典型轨迹的实际运动" if zh else "Representative measured motion", x=.09, ha="left")
    f.supxlabel("仿真时间 (s)" if zh else "Simulation time (s)", y=.082)
    handles = [plt.Rectangle((0, 0), 1, 1, color="#e8c36f", alpha=.35),
               plt.Line2D([], [], color=PALETTE[2], linestyle="--"),
               plt.Line2D([], [], color=PALETTE[2], linestyle=":"),
               plt.Line2D([], [], color="#7d8996", linestyle="--")]
    f.legend(handles, ("扰动期", "事件首帧", "事件确认", "阈值或指令") if zh else (
        "Disturbance", "Onset", "Confirmed", "Boundary or command"),
        loc="lower center", bbox_to_anchor=(.5, .008), ncol=4, frameon=False)
    export(f, out, "03_typical_motion")


def training_sample(root, sample_stride=25):
    rows = csv_rows(root / "splits.csv")
    features, labels = [], []
    rng = np.random.default_rng(382701)
    with np.load(root / "targets.npz", allow_pickle=False) as packed:
        offsets, y = packed["episode_offsets"], packed["label"]
    for row in rows:
        if row["split"] != "train":
            continue
        i = int(row["raw_index"])
        a, b = offsets[i:i+2]
        eligible = np.flatnonzero(y[a:b, 2] >= 0)
        ticks = eligible[int(rng.integers(sample_stride))::sample_stride]
        if len(ticks):
            with np.load(root / row["file"], allow_pickle=False) as source:
                x = source["input_45"]
            features.append(statistics(history_view(x, 25)[ticks - 24]))
            labels.append(y[a+ticks, 2])
    return np.concatenate(features), np.concatenate(labels)


def features_eda(root, out, zh):
    labels = LABELS if zh else ENGLISH
    x, y = training_sample(root)
    with np.errstate(divide="ignore", invalid="ignore"):
        corr = np.corrcoef(x.T)
    with (out / "feature_correlation_255.csv").open("w", encoding="utf-8", newline="") as file:
        w = csv.writer(file)
        w.writerow(["feature", *STATS_FIELDS])
        for name, values in zip(STATS_FIELDS, corr):
            w.writerow([name, *[f"{v:.8f}" if np.isfinite(v) else "" for v in values]])
    with (out / "feature_quantiles_255.csv").open("w", encoding="utf-8", newline="") as file:
        w = csv.writer(file)
        w.writerow(["feature", "n", "min", "p01", "p25", "p50", "p75", "p99", "max"])
        quant = np.quantile(x, [0, .01, .25, .5, .75, .99, 1], axis=0)
        for name, values in zip(STATS_FIELDS, quant.T):
            w.writerow([name, len(x), *values.tolist()])
    indices = [STATS_FIELDS.index(name) for name in FIELDS]
    matrix = corr[np.ix_(indices, indices)]
    f, ax = plt.subplots(figsize=(7.8, 6.4), layout="constrained")
    im = ax.imshow(matrix, cmap="RdBu_r", norm=TwoSlopeNorm(0, -1, 1))
    k = len(indices)
    ax.set_xticks(range(k), labels["selected"], rotation=42, ha="right", rotation_mode="anchor", fontsize=9)
    ax.set_yticks(range(k), labels["selected"], fontsize=9)
    for i, j in np.ndindex(matrix.shape):
        value = matrix[i, j]
        if np.isfinite(value):
            ax.text(j, i, f"{value:.2f}", ha="center", va="center", fontsize=8,
                    color="white" if abs(value) > .57 else "#273242")
    f.colorbar(im, ax=ax, label="Pearson r", shrink=.82)
    ax.set_title("训练集典型特征相关性" if zh else "Correlation of selected training features", loc="left")
    export(f, out, "05_feature_correlation")
    f, axes = plt.subplots(2, 2, figsize=(8.6, 5.6), layout="constrained")
    for position, ax in zip((0, 2, 5, 7), axes.flat):
        values = x[:, indices[position]]
        lo, hi = np.quantile(values, [.01, .99])
        bins = np.linspace(lo, hi, 26)
        for cls, c, label in zip((0, 1), ("#51768e", PALETTE[2]), ("1 s 负标签", "1 s 正标签") if zh else (
                "1 s negative", "1 s positive")):
            per_bin, _ = np.histogram(values[y == cls], bins=bins)
            density = per_bin / np.count_nonzero(y == cls)
            ax.stairs(density * 100, bins, color=c, label=label, linewidth=1.5)
        ax.set_title(labels["selected"][position], loc="left")
        ax.grid(axis="y", color="#e3e9f0")
        ax.set_ylabel("类别内占比 (%)" if zh else "Within-class share (%)")
    axes[0, 1].legend(frameon=False, loc="upper right")
    f.suptitle("训练特征分布 · 1–99 百分位显示范围" if zh else
               "Training feature distributions across their 1st–99th percentiles", x=.08, ha="left")
    export(f, out, "04_feature_distributions")
    candidates = [(abs(corr[i,j]), i, j) for i in range(len(STATS_FIELDS))
                  for j in range(i) if np.isfinite(corr[i, j])]
    strongest = [dict(left=STATS_FIELDS[i], right=STATS_FIELDS[j], r=float(corr[i, j]))
                 for _, i, j in sorted(candidates, reverse=True)[:10]]
    return dict(sampled_training_windows=len(x), positive_1s=int((y == 1).sum()),
                negative_1s=int((y == 0).sum()), sampled_every=25, RNG_seed=382701,
                undefined_correlation_columns=[STATS_FIELDS[i] for i in range(len(corr))
                                               if not np.isfinite(corr[i, i])],
                largest_absolute_correlations=strongest)


def choose_replays(root, rows, motion, membership):
    chosen = [row["trajectory_id"] for row in motion]
    for kind in ("low_friction", "torque_bias"):
        eligible = [row for row in rows if row["kind"] == kind and membership[row["trajectory_id"]] == "train"]
        if kind == "torque_bias":
            eligible = [row for row in eligible if row["outcome"] == "instability"]
        chosen.append(median_row(eligible, "max_tilt_deg")["trajectory_id"])
    unknown = [row for row in rows if row["kind"] == "unknown_combination" and row["outcome"] == "instability"]
    if not unknown:
        unknown = [row for row in rows if row["kind"] == "unknown_combination"]
    chosen.append(median_row(unknown, "max_tilt_deg")["trajectory_id"])
    (root / "replay_selection.json").write_text(json.dumps(chosen, indent=2) + "\n", encoding="utf-8")


def run(root):
    zh = style()
    out = root / "eda"
    out.mkdir(exist_ok=True)
    rows = [json.loads(line) for line in (root / "run.jsonl").read_text(encoding="utf-8").splitlines()]
    splits = {row["trajectory_id"]: row["split"] for row in csv_rows(root / "splits.csv")}
    motion = select_motion_cases(rows, splits)
    track_counts(rows, out, zh)
    horizon_chart(root, out, zh)
    motion_chart(root, out, motion, zh)
    stats = features_eda(root, out, zh)
    stats["motion_trajectory_ids"] = [row["trajectory_id"] for row in motion]
    stats["matplotlib_version"] = matplotlib.__version__
    stats["chart_language"] = "zh" if zh else "en"
    (out / "summary.json").write_text(json.dumps(stats, indent=2) + "\n", encoding="utf-8")
    choose_replays(root, rows, motion, splits)
    print(json.dumps({k: v for k, v in stats.items() if k != "largest_absolute_correlations"}), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run_dir", type=Path)
    run(parser.parse_args().run_dir)
