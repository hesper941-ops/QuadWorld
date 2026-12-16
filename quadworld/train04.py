"""04B CPU check and the single-device 04C entry points. No automatic holdout runs."""

import argparse
from datetime import datetime, timezone
import os
from pathlib import Path
from time import perf_counter

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
import filelock
import numpy as np
import torch

from .baseline_cache import digest, read_json, write_csv, write_json
from .report03b import (aggregate, classify, save_index, state_errors, training_curves,
                        validation_thresholds)
from .rssm04 import RSSM, Supervision, VARIANTS, objective
from .train03b import (environment, log, read_split, resources, result_hashes, save_checkpoint,
                       snapshot, validation_metrics, verify_freeze)


@torch.inference_mode()
def predict(model, data, size):
    model.eval()
    scores, states = [], []
    for start in range(0, len(data.labels), size):
        out = model(data.inputs(slice(start, start + size)))
        scores.append(out.logits.sigmoid())
        states.append(out.states)
    values = [torch.cat(v).cpu().numpy() for v in (scores, states)]
    if not all(np.isfinite(v).all() for v in values):
        raise FloatingPointError("Nonfinite predictions")
    return values


def fit(root, cfg, train, targets, val, weights, variant, seed):
    device = train.x.device
    name = f"{variant}_{seed}"
    work = root / name
    work.mkdir(exist_ok=True)
    torch.manual_seed(seed)
    model = RSSM(cfg, variant).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=cfg["learning_rate"], weight_decay=cfg["weight_decay"])
    last = work / "latest.pt"
    history = []
    best = None
    if last.exists():
        saved = torch.load(last, weights_only=True, map_location="cpu")
        model.load_state_dict(saved["model"])
        optimizer.load_state_dict(saved["optimizer"])
        history, best = saved["history"], saved["best"]
        log(root, "resume", name=name, epochs=len(history))
    size, n = cfg["batch_size"], len(train.labels)
    for epoch in range(len(history) + 1, cfg["epochs"] + 1):
        order_seed = seed * 10000 + epoch
        torch.manual_seed(order_seed)
        order = torch.randperm(n, generator=torch.Generator().manual_seed(order_seed)).to(device)
        if device.type == "cuda":
            torch.cuda.reset_peak_memory_stats()
            torch.cuda.synchronize()
        model.train()
        start = perf_counter()
        totals = torch.zeros(5, device=device)
        max_norm = torch.zeros((), device=device)
        for batch in order.split(size):
            x = train.inputs(batch)
            optimizer.zero_grad(set_to_none=True)
            parts = objective(model(x), x, *targets.get(batch), weights, cfg, variant)
            parts["loss"].backward()
            norm = torch.nn.utils.clip_grad_norm_(model.parameters(), cfg["gradient_clip"], error_if_nonfinite=True)
            optimizer.step()
            totals += torch.stack(list(parts.values())).detach() * len(batch)
            max_norm = torch.maximum(norm, max_norm)
        components = dict(zip(parts, (totals / n).tolist()))
        if not np.isfinite(list(components.values())).all():
            raise FloatingPointError("Nonfinite training objective")
        elapsed = perf_counter() - start
        scores, states = predict(model, val, size)
        metrics = validation_metrics(val, scores, states)
        row = dict(model=variant, seed=seed, epoch=epoch, train_loss=components.pop("loss"),
                   **components, max_gradient_norm=float(max_norm), **metrics, train_s=elapsed,
                   train_windows_per_s=n / elapsed, validation_s=perf_counter() - start - elapsed,
                   **resources(device))
        history.append(row)
        if best is None or metrics["val_ap_1s"] > best["ap"]:
            best = dict(epoch=epoch, ap=metrics["val_ap_1s"],
                        model={k: v.detach().cpu().clone() for k, v in model.state_dict().items()})
        save_checkpoint(last, dict(history=history, best=best, optimizer=optimizer.state_dict(), model=model.state_dict()))
        log(root, "epoch", **row)
    path = work / "best.pt"
    save_checkpoint(path, best["model"])
    model.load_state_dict(best["model"])
    record = dict(model=variant, seed=seed, weights=f"{name}/best.pt", weights_sha256=digest(path),
                  best_epoch=best["epoch"], best_ap_1s=best["ap"], parameters=sum(p.numel() for p in model.parameters()))
    return model, record, history


def report_one(folder, data, model, record, results, size):
    name, seed = record["model"], record["seed"]
    scores, states = predict(model, data, size)
    if data.split == "validation":
        record["thresholds"] = validation_thresholds(data, scores)
    rows = classify(data, scores, record["thresholds"], folder, name, seed)
    if data.split == "validation":
        np.testing.assert_allclose(rows[2]["ap"], record["best_ap_1s"], atol=1e-10)
    physical = states * data.scale[:30] + data.mean[:30]
    results[0].extend(rows)
    results[1].extend(state_errors(data, physical, name, seed))
    np.savez_compressed(folder / f"{name}_{seed}.npz", scores=scores, predicted_state=physical)


def report_all(folder, results):
    import matplotlib.pyplot as plt
    cls, reg = results
    write_csv(folder / "classification_by_seed.csv", cls)
    write_csv(folder / "state_by_seed.csv", reg)
    keys = ["split", "model", "horizon_s"]
    write_csv(folder / "classification_summary.csv", aggregate(
        cls, keys, ["ap", "precision", "recall", "f1", "predicted_positives"]))
    write_csv(folder / "state_summary.csv", aggregate(
        reg, keys + ["group", "unit", "windows", "coverage"], ["mae", "rmse"]))
    index = {(r["model"], r["seed"], r["horizon_s"]): r for r in cls}
    pairs = []
    for r in cls:
        if r["model"] == "full":
            continue
        base = index["full", r["seed"], r["horizon_s"]]
        pairs.append(dict(model=r["model"], seed=r["seed"], horizon_s=r["horizon_s"],
                          full_minus_ap=base["ap"]-r["ap"], full_minus_f1=base["f1"]-r["f1"]))
    write_csv(folder / "paired_differences.csv", pairs)
    write_csv(folder / "paired_summary.csv", aggregate(pairs, ["model", "horizon_s"], ["full_minus_ap", "full_minus_f1"]))
    fig, axes = plt.subplots(3, 3, figsize=(11, 8), sharex=True, sharey=True, layout="constrained")
    for i, model in enumerate(VARIANTS):
        for j, horizon in enumerate((0.2, 0.5, 1.0)):
            ax = axes[i, j]
            for row in cls:
                if row["model"] == model and row["horizon_s"] == horizon:
                    with np.load(folder / f"{model}_{row['seed']}_pr.npz") as curve:
                        y, x = curve[f"precision_{j}"], curve[f"recall_{j}"]
                    step = max(1, len(y)//3000)
                    ax.step(x[::-step], y[::-step], where="post", lw=1, label=f"{row['seed']} AP {row['ap']:.3f}")
                    baseline = row["prevalence"]
            ax.axhline(baseline, linestyle="--", lw=.7, color=".4")
            ax.set(title=f"{model}  /  {horizon} s", xlim=(0, 1), ylim=(0, 1.02))
            ax.legend(fontsize=7, frameon=False)
    fig.supxlabel("Recall")
    fig.supylabel("Precision")
    fig.suptitle(folder.name + "  |  dashed line = prevalence")
    fig.savefig(folder / "pr.png", dpi=150)
    plt.close(fig)

def workflow(args):
    root = args.out
    cfg = read_json(args.config)
    if (cfg["seeds"], cfg["horizons_s"], cfg["train_stride"], cfg["dataset"]) != (
            [2027, 2028, 2029], [0.2, 0.5, 1.0], 5, "stage02/dataset"):
        raise ValueError("Frozen sampling protocol mismatch")
    device = torch.device(args.device)
    stage = args.command
    if stage != "smoke" and device.type != "cuda":
        raise ValueError("Use smoke for a CPU run")
    torch.set_num_threads(cfg["threads"])
    torch.use_deterministic_algorithms(True)
    sources = {name: digest(Path(__file__).with_name(name)) for name in (
        "rssm04.py", "train04.py", "sequence03b.py", "report03b.py", "train03b.py", "baseline_cache.py", "data02.py")}
    spec = dict(config=cfg.copy(), source_sha256=sources, environment=environment(device))
    limits = cfg.get(stage, {})
    if stage in ("smoke", "pilot"):
        cfg["epochs"] = limits["epochs"]
        if stage == "pilot":
            cfg["seeds"] = cfg["seeds"][:1]
    if stage == "train":
        if not args.pilot or read_json(args.pilot / "run.json")["spec"] != spec:
            raise ValueError("Matching single-card pilot required")
        receipt = read_json(args.pilot / "pilot_complete.json")
        verify_freeze(args.pilot, receipt)
    if stage == "evaluate":
        if read_json(root / "run.json") != dict(stage="train", spec=spec, effective=cfg):
            raise ValueError("Formal run mismatch")
        seal = read_json(root / "frozen.json")
        verify_freeze(root, seal)
        if (root / "evaluation_complete.json").exists():
            prior = read_json(root / "evaluation_complete.json")
            if (prior["freeze_sha256"] != digest(root / "frozen.json") or
                    prior["results"] != {s: result_hashes(root / s) for s in ("test", "unknown")}):
                raise ValueError("Result mismatch")
            return
    else:
        snapshot(root, "run.json", dict(stage=stage, spec=spec, effective=cfg))
        marker = root / ("frozen.json" if stage == "train" else stage + "_complete.json")
        if marker.exists():
            verify_freeze(root, read_json(marker))
            return
    start = perf_counter()
    log(root, "start", command=stage, **spec["environment"])
    if stage == "evaluate":
        hashes = {}
        for split in ("test", "unknown"):
            data = read_split(root, cfg, split, device)
            folder = root / split
            folder.mkdir(exist_ok=True)
            results = ([], save_index(folder, data))
            for record in seal["models"]:
                model = RSSM(cfg, record["model"]).to(device)
                model.load_state_dict(torch.load(root / record["weights"], weights_only=True, map_location=device))
                report_one(folder, data, model, record, results, cfg["batch_size"])
            report_all(folder, results)
            hashes[split] = result_hashes(folder)
            del data
        write_json(root / "evaluation_complete.json", dict(freeze_sha256=digest(root / "frozen.json"), results=hashes))
    else:
        train = read_split(root, cfg, "train", device, limits.get("train"))
        val = read_split(root, cfg, "validation", device, limits.get("validation"))
        targets = Supervision(train)
        val_targets = Supervision(val)
        log(root, "mask_check", off_grid_train=targets.off_grid_tails,
            off_grid_validation=val_targets.off_grid_tails)
        weights = train.weights()
        snapshot(root, "class_weights.json", dict(counts=train.counts.tolist(), weights=weights.tolist()))
        folder = root / "validation"
        folder.mkdir(exist_ok=True)
        results = ([], save_index(folder, val))
        records, histories = [], []
        for seed in cfg["seeds"]:
            for variant in VARIANTS:
                model, record, history = fit(root, cfg, train, targets, val, weights, variant, seed)
                report_one(folder, val, model, record, results, cfg["batch_size"])
                records.append(record)
                histories.append(history)
        training_curves(root, histories)
        report_all(folder, results)
        write_json(marker, dict(models=records, validation_sha256=result_hashes(folder),
                                run_sha256=digest(root / "run.json"), weights_sha256=digest(root / "class_weights.json"),
                                pilot_sha256=digest(args.pilot / "pilot_complete.json") if stage == "train" else None,
                                completed_utc=datetime.now(timezone.utc).isoformat()))
    log(root, "complete", command=stage, seconds=perf_counter()-start, **resources(device))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=["smoke", "pilot", "train", "evaluate"])
    parser.add_argument("--config", type=Path, default=Path("configs/stage04.json"))
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    parser.add_argument("--pilot", type=Path)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    with filelock.FileLock(str(args.out / ".lock"), timeout=0):
        workflow(args)
