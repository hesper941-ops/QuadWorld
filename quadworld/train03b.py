"""Run the CPU demo, single-device pilot, training or sealed evaluation."""

import argparse
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import platform
import sys
from time import perf_counter

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

import filelock
import numpy as np
import psutil
import sklearn
from sklearn.metrics import average_precision_score
import torch

from .baseline_cache import digest, read_json, write_json
from .report03b import (classify, finish_split, save_index, state_errors,
                        training_curves, validation_thresholds)
from .sequence03b import FROZEN_PROOF, HORIZONS, TASKS, LSTMModel, Sequences, objective


def log(root, event, **values):
    record = dict(utc=datetime.now(timezone.utc).isoformat(), event=event, **values)
    message = json.dumps(record, allow_nan=False)
    with (root / "run.jsonl").open("a", encoding="utf-8") as handle:
        handle.write(message + "\n")
    print(message, flush=True)


def peak_rss():
    if sys.platform == "win32":
        return psutil.Process().memory_info().peak_wset
    import resource
    scale = 1 if sys.platform == "darwin" else 1024
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * scale


def resources(device):
    values = {"process_peak_rss_bytes": peak_rss()}
    if device.type == "cuda":
        values.update(cuda_peak_allocated_bytes=torch.cuda.max_memory_allocated(),
                      cuda_peak_reserved_bytes=torch.cuda.max_memory_reserved())
    return values


def environment(device):
    return dict(python=platform.python_version(), torch=str(torch.__version__),
                numpy=np.__version__, sklearn=sklearn.__version__, cuda=torch.version.cuda,
                cudnn=torch.backends.cudnn.version(), device=str(device), system=platform.system(),
                hardware=torch.cuda.get_device_name(device) if device.type == "cuda" else platform.processor())


def snapshot(root, name, values):
    path = root / name
    if path.exists():
        if read_json(path) != values:
            raise RuntimeError(f"{name} differs from the existing run. Choose a new output directory.")
    else:
        write_json(path, values)


def read_split(root, config, name, device, limit=None):
    start = perf_counter()
    data = Sequences(config, name, device, limit)
    snapshot(root, f"{name}_episodes.json", dict(ids=data.ids, **data.summary))
    log(root, "read", **data.summary, seconds=perf_counter() - start, **resources(device))
    return data


@torch.inference_mode()
def infer(model, data, batch_size):
    model.eval()
    scores, states = [], []
    for start in range(0, len(data.labels), batch_size):
        batch = slice(start, start + batch_size)
        logits, prediction = model(data.inputs(batch))
        if logits is not None:
            scores.append(logits.sigmoid())
        if prediction is not None:
            states.append(prediction)
    result = []
    for parts in (scores, states):
        values = torch.cat(parts).cpu().numpy() if parts else None
        if values is not None and not np.isfinite(values).all():
            raise FloatingPointError("Non-finite model output")
        result.append(values)
    return result


@torch.inference_mode()
def check_causality(model, data):
    """Change future observations in a private batch and check inference exactly."""
    model.eval()
    positions = np.linspace(0, len(data.labels) - 1, 8, dtype=int)
    endpoints = torch.as_tensor(data.index[positions, 2], device=data.x.device)
    offsets = torch.arange(-24, 2, device=data.x.device)
    segment = data.x[endpoints[:, None] + offsets].clone()
    expected = model(data.inputs(positions))
    segment[:, -1] = 999
    changed = model(segment[:, :-1].contiguous())
    for left, right in zip(expected, changed):
        if left is not None:
            torch.testing.assert_close(left, right, rtol=0, atol=0)


def validation_metrics(data, scores, states):
    if data.split != "validation":
        raise ValueError("Select models only on validation")
    values = {}
    if scores is not None:
        for h, field in enumerate(("val_ap_02s", "val_ap_05s", "val_ap_1s")):
            mask = data.labels[:, h] >= 0
            values[field] = float(average_precision_score(data.labels[mask, h], scores[mask, h]))
    if states is not None:
        valid = data.valid_state
        target = data.raw[data.future[valid], :30]
        target = (target - data.mean[:30]) / data.scale[:30]
        values["val_mse"] = float(np.square(states[valid] - target).mean(dtype=np.float64))
    return values


def save_checkpoint(path, content):
    temp = path.with_suffix(".partial")
    torch.save(content, temp)
    temp.replace(path)


def fit(root, train, validation, config, task, seed, weights):
    device = train.x.device
    key = f"{task}_{seed}"
    work = root / key
    work.mkdir(exist_ok=True)
    resume = work / "latest.pt"
    torch.manual_seed(seed)
    model = LSTMModel(task, config["hidden_size"]).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=config["learning_rate"],
                                  weight_decay=config["weight_decay"])
    history = []
    best_score = -float("inf")
    best = None
    if resume.exists():
        saved = torch.load(resume, map_location="cpu", weights_only=True)
        model.load_state_dict(saved["model"])
        optimizer.load_state_dict(saved["optimizer"])
        history, best_score, best = saved["history"], saved["best_score"], saved["best"]
        log(root, "resume", key=key, completed_epochs=len(history))
    n = len(train.labels)
    batch_size = config["batch_size"]
    for epoch in range(len(history) + 1, config["epochs"] + 1):
        if device.type == "cuda":
            torch.cuda.reset_peak_memory_stats()
            torch.cuda.synchronize()
        start = perf_counter()
        model.train()
        generator = torch.Generator().manual_seed(seed * 10000 + epoch)
        permutation = torch.randperm(n, generator=generator).to(device)
        total = torch.zeros((), device=device)
        for batch in permutation.split(batch_size):
            optimizer.zero_grad(set_to_none=True)
            outputs = model(train.inputs(batch))
            loss = objective(outputs, train, batch, weights, config["aux_state_weight"])
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), config["gradient_clip"])
            optimizer.step()
            total += loss.detach() * len(batch)
        train_loss = float(total.item() / n)
        if not np.isfinite(train_loss):
            raise FloatingPointError(f"Training failed at {key} epoch {epoch}")
        train_s = perf_counter() - start
        metrics = validation_metrics(validation, *infer(model, validation, batch_size))
        score = -metrics["val_mse"] if task == "forecast" else metrics["val_ap_1s"]
        if score > best_score:
            best_score = score
            best = dict(epoch=epoch, model={k: v.detach().cpu().clone() for k, v in model.state_dict().items()})
        row = dict(model=task, seed=seed, epoch=epoch, train_loss=train_loss, **metrics,
                   train_s=train_s, train_windows_per_s=n / train_s,
                   validation_s=perf_counter() - start - train_s, **resources(device))
        history.append(row)
        save_checkpoint(resume, dict(model=model.state_dict(), optimizer=optimizer.state_dict(),
                                     best_score=best_score, best=best, history=history))
        log(root, "epoch", **row)
    model.load_state_dict(best["model"])
    check_causality(model, validation)
    model_path = work / "best.pt"
    save_checkpoint(model_path, best["model"])
    record = dict(model=task, seed=seed, best_epoch=best["epoch"], weights=f"{key}/best.pt",
                  weights_sha256=digest(model_path), causal_check=True)
    return model, record, history


def evaluate_model(folder, model, data, batch_size, record, results):
    name, seed = record["model"], record["seed"]
    scores, states = infer(model, data, batch_size)
    arrays = {}
    if scores is not None:
        if data.split == "validation":
            record["thresholds"] = validation_thresholds(data, scores)
        results[0].extend(classify(data, scores, record["thresholds"], folder, name, seed))
        arrays["scores"] = scores
    if states is not None:
        physical = states * data.scale[:30] + data.mean[:30]
        results[1].extend(state_errors(data, physical, name, seed))
        arrays["predicted_state"] = physical
    np.savez_compressed(folder / f"{name}_{seed}.npz", **arrays)


def result_hashes(folder):
    return {file.name: digest(file) for file in sorted(folder.iterdir()) if file.is_file()}


def train_models(root, config, device, limits):
    train = read_split(root, config, "train", device, limits[0])
    validation = read_split(root, config, "validation", device, limits[1])
    weights = train.weights()
    snapshot(root, "class_weights.json", dict(counts=train.counts.tolist(), weights=weights.tolist()))
    folder = root / "validation"
    folder.mkdir(exist_ok=True)
    results = ([], save_index(folder, validation))
    records, histories = [], []
    for seed in config["seeds"]:
        for task in TASKS:
            model, record, history = fit(root, train, validation, config, task, seed, weights)
            evaluate_model(folder, model, validation, config["batch_size"], record, results)
            records.append(record)
            histories.append(history)
    training_curves(root, histories)
    finish_split(folder, *results)
    return dict(models=records, validation_sha256=result_hashes(folder),
                run_sha256=digest(root / "run.json"), weights_sha256=digest(root / "class_weights.json"))


def verify_freeze(root, frozen):
    if digest(root / "run.json") != frozen["run_sha256"]:
        raise ValueError("Training configuration changed")
    if digest(root / "class_weights.json") != frozen["weights_sha256"]:
        raise ValueError("Class weights changed")
    for record in frozen["models"]:
        if digest(root / record["weights"]) != record["weights_sha256"]:
            raise ValueError("Checkpoint changed")
    for name, value in frozen["validation_sha256"].items():
        if digest(root / "validation" / name) != value:
            raise ValueError(f"Validation result changed: {name}")


def heldout(root, config, device):
    frozen = read_json(root / "frozen.json")
    verify_freeze(root, frozen)
    completion = root / "evaluation_complete.json"
    freeze_hash = digest(root / "frozen.json")
    if completion.exists():
        receipt = read_json(completion)
        if receipt["freeze_sha256"] != freeze_hash:
            raise ValueError("Evaluation freeze mismatch")
        for split, hashes in receipt["results"].items():
            if result_hashes(root / split) != hashes:
                raise ValueError(f"Saved results changed: {split}")
        print("Evaluation already completed and verified.")
        return
    results_hash = {}
    for split in ("test", "unknown"):
        folder = root / split
        folder.mkdir(exist_ok=True)
        data = read_split(root, config, split, device)
        results = ([], save_index(folder, data))
        for record in frozen["models"]:
            model = LSTMModel(record["model"], config["hidden_size"]).to(device)
            model.load_state_dict(torch.load(root / record["weights"], map_location=device, weights_only=True))
            evaluate_model(folder, model, data, config["batch_size"], record, results)
        finish_split(folder, *results)
        results_hash[split] = result_hashes(folder)
        del data
    write_json(completion, dict(freeze_sha256=freeze_hash, results=results_hash))


def run(args):
    root = args.out
    device = torch.device(args.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA unavailable. Check the PyTorch image and GPU mode.")
    config = read_json(args.config)
    if config["horizons_s"] != HORIZONS or config["seeds"] != [2027, 2028, 2029]:
        raise ValueError("Use the accepted horizons and seeds")
    if config["train_stride"] != 5 or min(config["epochs"], config["batch_size"]) < 1:
        raise ValueError("Invalid budget or sampling stride")
    torch.set_num_threads(config["cpu_threads"])
    torch.backends.cudnn.benchmark = False
    torch.use_deterministic_algorithms(True)
    phase = "train" if args.command == "evaluate" else args.command
    sources = {name: digest(Path(__file__).with_name(name)) for name in
               ("data02.py", "baseline_cache.py", "sequence03b.py", "report03b.py", "train03b.py")}
    spec = dict(config=config, environment=environment(device), source_sha256=sources,
                stage02_sha256=FROZEN_PROOF)
    limits = (None, None)
    if phase == "train":
        if args.command == "evaluate" and not (root / "frozen.json").is_file():
            raise RuntimeError("Finish formal training first")
        if args.command == "train":
            pilot = args.pilot
            if pilot is None or not (pilot / "pilot_complete.json").exists():
                raise RuntimeError("Run pilot and supply its directory with --pilot")
            pilot_spec = read_json(pilot / "run.json")
            if pilot_spec["phase"] != "pilot" or pilot_spec["spec"] != spec:
                raise RuntimeError("Pilot configuration, source or environment differs. Run a matching pilot.")
            verify_freeze(pilot, read_json(pilot / "pilot_complete.json"))
    elif phase == "smoke":
        limits = (60, 30)
    else:
        limits = (315, 135)
    effective = dict(config)
    if phase != "train":
        effective.update(epochs=2 if phase == "smoke" else 1, seeds=config["seeds"][:1])
    snapshot(root, "run.json", dict(phase=phase, spec=spec, effective=effective, limits=list(limits)))
    start = perf_counter()
    log(root, "start", command=args.command, environment=spec["environment"])
    if args.command == "evaluate":
        heldout(root, config, device)
    else:
        marker = root / ("frozen.json" if phase == "train" else f"{phase}_complete.json")
        if marker.exists():
            verify_freeze(root, read_json(marker))
            print("Completed run verified.", flush=True)
        else:
            record = train_models(root, effective, device, limits)
            if phase == "train":
                record["pilot_sha256"] = digest(args.pilot / "pilot_complete.json")
            record["completed_utc"] = datetime.now(timezone.utc).isoformat()
            write_json(marker, record)
    log(root, "complete", command=args.command, seconds=perf_counter() - start, **resources(device))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("smoke", "pilot", "train", "evaluate"))
    parser.add_argument("--config", type=Path, default=Path("configs/stage03b.json"))
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--pilot", type=Path)
    parser.add_argument("--device", choices=("cuda", "cpu"), default="cpu")
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    with filelock.FileLock(str(args.out / ".lock"), timeout=0):
        run(args)


if __name__ == "__main__":
    main()
