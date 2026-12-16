"""Stage 03B. Keep one copy of each control frame and gather histories on demand."""

from collections import Counter
from hashlib import sha256
from io import BytesIO
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from .baseline_cache import count_labels, digest, read_json
from .data02 import INPUT_FIELDS, RolloutWindows

HORIZONS = [0.2, 0.5, 1.0]
TASKS = ("classifier", "forecast", "auxiliary")
FROZEN_PROOF = "f7246f85403faa3545736399dd55083d3410322293041d87a92b043d9fffb047"


def verify_dataset(root):
    proof = root / "delivery_checks.json"
    if digest(proof) != FROZEN_PROOF:
        raise ValueError("Stage 02 delivery record differs from the accepted version")
    hashes = read_json(proof)["sha256"]
    for name in ("splits.csv", "targets.npz", "normalization.json", "config.json", "split_checks.json"):
        if digest(root / name) != hashes[name]:
            raise ValueError(f"Frozen file changed: {name}")
    return {row["split"]: row for row in read_json(root / "split_checks.json")["split_checks"]}


def subset(rows, limit):
    if limit is None:
        return rows
    # Round-robin across condition and event strata with a fixed order.
    seen = Counter()
    ranking = []
    for i, row in enumerate(rows):
        key = (row["kind"], bool(row["event_onset_s"]))
        ranking.append((seen[key], i))
        seen[key] += 1
    return [rows[i] for _, i in sorted(ranking)[:limit]]


class Sequences:
    def __init__(self, config, split, device, limit=None):
        root = Path(config["dataset"])
        reference = verify_dataset(root)[split]
        dataset = RolloutWindows(root, split, normalize=True)
        if len(dataset) != reference["usable_anchors"] or dataset.frames != 25:
            raise ValueError("Unexpected anchor count or history length")
        norm = read_json(root / "normalization.json")["sequence_45"]
        if norm["names"] != INPUT_FIELDS:
            raise ValueError("Input order changed")
        rows = subset(dataset.rows, limit)
        stride = config["train_stride"] if split == "train" else 1
        records, indices, labels, state_rows, masks = [], [], [], [], []
        cursor = 0
        self.ids = []
        self.controls = 0
        event_count = 0
        for row in rows:
            episode = int(row["raw_index"])
            start, end = dataset.offsets[episode:episode + 2]
            raw = (root / row["file"]).read_bytes()
            if sha256(raw).hexdigest() != row["sha256"]:
                raise ValueError(f"Trajectory hash mismatch: {row['file']}")
            with np.load(BytesIO(raw), allow_pickle=False) as source:
                x = source["input_45"]
                times = source["time_s"]
            if x.shape != (end - start, 45) or not np.isfinite(x).all():
                raise ValueError(f"Bad input: {row['file']}")
            identity = row["trajectory_id"]
            phase = int.from_bytes(sha256(identity.encode()).digest()[:4], "little") % stride
            frames = np.flatnonzero(dataset.valid[start:end].any(axis=1))[phase::stride]
            if not len(frames) or frames[0] < 24:
                raise ValueError(f"No usable history: {identity}")
            np.testing.assert_allclose(times[frames], frames * 0.02, atol=1e-8, rtol=0)
            loc = start + frames
            future = dataset.future[loc]
            mask = dataset.future_mask[loc]
            expected = frames[:, None] + np.array([10, 25, 50])
            np.testing.assert_array_equal(future[mask], expected[mask])
            np.testing.assert_allclose(times[future[mask]], expected[mask] * 0.02, atol=1e-8, rtol=0)
            y = dataset.label[loc]
            np.testing.assert_array_equal(y >= 0, dataset.valid[loc])
            if row["event_onset_s"]:
                if not (y == 1).any(axis=0).all():
                    raise ValueError(f"Training stride lost positive coverage: {identity}")
                event_count += 1
            self.ids.append(identity)
            self.controls += len(x) - 1
            records.append(x)
            indices.append(np.column_stack((np.full_like(frames, episode), frames, cursor + frames)))
            labels.append(y)
            # Masked targets use a finite dummy value and never contribute to MSE.
            state_rows.append(np.where(mask, future, 0) + cursor)
            masks.append(mask)
            cursor += len(x)

        self.split = split
        self.index = np.concatenate(indices)
        self.labels = np.concatenate(labels)
        self.valid_state = np.concatenate(masks)
        self.counts = count_labels(self.labels)
        if (self.counts == 0).any():
            raise ValueError("Each horizon requires positive and negative examples")
        if limit is None:
            if event_count != reference["events"] or len(rows) != reference["trajectories"]:
                raise ValueError("Split mismatch")
            if stride == 1 and len(self.labels) != len(dataset):
                raise ValueError("Full resolution evaluation required")
        self.summary = dict(split=split, episodes=len(rows), events=event_count,
                            controls=self.controls, stride=stride, anchors=len(self.labels),
                            negative_positive=self.counts.tolist(),
                            state_valid=self.valid_state.sum(axis=0).tolist())
        self.mean, self.scale = dataset.norm
        self.raw = np.concatenate(records)
        self.future = np.concatenate(state_rows).astype(np.int64)
        self.x = torch.as_tensor((self.raw - self.mean) / self.scale, device=device)
        self.ends = torch.as_tensor(self.index[:, 2], device=device)
        self.history = torch.arange(-24, 1, device=device)
        self.y = torch.as_tensor(self.labels, dtype=torch.float32, device=device)
        self.state_idx = torch.as_tensor(self.future, device=device)
        self.state_mask = torch.as_tensor(self.valid_state, device=device)
        # Check compact indexing against the same per-episode history as the stage 02 reader.
        for i in (0, len(self.labels) // 2, len(self.labels) - 1):
            raw_index, frame, _ = self.index[i]
            record = next(r for r in rows if int(r["raw_index"]) == raw_index)
            with np.load(root / record["file"], allow_pickle=False) as archive:
                expected_x = dataset._input(archive["input_45"], frame)
            np.testing.assert_array_equal(self.inputs(slice(i, i + 1))[0].cpu().numpy(), expected_x)

    def inputs(self, batch):
        return self.x[self.ends[batch, None] + self.history]

    def targets(self, batch):
        return self.x[self.state_idx[batch], :30], self.state_mask[batch]

    def weights(self):
        if self.split != "train":
            raise ValueError("Weights must come from the training split")
        values = self.counts.sum(axis=1, keepdims=True) / (2 * self.counts)
        return torch.as_tensor(values, device=self.x.device, dtype=torch.float32)


class LSTMModel(nn.Module):
    """One independent network per task. No recurrent memory across windows."""

    def __init__(self, task, hidden):
        super().__init__()
        self.encoder = nn.LSTM(45, hidden, batch_first=True)
        self.predict = nn.Linear(hidden, 90) if task != "classifier" else None
        if task != "forecast":
            width = hidden + (90 if task == "auxiliary" else 0)
            self.risk = nn.Sequential(nn.Linear(width, hidden), nn.ReLU(), nn.Linear(hidden, 3))
        else:
            self.risk = None

    def forward(self, x):
        _, (hidden, _) = self.encoder(x)
        representation = hidden[-1]
        state = None
        if self.predict is not None:
            prediction = self.predict(representation)
            state = prediction.reshape(-1, 3, 30)
            if self.risk is not None:
                representation = torch.cat((representation, prediction), dim=1)
        logits = self.risk(representation) if self.risk is not None else None
        return logits, state


def objective(outputs, data, batch, weights, auxiliary_weight):
    logits, state = outputs
    loss = 0.0
    if logits is not None:
        y = data.y[batch]
        valid = y >= 0
        factors = torch.where(y == 1, weights[:, 1], weights[:, 0])
        bce = F.binary_cross_entropy_with_logits(logits, y.clamp_min(0), reduction="none")
        loss = (bce * valid * factors).sum() / valid.sum().clamp_min(1)
    if state is not None:
        target, valid = data.targets(batch)
        mse = (state - target).square().mean(dim=2)
        regression = (mse * valid).sum() / valid.sum().clamp_min(1)
        loss = loss + regression * (auxiliary_weight if logits is not None else 1.0)
    return loss
