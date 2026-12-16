"""Closed-loop RSSM. Only the 25 historical frames enter forward()."""

from pathlib import Path
from typing import NamedTuple

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from .data02 import csv_rows

STEPS = (10, 25, 50)
VARIANTS = ("full", "history_only", "no_future_loss")


class Output(NamedTuple):
    logits: torch.Tensor
    states: torch.Tensor
    reconstruction: torch.Tensor
    kl: torch.Tensor
    context: torch.Tensor


def distribution(params):
    mean, raw = params.chunk(2, dim=-1)
    return mean, F.softplus(raw) + 0.05


class RSSM(nn.Module):
    def __init__(self, cfg, variant):
        super().__init__()
        if variant not in VARIANTS:
            raise ValueError(variant)
        self.variant = variant
        h, z, e = cfg["hidden"], cfg["latent"], cfg["embed"]
        self.embed = nn.Sequential(nn.Linear(45, e), nn.SiLU())
        self.cell = nn.GRUCell(z + 3, h)
        self.prior = nn.Linear(h, 2 * z)
        self.posterior = nn.Linear(h + e, 2 * z)
        self.decode = nn.Sequential(nn.Linear(h + z, h), nn.SiLU(), nn.Linear(h, 30))
        self.risk = nn.Sequential(nn.Linear(h + z + 90, h), nn.SiLU(), nn.Linear(h, 3))

    def forward(self, x):
        if x.ndim != 3 or x.shape[1:] != (25, 45):
            raise ValueError("Expected B x 25 x 45")
        n = x.size(0)
        h = x.new_zeros(n, self.cell.hidden_size)
        z = x.new_zeros(n, self.cell.input_size - 3)
        noise = x.new_empty(75, *z.shape).normal_() if self.training else None
        contexts, params = [], []
        for t, encoded in enumerate(self.embed(x).unbind(1)):
            h = self.cell(torch.cat((z, x[:, t, 42:]), -1), h)
            q = self.posterior(torch.cat((h, encoded), -1))
            mu, std = distribution(q)
            z = mu if noise is None else mu + std * noise[t]
            contexts.append(torch.cat((h, z), -1))
            params.append(q)

        history = torch.stack(contexts, dim=1)
        pm, ps = distribution(self.prior(history[:, :, :h.size(1)]))
        qm, qs = distribution(torch.stack(params, dim=1))
        kl = ((ps.log() - qs.log()) + 0.5 * (
            (qs / ps).square() + ((qm - pm) / ps).square() - 1)).mean()

        command = x[:, -1, 42:]
        future = []
        for k in range(1, 51):
            h = self.cell(torch.cat((z, command), -1), h)
            mu, std = distribution(self.prior(h))
            z = mu if noise is None else mu + std * noise[24 + k]
            if k in STEPS:
                future.append(torch.cat((h, z), -1))
        prediction = self.decode(torch.stack(future, dim=1))
        features = prediction.flatten(1)
        if self.variant == "history_only":
            features = torch.zeros_like(features)
        logits = self.risk(torch.cat((contexts[-1], features), -1))
        return Output(logits, prediction, self.decode(history), kl, contexts[-1])


class Supervision:
    """Store one distance-to-end per anchor, construct dense masks only per batch."""
    def __init__(self, data, dataset="stage02/dataset"):
        self.data = data
        device = data.x.device
        origins = data.index[:, 2] - data.index[:, 1]
        starts, compact = np.unique(origins, return_inverse=True)
        if len(starts) != len(data.ids) or starts[0] != 0:
            raise ValueError("Episode offsets inconsistent")
        last = np.r_[starts[1:], len(data.raw)] - 1
        root = Path(dataset)
        paths = {r["trajectory_id"]: root / r["file"] for r in csv_rows(root / "splits.csv")}
        self.off_grid_tails = 0
        for i, identity in enumerate(data.ids):
            with np.load(paths[identity]) as episode:
                times = episode["time_s"]
            if len(times) != last[i] - starts[i] + 1:
                raise ValueError("Unexpected episode length")
            # A collision or confirmation may end at a 5 ms physics substep.
            if abs(times[-1] - (len(times) - 1) * .02) > 1e-8:
                if not times[-2] < times[-1] < times[-2] + .02:
                    raise ValueError("Missing control frame")
                last[i] -= 1
                self.off_grid_tails += 1
                times = times[:-1]
            np.testing.assert_allclose(times, np.arange(len(times)) * .02, rtol=0, atol=1e-8)
        left = last[compact] - data.index[:, 2]
        expected = left[:, None] >= np.array(STEPS)
        np.testing.assert_array_equal(expected, data.valid_state)
        positions = data.index[:, 2:3] + np.array(STEPS)
        np.testing.assert_array_equal(positions[expected], data.future[expected])
        self.left = torch.as_tensor(left, device=device)
        self.steps = torch.arange(1, 51, device=device)

    def mask(self, batch):
        return self.left[batch, None] >= self.steps

    def get(self, batch):
        valid = self.mask(batch)[:, [9, 24, 49]]
        # Invalid targets are never read from a neighbouring trajectory.
        states, _ = self.data.targets(batch)
        return self.data.y[batch], states, valid


def objective(out, x, labels, target, valid, weights, cfg, variant):
    known = labels >= 0
    factors = torch.where(labels == 1, weights[:, 1], weights[:, 0])
    bce = F.binary_cross_entropy_with_logits(out.logits, labels.masked_fill(~known, 0), reduction="none")
    classification = (factors * bce).masked_fill(~known, 0).sum() / known.sum().clamp_min(1)
    reconstruction = F.mse_loss(out.reconstruction, x[:, :, :30])
    difference = (out.states - target.masked_fill(~valid[..., None], 0)).masked_fill(~valid[..., None], 0)
    forecast = difference.square().mean(-1).sum() / valid.sum().clamp_min(1)
    loss = classification + cfg["history_weight"] * reconstruction + cfg["kl_weight"] * out.kl
    if variant != "no_future_loss":
        loss = loss + cfg["future_weight"] * forecast
    return dict(loss=loss, bce=classification, reconstruction=reconstruction, kl=out.kl, forecast=forecast)
