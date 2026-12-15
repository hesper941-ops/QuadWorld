"""Read one episode at a time and derive causal windows without expanding the dataset."""

from collections import OrderedDict
import csv
import json
from pathlib import Path

import numpy as np


JOINTS = [f"{leg}_{joint}" for leg in ("FL", "FR", "RL", "RR") for joint in ("hip", "thigh", "calf")]
DYNAMIC_FIELDS = (
    [f"gravity_{axis}" for axis in "xyz"] + [f"body_omega_{axis}_rad_s" for axis in "xyz"]
    + [f"position_{joint}_rad" for joint in JOINTS]
    + [f"velocity_{joint}_rad_s" for joint in JOINTS] + [f"previous_action_{joint}" for joint in JOINTS]
)
COMMAND_FIELDS = ["command_vx_mps", "command_vy_mps", "command_yaw_rad_s"]
INPUT_FIELDS = DYNAMIC_FIELDS + COMMAND_FIELDS
STAT_NAMES = ["last", "mean", "std", "min", "max", "change_per_s"]
STATS_FIELDS = [f"{field}__{stat}" for field in DYNAMIC_FIELDS for stat in STAT_NAMES] + COMMAND_FIELDS
KNOWN_SPLITS = ("train", "validation", "test")
ALL_SPLITS = (*KNOWN_SPLITS, "unknown")


def csv_rows(path):
    with path.open(encoding="utf-8", newline="") as file:
        return list(csv.DictReader(file))


def history_view(x, frames):
    return np.lib.stride_tricks.sliding_window_view(x, frames, axis=0).swapaxes(1, 2)


def statistics(history, dt=0.02):
    history = np.asarray(history, dtype=np.float64)
    x = history[..., :42]
    duration = (x.shape[-2] - 1) * dt
    out = np.stack([x[..., -1, :], x.mean(axis=-2), x.std(axis=-2),
                    x.min(axis=-2), x.max(axis=-2), (x[..., -1, :] - x[..., 0, :]) / duration], axis=-1)
    return np.concatenate((out.reshape(*history.shape[:-2], 252), history[..., -1, 42:]), axis=-1).astype(np.float32)


class RolloutWindows:
    """Lazy access by split, keeping only a bounded cache of raw episode arrays."""

    def __init__(self, root, split, representation="sequence", normalize=False, cache_episodes=4):
        self.root = Path(root)
        if representation not in {"sequence", "stats"} or split not in ALL_SPLITS or cache_episodes < 0:
            raise ValueError("Unknown split, representation, or cache size")
        self.representation = representation
        self.rows = [row for row in csv_rows(self.root / "splits.csv") if row["split"] == split]
        frozen = json.loads((self.root / "config.json").read_text(encoding="utf-8"))["frozen"]
        self.frames = frozen["history_frames"]
        with np.load(self.root / "targets.npz", allow_pickle=False) as source:
            self.offsets = source["episode_offsets"]
            assert all(source["episode_ids"][int(row["raw_index"])] == row["trajectory_id"] for row in self.rows)
            self.label = source["label"]
            self.valid = source["label_valid"]
            self.future = source["future_state_index"]
            self.future_mask = source["future_state_valid"]
        self.anchors = []
        counts = [0]
        for row in self.rows:
            track = int(row["raw_index"])
            start, stop = self.offsets[track:track + 2]
            anchors = np.flatnonzero(self.valid[start:stop].any(axis=1)).astype(np.int32)
            self.anchors.append(anchors)
            counts.append(counts[-1] + len(anchors))
        self.counts = np.asarray(counts)
        self.cache_size = cache_episodes
        self.cache = OrderedDict()
        self.norm = None
        if normalize:
            key = "statistics_255" if representation == "stats" else "sequence_45"
            norms = json.loads((self.root / "normalization.json").read_text(encoding="utf-8"))
            self.norm = tuple(np.asarray(norms[key][f], dtype=np.float32) for f in ("mean", "scale"))

    def __len__(self):
        return int(self.counts[-1])

    def __getstate__(self):
        return dict(self.__dict__, cache=OrderedDict())

    def _position(self, index):
        if index < 0:
            index += len(self)
        if not 0 <= index < len(self):
            raise IndexError(index)
        episode = int(np.searchsorted(self.counts, index, side="right") - 1)
        tick = int(self.anchors[episode][index - self.counts[episode]])
        row = self.rows[episode]
        offset = int(self.offsets[int(row["raw_index"])])
        return episode, tick, offset, row

    def _load(self, episode, row):
        if episode in self.cache:
            self.cache.move_to_end(episode)
            return self.cache[episode]
        with np.load(self.root / row["file"], allow_pickle=False) as raw:
            data = (raw["input_45"], raw["time_s"])
        if self.cache_size:
            self.cache[episode] = data
            if len(self.cache) > self.cache_size:
                self.cache.popitem(last=False)
        return data

    def _input(self, states, tick):
        x = states[tick - self.frames + 1:tick + 1].copy()
        if self.representation == "stats":
            x = statistics(x)
        if self.norm is not None:
            x = (x - self.norm[0]) / self.norm[1]
        return x

    def inputs(self, index):
        """Features alone, using only this episode's current and preceding control frames."""
        episode, tick, _, row = self._position(index)
        states, _ = self._load(episode, row)
        return self._input(states, tick)

    def __getitem__(self, index):
        episode, tick, offset, row = self._position(index)
        states, times = self._load(episode, row)
        loc = offset + tick
        indices = self.future[loc]
        state_valid = self.future_mask[loc]
        future_state = np.full((3, 30), np.nan, dtype=np.float32)
        future_state[state_valid] = states[indices[state_valid], :30]
        return dict(x=self._input(states, tick), label=self.label[loc].copy(), label_valid=self.valid[loc].copy(),
                    target_state=future_state, target_state_valid=state_valid.copy(),
                    episode_id=row["trajectory_id"], frame=tick, time_s=float(times[tick]))
