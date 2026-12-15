"""Fix grouped splits and fit exact train-only normalization and feature statistics."""

import argparse
from collections import Counter, defaultdict
import csv
from functools import lru_cache
from hashlib import sha256
from itertools import combinations
from pathlib import Path
import time

import numpy as np

from .collect02 import canonical, file_hash, load_json, read_rows
from .data02 import (ALL_SPLITS, INPUT_FIELDS, KNOWN_SPLITS, STATS_FIELDS, RolloutWindows,
                     history_view, statistics)
from .pilot import write_json


def write_csv(path, fields, rows):
    with path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def allocate_strata(sizes, percentages):
    """Round a stratum-by-split table with the exact requested global margins."""
    percentages = np.asarray(percentages, dtype=int)
    needs = np.asarray(sizes)[:, None] * percentages
    quota = needs // 100
    global_size = len(needs) and sum(sizes)
    global_target, residues = np.divmod(global_size * percentages, 100)
    row_left = sizes - quota.sum(axis=1)
    for j in np.argsort(-residues, kind="stable")[:global_size - global_target.sum()]:
        global_target[j] += 1
    @lru_cache(maxsize=None)
    def assign(i, remaining):
        if i == len(sizes):
            return (0, ()) if not any(remaining) else None
        best = None
        for columns in combinations(range(len(percentages)), row_left[i]):
            if any(not remaining[j] for j in columns):
                continue
            rest = tuple(value - (j in columns) for j, value in enumerate(remaining))
            child = assign(i+1, rest)
            if child is not None:
                score = child[0] + sum(needs[i, j] % 100 for j in columns)
                if best is None or score > best[0]:
                    best = score, (columns,) + child[1]
        return best

    solution = assign(0, tuple(global_target - quota.sum(axis=0)))
    if solution is None:
        raise RuntimeError("Split margins cannot be satisfied within rounding error")
    for i, columns in enumerate(solution[1]):
        quota[i, list(columns)] += 1
    return quota, global_target


def fixed_split(rows, design):
    # Every formal reset has its own seed. Refuse to split any repeated source independently.
    assert len({row["source_group"] for row in rows}) == len(rows)
    strata = defaultdict(list)
    membership = {}
    for i, row in enumerate(rows):
        if row["kind"] == "unknown_combination":
            membership[i] = "unknown"
        else:
            strata[row["kind"], row["event_onset_s"] is not None].append(i)
    keys = sorted(strata)
    sizes = np.asarray([len(strata[key]) for key in keys])
    quota, total = allocate_strata(sizes, design["split_percent"])
    rng = np.random.default_rng(design["split_seed"])
    for key, goals in zip(keys, quota):
        ordered = sorted(strata[key], key=lambda i: rows[i]["trajectory_id"])
        ranked = rng.permutation(ordered)
        cuts = np.r_[0, np.cumsum(goals)]
        for j, split in enumerate(KNOWN_SPLITS):
            membership.update({int(i): split for i in ranked[cuts[j]:cuts[j+1]]})
    assert [list(membership.values()).count(split) for split in KNOWN_SPLITS] == total.tolist()
    return [membership[i] for i in range(len(rows))]


class Moments:
    def __init__(self, width):
        self.count = 0
        self.mean = np.zeros(width)
        self.m2 = np.zeros(width)

    def add(self, x):
        x = np.asarray(x, dtype=np.float64)
        if not len(x):
            return
        mean = x.mean(axis=0)
        size = self.count + len(x)
        delta = mean - self.mean
        self.m2 += np.square(x - mean).sum(axis=0) + delta**2 * self.count * len(x) / size
        self.mean += delta * len(x) / size
        self.count = size

    def result(self, fields):
        if not self.count:
            raise ValueError("No training values for normalization")
        std = np.sqrt(self.m2 / self.count)
        return dict(count=self.count, names=fields, mean=self.mean.tolist(), std=std.tolist(),
                    scale=np.where(std <= 1e-12, 1., std).tolist(),
                    constant_columns=np.flatnonzero(std <= 1e-12).tolist())


def training_statistics(root, rows, offsets, label, frames):
    sequence, features = Moments(45), Moments(255)
    counts = np.zeros((3, 2), dtype=np.int64)
    fitted = []
    for row in rows:
        if row["split"] != "train":
            continue
        index = row["raw_index"]
        start, stop = offsets[index:index + 2]
        y = label[start:stop]
        anchors = np.flatnonzero((y != -1).any(axis=1))
        if not len(anchors):
            continue
        with np.load(root / row["file"], allow_pickle=False) as archive:
            x = archive["input_45"]
        # Count each training frame once if it belongs to any valid past window.
        cover = np.zeros(len(x) + 1, dtype=int)
        np.add.at(cover, anchors - frames + 1, 1)
        np.add.at(cover, anchors + 1, -1)
        sequence.add(x[np.cumsum(cover[:-1]) > 0])
        features.add(statistics(history_view(x, frames)[anchors - frames + 1]))
        counts[:, 0] += (y == 0).sum(axis=0)
        counts[:, 1] += (y == 1).sum(axis=0)
        fitted.append(row["trajectory_id"])
    assert set(fitted) == {row["trajectory_id"] for row in rows if row["split"] == "train"}
    assert (counts > 0).all()
    weights = counts.sum(axis=1)[:, None] / (2 * counts)
    return dict(fit_split="train", units="population_std", trajectory_count=len(fitted),
                train_ids_sha256=sha256("\n".join(sorted(fitted)).encode()).hexdigest(),
                sequence_45=sequence.result(INPUT_FIELDS), statistics_255=features.result(STATS_FIELDS),
                class_counts_negative_positive=counts.tolist(), balanced_weights_negative_positive=weights.tolist(),
                positive_weight_for_bce=(counts[:, 0] / counts[:, 1]).tolist())


def build(root):
    start = time.perf_counter()
    manifest = load_json(root / "config.json")
    assert load_json(root / "quality.json")["passed"]
    rows = read_rows(root / "run.jsonl")
    membership = fixed_split(rows, manifest["design"])
    with np.load(root / "targets.npz", allow_pickle=False) as targets:
        offsets, label, history = [targets[key] for key in ("episode_offsets", "label", "history_eligible")]
        np.testing.assert_array_equal(targets["episode_ids"], [row["trajectory_id"] for row in rows])
    split_rows, events = [], []
    counts = defaultdict(Counter)
    group_map = defaultdict(set)
    for i, (row, split) in enumerate(zip(rows, membership)):
        fields = ("trajectory_id", "source_group", "seed", "sha256", "file", "kind", "outcome",
                  "termination", "event_onset_s", "event_confirmed_s", "event_cause", "control_updates")
        item = {key: row[key] for key in fields}
        split_rows.append(dict(raw_index=i, split=split, **item))
        group_map[split].add(row["source_group"])
        a, b = offsets[i:i+2]
        y = label[a:b]
        outcome = row["event_onset_s"] is not None
        counts[split, row["kind"]].update(trajectories=1, events=int(outcome),
                                         control_updates=row["control_updates"],
                                         usable_anchors=int((y != -1).any(axis=1).sum()))
        for j, suffix in enumerate(("02", "05", "10")):
            counts[split, row["kind"]].update({f"positive_{suffix}": int((y[:, j] == 1).sum()),
                                              f"negative_{suffix}": int((y[:, j] == 0).sum())})
        if outcome:
            onset = row["event_onset_s"]
            lo = int(np.ceil((onset - 1.0) / .02 - 1e-9))
            hi = int(np.ceil(onset / .02 - 1e-9))
            warning_ready = lo >= 0 and hi <= b - a and bool(history[a+lo:a+hi].all())
            events.append(dict(trajectory_id=row["trajectory_id"], split=split, kind=row["kind"],
                               source_group=row["source_group"], cause=row["event_cause"],
                               time_first_s=onset, time_confirmed_s=row["event_confirmed_s"],
                               confirmation_delay_s=row["event_confirmed_s"] - onset,
                               full_one_second_warning_history=warning_ready))
    assert len(set.union(*group_map.values())) == sum(map(len, group_map.values()))
    assert all((split == "unknown") == (row["kind"] == "unknown_combination")
               for row, split in zip(rows, membership))
    rejected = read_rows(root / "rejected.jsonl")
    rejected_overlap = sum(len({row[field] for row in rows} & {row[field] for row in rejected})
                           for field in ("trajectory_id", "seed", "source_group", "sha256"))
    assert rejected_overlap == 0
    split_path = root / "splits.csv"
    write_csv(split_path, split_rows[0].keys(), split_rows)
    write_csv(root / "events.csv", events[0].keys(), events)
    coverage = [dict(split=split, kind=kind, **count) for (split, kind), count in sorted(counts.items())]
    write_csv(root / "coverage.csv", coverage[0].keys(), coverage)
    norm = training_statistics(root, split_rows, offsets, label, manifest["frozen"]["history_frames"])
    norm["splits_sha256"] = file_hash(split_path)
    write_json(root / "normalization.json", norm)
    checks = []
    for split in ALL_SPLITS:
        seq = RolloutWindows(root, split, "sequence", normalize=True)
        stat = RolloutWindows(root, split, "stats", normalize=False)
        assert len(seq) == len(stat) > 0
        endpoints = {0, len(seq) // 2, len(seq)-1}
        for index in endpoints:
            item = seq[index]
            assert item["x"].shape == (25, 45) and stat.inputs(index).shape == (255,)
            assert item["label"].shape == (3,) and item["target_state"].shape == (3, 30)
            episode, tick, _, row = stat._position(index)
            x, _ = stat._load(episode, row)
            original = stat.inputs(index)
            modified = x.copy()
            modified[tick+1:] = 1000
            np.testing.assert_array_equal(original, stat._input(modified, tick))
            np.testing.assert_array_equal(seq.inputs(index), seq._input(modified, tick))
            assert np.isfinite(item["x"]).all() and np.isfinite(original).all()
        total = sum((v for (s, _), v in counts.items() if s == split), Counter())
        for h in ("02", "05", "10"):
            if not manifest["pilot"] or split != "unknown":
                assert total[f"positive_{h}"] > 0 and total[f"negative_{h}"] > 0, (split, h)
        checks.append(dict(split=split, **total,
                           event_with_full_warning_history=sum(e["full_one_second_warning_history"] for e in events
                                                               if e["split"] == split),
                           sampled_causal_input_checks=len(endpoints)*2))
    stats = dict(passed=True, split_sha256=file_hash(split_path), targets_sha256=file_hash(root / "targets.npz"),
                 normalization_sha256=file_hash(root / "normalization.json"), group_overlap_count=0,
                 quarantine_overlap_count=rejected_overlap, train_normalization_episodes=norm["trajectory_count"],
                 split_checks=checks, elapsed_s=time.perf_counter()-start)
    write_json(root / "split_checks.json", stats)
    print(canonical(stats), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run_dir", type=Path)
    build(parser.parse_args().run_dir)
