"""Check the complete stage 02 delivery against the audited corpus."""

import argparse
from collections import Counter
from pathlib import Path
import re

import numpy as np
from PIL import Image

from .collect02 import canonical, file_hash, load_json, read_rows
from .data02 import csv_rows
from .pilot import write_json


def check(root):
    names = ("config.json", "summary.json", "quality.json", "split_checks.json", "normalization.json",
             "targets.npz", "run.jsonl", "splits.csv", "events.csv", "coverage.csv", "session.jsonl",
             "rejected.jsonl", "video_checks.json", "replay_selection.json", "eda/summary.json",
             "eda/feature_correlation_255.csv", "eda/feature_quantiles_255.csv")
    hashes = {name: file_hash(root / name) for name in names}
    config, summary, quality, splitting, norm, visual = [
        load_json(root / name) for name in ("config.json", "summary.json", "quality.json", "split_checks.json",
                                            "normalization.json", "eda/summary.json")
    ]
    assert not config["pilot"]
    assert quality["passed"] and splitting["passed"] and norm["fit_split"] == "train"
    assert splitting["split_sha256"] == norm["splits_sha256"] == hashes["splits.csv"]
    assert splitting["targets_sha256"] == hashes["targets.npz"]
    assert splitting["normalization_sha256"] == hashes["normalization.json"]
    rows = read_rows(root / "run.jsonl")
    splits, events = (csv_rows(root / name) for name in ("splits.csv", "events.csv"))
    assert len(rows) == len(splits) == summary["tracks"] == quality["audited_trajectories"] == 5000
    assert len(list((root / "trajectories").glob("*.npz"))) == len(rows)
    assert Counter(row["kind"] for row in rows) == config["counts"]
    assert Counter(row["split"] for row in splits) == {"train": 3150, "validation": 675, "test": 675, "unknown": 500}
    assert {row["trajectory_id"] for row in events} == {row["trajectory_id"] for row in rows if row["event_onset_s"] is not None}
    assert len(events) == len({row["trajectory_id"] for row in events})
    assert norm["trajectory_count"] == 3150
    assert len(norm["sequence_45"]["scale"]) == 45 and len(norm["statistics_255"]["scale"]) == 255
    with np.load(root / "targets.npz", allow_pickle=False) as data:
        offsets = data["episode_offsets"]
        labels = data["label"]
        assert offsets[-1] == len(labels) and len(offsets) == 5001
        np.testing.assert_array_equal(offsets[1:] - offsets[:-1], [row["control_updates"] + 1 for row in rows])
        np.testing.assert_array_equal((labels == 1).sum(axis=0), quality["horizon_positive"])
        np.testing.assert_array_equal((labels == 0).sum(axis=0), quality["horizon_negative"])

    charts = sorted((root / "eda").glob("*.png"))
    assert len(charts) == 5
    for path in charts:
        with Image.open(path) as im:
            assert min(im.size) >= 450
            im.verify()
        hashes[path.relative_to(root).as_posix()] = file_hash(path)
    assert len(csv_rows(root / "eda/feature_quantiles_255.csv")) == 255
    assert len(csv_rows(root / "eda/feature_correlation_255.csv")) == 255
    videos = load_json(root / "video_checks.json")
    assert [Path(row["file"]).stem for row in videos] == load_json(root / "replay_selection.json")
    assert len(videos) == len({row["file"] for row in videos}) == len(list((root / "video").glob("*.mp4"))) == 6
    movies = Counter()
    for video in videos:
        rel = "video/" + video["file"]
        assert video["sha256"] == file_hash(root / rel) and video["decoded_frames"] > 1
        hashes[rel] = video["sha256"]
        selected = next(row for row in rows if row["trajectory_id"] == Path(video["file"]).stem)
        movies[selected["kind"]] += 1
    assert set(movies) == set(config["counts"])
    report = root.parent / "阶段02验证记录.md"
    for doc in (report, root.parent / "数据字典.md", root.parent / "复现指南.md", root.parent / "Baseline验证计划.md"):
        for link in re.findall(r"\]\(([^)]+)\)", doc.read_text(encoding="utf-8")):
            if "://" not in link and not link.startswith("#"):
                assert (doc.parent / link).exists(), f"{doc}: missing {link}"
    result = dict(passed=True, formally_audited_trajectories=len(rows), independent_event_records=len(events),
                  controls=summary["controls"], matplotlib_version=visual["matplotlib_version"],
                  formal_splits=Counter(row["split"] for row in splits), chart_files=len(charts),
                  video_files=len(videos), replay_coverage=movies, source_audit_preserved=(
                      Path("stage01/D5RL_A1审查.md").is_file() and Path("stage01/sources/d5rl_access.json").is_file()),
                  sha256=hashes)
    assert result["source_audit_preserved"]
    write_json(root / "delivery_checks.json", result)
    print(canonical({k: v for k, v in result.items() if k != "sha256"}), flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("dataset", type=Path)
    check(cli.parse_args().dataset)
