"""Build one immutable feature cache from the frozen stage 02 records."""

import argparse
import csv
from hashlib import file_digest, sha256
import json
from pathlib import Path
from time import perf_counter

import numpy as np

from .data02 import STATS_FIELDS, csv_rows, history_view, statistics


def digest(path):
    with Path(path).open("rb") as f:
        return file_digest(f, "sha256").hexdigest()


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def write_json(path, data):
    path = Path(path)
    temp = path.with_suffix(path.suffix + ".partial")
    temp.write_text(json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False)+"\n", encoding="utf-8")
    temp.replace(path)


def write_csv(path, rows):
    keys = list(dict.fromkeys(key for row in rows for key in row))
    with Path(path).open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=keys)
        writer.writeheader()
        writer.writerows(rows)


def frozen_data(root):
    root = Path(root)
    proof = read_json(root/"delivery_checks.json")
    assert proof["passed"] and proof["formally_audited_trajectories"] == 5000
    for name, sha in proof["sha256"].items():
        if digest(root/name) != sha:
            raise ValueError(f"Stage 02 artifact changed: {name}")
    records = csv_rows(root/"splits.csv")
    assert len(records) == 5000 and len({r["source_group"] for r in records}) == 5000
    assert [int(r["raw_index"]) for r in records] == list(range(5000))
    with np.load(root/"targets.npz", allow_pickle=False) as source:
        offsets = source["episode_offsets"]
        ys = source["label"]
        np.testing.assert_array_equal(source["label_valid"], ys != -1)
        np.testing.assert_array_equal(source["episode_ids"], [r["trajectory_id"] for r in records])
    frozen = read_json(root/"config.json")["frozen"]
    assert frozen["history_frames"] == 25 and frozen["horizons_s"] == [0.2, 0.5, 1.0]
    return proof["sha256"], records, offsets, ys


def count_labels(y):
    return np.stack([(y == 0).sum(axis=0), (y == 1).sum(axis=0)], axis=1)


def matrix_cache(root, dest, split, stride):
    source_hashes, records, offsets, ys = frozen_data(root)
    dest = Path(dest)/split
    dest.mkdir(parents=True, exist_ok=True)
    facts = dict(split=split, stride=stride, source={n:source_hashes[n] for n in
                 ("splits.csv","targets.npz","config.json","normalization.json")},
                 names=STATS_FIELDS, feature_source_sha256=digest(Path(__file__).with_name("data02.py")))
    manifest_path = dest/"manifest.json"
    if manifest_path.exists():
        stored = read_json(manifest_path)
        assert all(stored[k] == v for k,v in facts.items())
        assert all(digest(dest/name)==value for name,value in stored["cache_sha256"].items())
        return stored
    start = perf_counter()
    assert (split == "train" and stride > 1) or (split != "train" and stride == 1)
    jobs = []
    full_counts = np.zeros((3,2), dtype=np.int64)
    for row in records:
        if row["split"] != split:
            continue
        episode = int(row["raw_index"])
        a,b = offsets[episode:episode+2]
        labels = ys[a:b]
        full = np.flatnonzero((labels != -1).any(axis=1))
        full_counts += count_labels(labels)
        id_ = row["trajectory_id"]
        phase = int.from_bytes(sha256(id_.encode()).digest()[:4],"little") % stride
        chosen = full[phase::stride]
        assert len(chosen) and chosen[0] >= 24
        jobs.append((row, chosen, labels[chosen], len(full)))
    n = sum(len(chosen) for _,chosen,_,_ in jobs)
    x = np.lib.format.open_memmap(dest/"x.npy", mode="w+", dtype=np.float32, shape=(n,255))
    y = np.lib.format.open_memmap(dest/"y.npy", mode="w+", dtype=np.int8, shape=(n,3))
    idx = np.lib.format.open_memmap(dest/"index.npy", mode="w+", dtype=np.int32, shape=(n,2))
    at = 0
    first_checks = 0
    episode_summary = []
    for row, frames, labels, original_n in jobs:
        raw = Path(root)/row["file"]
        assert digest(raw) == row["sha256"]
        with np.load(raw,allow_pickle=False) as packed:
            observations = packed["input_45"]
            stamp = packed["time_s"][frames]
        np.testing.assert_allclose(stamp,frames*.02,rtol=0,atol=1e-8)
        batch = statistics(history_view(observations,25)[frames-24])
        assert np.isfinite(batch).all() and batch.shape==(len(frames),255)
        if first_checks < 5:
            k = int(frames[0])
            np.testing.assert_array_equal(batch[0],statistics(observations[k-24:k+1]))
            poisoned = observations.copy()
            poisoned[k+1:] = 999
            np.testing.assert_array_equal(batch[0],statistics(history_view(poisoned,25)[k-24]))
            first_checks += 1
        end = at+len(frames)
        x[at:end],y[at:end] = batch,labels
        idx[at:end,0],idx[at:end,1] = int(row["raw_index"]),frames
        episode_summary.append(dict(raw_index=int(row["raw_index"]),episode_id=row["trajectory_id"],
                                    source_group=row["source_group"],kind=row["kind"],
                                    event=bool(row["event_onset_s"]),begin=at,end=end,
                                    full_usable_anchors=original_n,
                                    control_updates=int(row["control_updates"])))
        at=end
    assert at==n
    counts=count_labels(y)
    for mm in (x,y,idx):
        mm.flush()
    write_csv(dest/"episodes.csv",episode_summary)
    result = dict(**facts, elapsed_s=perf_counter()-start, episodes=len(jobs), rows=n,
                  effective_negative_positive=counts.tolist(), full_negative_positive=full_counts.tolist(),
                  sample_causal_checks=first_checks, raw_trajectory_hashes_verified=len(jobs),
                  cache_sha256={p:digest(dest/p) for p in ("x.npy","y.npy","index.npy","episodes.csv")})
    write_json(manifest_path,result)
    print(f"Cached {split}: {len(jobs)} trajectories, {n} anchors, {result['elapsed_s']:.1f}s",flush=True)
    return result


class Cache:
    def __init__(self, directory):
        self.path=Path(directory)
        self.x=np.load(self.path/"x.npy",mmap_mode="r",allow_pickle=False)
        self.y=np.load(self.path/"y.npy",mmap_mode="r",allow_pickle=False)
        self.idx=np.load(self.path/"index.npy",mmap_mode="r",allow_pickle=False)
        self.episodes=csv_rows(self.path/"episodes.csv")


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--config",type=Path,default=Path("configs/stage03a.json"))
    cli.add_argument("--out",type=Path,required=True)
    args=cli.parse_args()
    config=read_json(args.config)
    for name,stride in [("train",config["train_stride"]),("validation",1)]:
        matrix_cache(config["dataset"],args.out/"cache",name,stride)
