"""Read-only review of QuadWorld's published evidence, using Python 3.11+."""
import argparse
import csv
import hashlib
import json
import math
from collections import Counter, defaultdict
from itertools import product
from pathlib import Path
from statistics import mean

ROOT = Path(__file__).resolve().parents[1]
E4 = ROOT / "stage05e4"
FINAL = E4 / "final"
TEST = FINAL / "independent"
RESULTS = TEST / "results"
MODELS = ("classifier", "full", "short", "fusion", "current")
SEEDS = ("2027", "2028", "2029")
KEYS = {f"{m}_{s}" for m, s in product(MODELS, SEEDS)}


def check(ok, context):
    if not ok:
        raise ValueError(f"Archive mismatch: {context}")


def read(file):
    return (ROOT / file).read_text(encoding="utf-8-sig")


def doc(file):
    return json.loads(read(file))


def rows(file):
    with (ROOT / file).open(encoding="utf-8-sig", newline="") as stream:
        yield from csv.DictReader(stream)


def digest(file):
    with (ROOT / file).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def verify(file, expected):
    check(digest(file) == expected, file)


def datasets(local):
    # Public metadata and original binary locations deliberately differ.
    versions = [
        ("stage02/dataset/splits.csv", "stage02/dataset", 1623,
         dict(train=3150, validation=675, test=675, unknown=500)),
        ("stage05e1/matched/manifest.csv", "outputs/stage05e1/matched", 46, {"pilot": 200}),
        ("stage05e2/dataset/splits.csv", "outputs/stage05e2/dataset", 244,
         dict(train=600, validation=200, test=200)),
        (TEST / "manifest.csv", "outputs/stage05e4_final/independent", 181,
         dict(independent_test=800)),
    ]
    seeds = set()
    for i, (file, directory, events, splits) in enumerate(versions):
        data = list(rows(file))
        check(Counter(r.get("split", "pilot") for r in data) == splits, file)
        check(sum(r["termination"] == "physical_instability" for r in data) == events, file)
        check(len({r["sha256"] for r in data}) == len(data), file)
        groups = defaultdict(list)
        for r in data:
            groups[r.get("source_group") or r["group"]].append(r)
            if local:
                verify(Path(directory) / (r.get("file") or r["trajectory"]), r["sha256"])
        for group, members in groups.items():
            check(len({(r["seed"], r.get("split")) for r in members}) == 1, group)
            if i:
                check(sorted(r["arm"] for r in members) == ["L", "LP", "N", "P"], group)
            seed = members[0]["seed"]
            check(seed not in seeds, group)
            seeds.add(seed)
        if not i:
            check(len(groups) == 5000 and sum(int(r["control_updates"]) for r in data) == 1241413, file)
        print(f"{directory}: {len(data)} tracks, {len(groups)} groups, {events} events")
    def cells(plan):
        return {(x["direction"], x["mu_bin"], x["duration_ticks"]) for x in plan}
    new = cells(doc(E4 / "design/holdout_design.json"))
    old = cells(doc("stage05e2/design.json") + doc("stage05e2/probe_plan.json"))
    check(len(new) == 10 and new.isdisjoint(old), "independent parameter cells")


def provenance(local):
    for line in read(E4 / "SHA256SUMS").splitlines():
        expected, name = line.split("  ", 1)
        verify(name, expected)
    check(doc("configs/stage01.json") == doc("stage01/validated/config.json"), "A1 configuration")
    assets = doc("stage01/validated/summary.json")["assets_sha256"]
    check(assets == {k: v for k, v in doc(TEST / "started.json")["simulation"].items()
                     if k.startswith("assets/")}, "A1 assets")
    seal = digest(FINAL / "joint.json")
    joint = doc(FINAL / "joint.json")
    audit = doc(FINAL / "audit.json")
    check(audit["passed"] and audit["seal"] == seal, "audit")
    check(set(joint["models"]) == KEYS, "model seeds")
    aliases = {
        "outputs/stage05e3/joint.json": "stage05e3/joint.json",
        "outputs/stage05e3/input/normalization.json": "stage02/dataset/normalization.json",
        "outputs/stage05e4/holdout_design.json": E4 / "design/holdout_design.json",
        "outputs/stage05e4_ready/upload.json": E4 / "ready/upload.json",
    }
    for name, h in joint["hashes"].items():
        public = aliases.get(name, name.replace("outputs/stage05e4_final/", "stage05e4/final/"))
        verify(public, h)
        if local and name.startswith("outputs/"):
            verify(name, h)
    for name, h in doc(E4 / "ready/upload.json")["files"].items():
        if local or not name.startswith("outputs/"):
            verify(name, h)
    if local:
        for name, h in doc(TEST / "started.json")["simulation"].items():
            verify(name, h)
        for model in joint["models"].values():
            verify(model["path"], model["sha"])
        verify("outputs/stage05e4_final/runs05e4.tar.gz", doc(FINAL / "receipt.json")["sha256"])
    complete = doc(TEST / "complete.json")
    check(complete["seal"] == seal and joint["utc"] < doc(TEST / "started.json")["utc"], "freeze order")
    for name, h in complete["files"].items():
        if name != "frames.npz":
            verify(TEST / name, h)
        if local:
            verify(Path("outputs/stage05e4_final/independent") / name, h)
    for split in ("validation", "independent", "regression"):
        record = doc(FINAL / split / "done.json")
        check(record["seal"] == seal and len(record["runs"]) == 15, split)
        check({r["key"] for r in record["runs"]} == KEYS, split)
        for r in record["runs"]:
            check(r["token"]["weights"] == joint["models"][r["key"]]["sha"], r["key"])
            if local:
                for f, h in r["files"].items():
                    verify(Path("outputs/stage05e4_final") / split / r["key"] / f, h)
    return joint["models"]


def training(models):
    jobs = defaultdict(list)
    for r in rows(FINAL / "training.csv"):
        jobs[r["key"]].append(r)
        check(int(r["updates"]) == 655 and int(r["windows"]) == 167436, r["key"])
    check(set(jobs) == {f"{m}_{s}" for m, s in product(MODELS[2:], SEEDS)}, "new runs")
    for name, history in jobs.items():
        check([int(r["epoch"]) for r in history] == list(range(1, 21)), name)
        best = max(history, key=lambda r: float(r["ap1"]))
        check(int(best["epoch"]) == models[name]["best_epoch"], name)
        check(float(best["ap1"]) == models[name]["gpu_ap"], name)
    check(len(list(rows("stage05/thresholds.csv"))) == 21, "V1 thresholds")
    print("V1 1 s AP (test / unknown)")
    scores = defaultdict(list)
    for r in rows("stage05/classification.csv"):
        if float(r["horizon_s"]) == 1:
            scores[r["model"], r["split"]].append(float(r["ap"]))
    for model in sorted({k[0] for k in scores}):
        print(f"  {model:16} {mean(scores[model, 'test']):.4f} / {mean(scores[model, 'unknown']):.4f}")
    for r in rows("stage05e3/delivery/primary.csv"):
        if (r["split"], r["m"], r["subset"]) == ("v2test", "full", "v2_LP"):
            print(f"05E.3 LP RSSM {r['arm']} recall={float(r['event_recall_mean']):.2%}")


def key(row):
    return tuple(row[k] for k in ("model", "seed", "mode", "rule"))


def evaluate(models):
    expected = set(product(MODELS, SEEDS, ("one", "blend"), ("k3", "graded")))
    policies = list(rows(FINAL / "policies.csv"))
    check(len(policies) == 60 and {key(r) for r in policies} == expected, "alarm grid")
    for r in policies:
        m, s, mode, rule = key(r)
        policy = models[f"{m}_{s}"]["alarm"][mode][rule]
        for field in ("threshold", "high", "false_alarms"):
            check(float(r.get(field) or 0) == policy.get(field, 0), key(r))
        check(float(r["fa_per_negative_min"]) <= 0.5, key(r))
    index = {r["id"]: r["onset"] for r in doc(TEST / "index.json")}
    totals = defaultdict(Counter)
    seen = defaultdict(set)
    for r in rows(RESULTS / "events.csv"):
        k, uid = key(r), r["id"]
        check(uid not in seen[k] and int(r["event"]) == (index[uid] >= 0), (k, uid))
        seen[k].add(uid)
        count = totals[k]
        lead = index[uid] - int(r["alarm_ms"]) if r["alarm_ms"] else 0
        check(0 <= lead <= 1000 and int(r["hit"]) == (lead > 0), (k, uid))
        count["event_recall"] += lead > 0
        for ms in (50, 100, 200):
            count[f"success{ms}"] += lead >= ms
        count["false"] += int(r["false_alarms"])
        count["negative"] += int(r["negative_steps"])
    check(set(totals) == expected and all(ids == index.keys() for ids in seen.values()), "event grid")
    metrics = {}
    for r in rows(RESULTS / "alarms.csv"):
        if r["subset"] != "all":
            continue
        k = key(r)
        c = totals[k]
        check(int(r["events"]) == 181 and c["negative"] == 154816, k)
        v = {a: c[a] / 181 for a in ("event_recall", "success50", "success100", "success200")}
        v["fa_per_min"] = c["false"] * 3000 / c["negative"]
        check(all(math.isclose(float(r[a]), b, abs_tol=1e-10) for a, b in v.items()), k)
        metrics[k] = v
    check(set(metrics) == expected, "alarm summaries")
    for r in rows(RESULTS / "classification.csv"):
        if r["subset"] != "all":
            continue
        m, s = r["model"], r["seed"]
        j = ("200", "500", "1000").index(r["ms"])
        check(float(r["threshold"]) == models[f"{m}_{s}"]["cuts"][j], (m, s, j))
        check(sum(int(r[f]) for f in ("tp", "tn", "fp", "fn")) == int(r["n"]), (m, s, j))
        if j == 2:
            metrics[m, s, "one", "k3"]["ap"] = float(r["ap"])
    def score(model, field):
        return mean(metrics[model, s, "one", "k3"][field] for s in SEEDS)
    for r in rows(RESULTS / "paired_ci.csv"):
        check(int(r["valid"]) == 5000 and float(r["lo"]) <= float(r["hi"]), "bootstrap")
        if (r["comparison"], r["mode"], r["rule"]) == ("model", "one", "k3"):
            diff = score(r["a"], r["metric"]) - score(r["b"], r["metric"])
            check(abs(diff - float(r["delta"])) < 1e-9, r["metric"])
    print("05E.4 independent (one/k3): AP1, event recall, >=100 ms, false alarms/negative min")
    for m in MODELS:
        print(f"  {m:16}", *(f"{score(m, f):.5f}" for f in ("ap", "event_recall", "success100", "fa_per_min")))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--local", action="store_true", help="also verify private inputs and results")
    local = parser.parse_args().local
    frozen_models = provenance(local)
    datasets(local)
    training(frozen_models)
    evaluate(frozen_models)
    print("PASS", "with local files" if local else "public evidence only")
