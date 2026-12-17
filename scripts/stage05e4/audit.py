"""Independent delivery checks, including signal-time and lead counts."""
import hashlib
import json
from collections import defaultdict
from pathlib import Path
import numpy as np
from quadworld.protocol05e4 import DEST as D,TEST,PLAN,frozen,SEAL,KEYS,DESIGN
from quadworld.alarm05 import read_json,csv_rows,verify,digest,utc,require,write_json,write_csv
from quadworld.summary05 import stats

R=TEST/"results"


def main():
    doc=frozen()
    proof=read_json(D/"receipt.json")
    require(len(proof["jobs"])==12 and proof["checked"]==66,"download")
    verify(D/"runs05e4.tar.gz",proof["sha256"])
    for k,h in proof["logs"].items():
        verify(D/k,h)
    require((D/"collect.log").read_text().strip().endswith("VERIFIED"),"remote collect")
    for line in (D/"received/RESULTS.sha256").read_text().splitlines():
        h,f=line.split("  ",1)
        verify(D/"received"/f,h)
    for split in ("validation","regression","independent"):
        info=read_json(D/split/"done.json")
        require(info["seal"]==digest(SEAL) and [r["key"] for r in info["runs"]]==KEYS,"prediction index")
        for r in info["runs"]:
            require(r["token"]["weights"]==doc["models"][r["key"]]["sha"],"checkpoint")
            for f,v in r["files"].items():
                verify(D/split/r["key"]/f,v)
    require(len(csv_rows(D/"training.csv"))==180 and len(csv_rows(D/"policies.csv"))==60,"dimensions")
    design=read_json(DESIGN)
    old=read_json(Path("outputs/stage05e2/design.json"))+read_json(Path("outputs/stage05e2/probe_plan.json"))
    def cells(items):
        return {(x["direction"],x["mu_bin"],x["duration_ticks"]) for x in items}
    require(cells(old).isdisjoint(cells(design)) and len(cells(design))==10,"unseen design")
    idx=read_json(TEST/"index.json")
    rows=csv_rows(TEST/"manifest.csv")
    require(len(rows)==len(idx)==800 and len(set(r["group"] for r in idx))==200,"size")
    for i,r in enumerate(rows):
        require(r["id"]==idx[i]["id"]==design[i//4]["group"]+"_"+r["arm"],"row order")
        verify(TEST/r["trajectory"],r["sha256"])
    n=sum(x["onset"]>=0 for x in idx)
    table=defaultdict(list)
    for r in csv_rows(R/"events.csv"):
        tag=tuple(r[k] for k in ("model","seed","mode","rule"))
        table[tag].append(r)
    require(len(table)==60,"alarm sets")
    for group in table.values():
        require(len(group)==800,"event count")
        for r,v in zip(group,idx):
            require(r["id"]==v["id"] and int(r["event"])==(v["onset"]>=0),"alignment")
            ms=v["onset"]-int(r["alarm_ms"]) if r["alarm_ms"] else 0
            require(0<=ms<=1000 and bool(ms)==bool(int(r["hit"])) and
                    all(int(r["success"+str(k)])==(ms>=k) for k in PLAN["lead_ms"]),"lead")
    def select(r):
        return r["subset"]=="all" and r.get("mode","one")=="one" and r.get("rule","k3")=="k3"
    results={}
    for r in csv_rows(R/"alarms.csv"):
        if not select(r):
            continue
        rows=table[r["model"],r["seed"],"one","k3"]
        require(abs(sum(int(t["hit"]) for t in rows)/n-float(r["event_recall"]))<1e-10,"recall")
        for k in PLAN["lead_ms"]:
            require(abs(sum(int(t["success"+str(k)]) for t in rows)/n-float(r["success"+str(k)]))<1e-10,"success")
        results[r["model"],r["seed"]]=r
    for r in csv_rows(R/"classification.csv"):
        if select(r):
            require(int(r["n"])==sum(int(r[k]) for k in ("tp","fp","tn","fn")),"matrix")
            if r["ms"]=="1000":
                results[r["model"],r["seed"]]["ap"]=r["ap"]
    paired=csv_rows(R/"paired_ci.csv")
    for r in paired:
        if r["comparison"]=="model" and r["mode"]=="one" and r["rule"]=="k3":
            v=np.mean([float(results[r["a"],str(s)][r["metric"]])-float(results[r["b"],str(s)][r["metric"]]) for s in PLAN["seeds"]])
            require(abs(v-float(r["delta"]))<1e-9 and int(r["valid"])==5000,"paired")
    with np.load(R/"draws.npz") as x:
        require(x["weights"].shape==(5000,200) and (x["weights"].sum(1)==200).all(),"bootstrap")
    for seed in PLAN["seeds"]:
        times=csv_rows(D/"timing"/str(seed)/"times.csv")
        require(len(times)==1600,"timing")
    counts=csv_rows(D/"timing/replay.csv")
    require(len(counts)==240 and len(csv_rows(D/"occlusion.csv"))==18,"diagnostic")
    write_csv(D/"timing/summary.csv",stats(counts,["model","mode","rule","scenario"],
              ["event_recall","success50","success100","success200","fa_per_min","dropped","late_notifications"]))
    write_csv(D/"occlusion_summary.csv",stats(csv_rows(D/"occlusion.csv"),["model","intervention"],
              ["ap200","ap500","ap1000","event_recall","success50","success100","success200","fa_per_min","abs_change"]))
    audit=dict(utc=utc(),seal=digest(SEAL),training_runs=9,updates=117900,old_models=6,checkpoints=15,
               rules=60,tracks=800,groups=200,events=n,arm_sets=len(table),resamples=5000,passed=True)
    write_json(D/"audit.json",audit)
    print(audit)


if __name__=="__main__":
    main()
