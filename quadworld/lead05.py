"""Paired lead times on the intersection and coverage of all eligible events."""
from pathlib import Path
from itertools import combinations
import argparse
import numpy as np
from .alarm05 import SEEDS, MODELS, verify, read_json, csv_rows, write_csv, require


def compute(root, out):
    receipt=read_json(root/"evaluated.json")
    for key in ("events.csv","warning.csv"):
        verify(root/key,receipt["sha256"][key])
    events=csv_rows(root/"events.csv")
    by_seed={}
    for r in events:
        index=by_seed.setdefault((r["split"],int(r["seed"]),r["model"]),{})
        require(r["id"] not in index and bool(r["lead_s"])==bool(int(r["hit"])),"duplicate or missing")
        index[r["id"]]=round(float(r["lead_s"])*1000,5) if r["lead_s"] else 0
    checks={(r["split"],int(r["seed"]),r["model"]):r for r in csv_rows(root/"warning.csv")}
    extra={(r["split"],int(r["seed"]),r["model"]):r for r in csv_rows(root/"lead_counts.csv")}
    paired,success=[],[]
    for split in ("validation","test","unknown"):
        for seed in SEEDS:
            for model in MODELS:
                key=split,seed,model
                lead=np.array(list(by_seed[key].values()))
                require(len(lead)==int(checks[key]["events"]) and sum(lead>0)==int(checks[key]["hits"]),"support")
                record=dict(split=split,seed=seed,model=model,events=len(lead),hits=int(sum(lead>0)))
                for ms in (100,200):
                    n=int(sum(lead>=ms))
                    require(n==int(extra[key][f"at_least{ms}ms"]),"cutoff mismatch")
                    record[f"n{ms}"]=n
                    record[f"rate{ms}"]=n/len(lead)
                success.append(record)
            order=["full",*[m for m in MODELS if m!="full"]]
            for left,right in combinations(order,2):
                a,b=[by_seed[split,seed,m] for m in (left,right)]
                require(a.keys()==b.keys(),"event list")
                ids=[i for i in a if a[i] and b[i]]
                diff=np.array([a[i]-b[i] for i in ids])
                paired.append(dict(split=split,seed=seed,left=left,right=right,common=len(ids),
                    left_only=sum(bool(a[i]) and not b[i] for i in a),
                    right_only=sum(bool(b[i]) and not a[i] for i in a),
                    earlier=int(sum(diff>0)),tied=int(sum(diff==0)),later=int(sum(diff<0)),
                    median_delta_ms=np.median(diff) if ids else None,mean_delta_ms=np.mean(diff) if ids else None))
    require(len(success)==63 and len(paired)==189,"incomplete")
    out.mkdir(exist_ok=True,parents=True)
    write_csv(out/"lead_paired_common.csv",paired)
    write_csv(out/"lead_success.csv",success)
    for r in paired:
        if r["left"]=="full" and r["right"]=="classifier" and r["split"]!="validation":
            print(r)
    for m in MODELS:
        print(m,[[round(np.mean([r[k] for r in success if r["split"]==sp and r["model"]==m])*100,3)
                  for k in ("rate100","rate200")] for sp in ("test","unknown")])


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--root",type=Path,default=Path("stage05"))
    parser.add_argument("--out",type=Path,default=Path("outputs/lead05"))
    args=parser.parse_args()
    compute(args.root,args.out)
