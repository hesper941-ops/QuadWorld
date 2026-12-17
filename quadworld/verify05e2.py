"""Offline replay of every alarm and tied-score AP from the sealed risk arrays."""
from collections import Counter, defaultdict
from pathlib import Path
import numpy as np
from .alarm05 import MODELS,SEEDS,verify,require,utc,read_json,write_json,write_csv,csv_rows,digest
from .evaluate05e2 import BASE,load_baseline
from .design05e2 import ROOT,SPLITS,SEAL


def ap(y,x):
    if not y.sum():
        return None
    # For tied scores use precision at the end of the whole equal-score block.
    order=np.argsort(-x,kind="stable")
    k=np.r_[np.flatnonzero(np.diff(x[order])),len(y)-1]
    tp=np.cumsum(y[order])[k]
    return float(np.dot(np.diff(np.r_[0,tp]),tp/(1+k))/tp[-1])


def same(value,ref):
    if ref is None:
        require(value=="","undefined")
    else:
        require(value!="" and abs(float(value)-ref)<1e-10,"metric mismatch")


def main():
    print(utc(),"start",flush=True)
    data=read_json(BASE/"results.json")
    verify(SEAL,data["seal"])
    verify(ROOT/"增量训练方案.md",data["plan"])
    rows,idx,z,thresholds,cuts=load_baseline()
    by_id={r["id"]:i for i,r in enumerate(rows)}
    onset=np.array([round(float(r["onset"])*1000) if r["onset"] else 0 for r in rows])
    times=[]
    for i,r in enumerate(rows):
        if onset[i]:
            low_end=(int(r["low_tick"])+120)*20
            times.append(dict(id=r["id"],group=r["group"],arm=r["arm"],split=r["split"],direction=r["direction"],
                from_impact_ms=onset[i]-int(r["push_tick"])*20,
                from_low_end_ms=onset[i]-low_end if r["arm"]=="LP" else None,
                phase=("after_low" if onset[i]>=low_end else "during_low") if r["arm"]=="LP" else "regular"))
    write_csv(ROOT/"event_timing.csv",times)
    keys=[(m,s) for m in MODELS for s in SEEDS]
    predictions=np.stack([z[f"{m}_{s}"][:,2] for m,s in keys],axis=1)
    cuts_array=np.array([cuts[k] for k in keys])
    observed=defaultdict(list)
    tables={}
    count=0
    for split in SPLITS:
        path=BASE/("sealed_test" if split=="test" else split)
        for n,h in data["files"][split].items():
            verify(path/n,h)
        for r in csv_rows(path/"alarms.csv"):
            observed[by_id[r["id"]],r["model"],int(r["seed"])].append((int(r["tick"]),r["status"]))
        for r in csv_rows(path/"episodes.csv"):
            key=(by_id[r["id"]],r["model"],int(r["seed"]))
            require(key not in tables and rows[key[0]]["split"]==split,"duplicate entry")
            tables[key]=r
        for r in csv_rows(path/"metrics.csv"):
            arm,*suffix=r["subset"].split("_")
            take=np.array([x["split"]==split and (arm=="all" or x["arm"]==arm)
                       and (not suffix or x["direction"]==suffix[0]) for x in rows])
            m,s=r["model"],int(r["seed"])
            j=[.2,.5,1.].index(float(r["horizon"]))
            valid=take[idx["episode"]] & (idx["label"][:,j]>=0)
            x=z[f"{m}_{s}"][valid,j]
            y=idx["label"][valid,j]
            same(r["ap"],ap(y,x))
            high=x>=thresholds[m,s,j]
            cm=np.bincount(y*2+high.astype(int),minlength=4)
            require(list(cm)==[int(r[k]) for k in ("tn","fp","fn","tp")],"confusion matrix")
            if j==2:
                detail=[tables[i,m,s] for i in np.flatnonzero(take)]
                events=int((onset[take]>0).sum())
                lead=[float(x["lead_ms"]) for x in detail if x["lead_ms"]]
                false=sum(int(x["false_alarms"]) for x in detail)
                same(r["fa_per_min"],false*3000/(y==0).sum())
                for field,min_ms in (("event_recall",0),("success100",100),("success200",200)):
                    same(r[field],sum(v>=min_ms for v in lead)/events if events else None)
                same(r["median_ms"],np.median(lead) if lead else None)
            count+=1
    require(len(tables)==21000 and count==693,"metric scale")
    offsets=np.searchsorted(idx["episode"],np.arange(len(rows)+1))
    error=0.
    for i,r in enumerate(rows):
        sel=np.arange(offsets[i],offsets[i+1])
        limits=[(i-i%4,int(r["low_tick"]))] if i%4 else []
        if i%4>=2:
            limits.append((i-2,int(r["push_tick"])))
        for ref,limit in limits:
            k=sel[idx["tick"][sel]<=limit]
            p=offsets[ref]+np.arange(len(k))
            np.testing.assert_array_equal(idx["tick"][p],idx["tick"][k])
            error=max(error,max(float(np.abs(v[p]-v[k]).max()) for v in z.values()))
        valid=sel[idx["label"][sel,2]>=0]
        ticks=idx["tick"][valid]
        require(np.all(np.diff(ticks)==1),"non-contiguous")
        high=predictions[valid]>=cuts_array
        for j,(m,s) in enumerate(keys):
            starts=np.flatnonzero(np.diff(np.r_[False,high[:,j]].astype(int))==1)
            output=[]
            lead=None
            for a in starts:
                if a+2>=len(ticks) or not high[a:a+3,j].all():
                    continue
                tick=int(ticks[a+2])
                delta=int(onset[i])-20*tick
                status="false"
                if 0<delta<=1000:
                    status="hit" if lead is None else "repeat"
                    if lead is None:
                        lead=delta
                output.append((tick,status))
            require(output==observed[i,m,s],"alarm")
            row=tables[i,m,s]
            same(row["lead_ms"],lead)
            same(row["hit"],int(lead is not None))
            same(row["false_alarms"],sum(v=="false" for _,v in output))
    require(error<1e-4,"pre-intervention mismatch")
    receipt=dict(passed=True,utc=utc(),model_tracks=len(tables),metrics=count,pre_score_max=error,
        results_sha256=digest(BASE/"results.json"),quality_sha256=digest(ROOT/"quality.json"))
    write_json(ROOT/"verification.json",receipt)
    print(receipt)


if __name__=="__main__":
    main()
