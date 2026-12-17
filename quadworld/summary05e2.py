"""Coverage tables and workload projections. No fitting or checkpoint selection."""
import numpy as np
from pathlib import Path
from collections import Counter
from .alarm05 import (read_json, write_csv, write_json, csv_rows, require, verify, utc, DATA)
from .summary05 import grouped
from .design05e2 import ROOT, DATA2, ARMS, SPLITS, allocation


def total(rows,k):
    return sum(int(r[k]) for r in rows)


def main():
    plan,_=allocation()
    for f,h in read_json(ROOT/"quality.json")["files"].items():
        verify(ROOT/f,h)
    raw=csv_rows(DATA2/"manifest.csv")
    motion=csv_rows(ROOT/"motion.csv")
    counts=csv_rows(ROOT/"window_counts.csv")
    paths=list((DATA2/"trajectories").glob("*.npz"))
    print(utc(),len(paths),"raw",sum(f.stat().st_size for f in paths))
    coverage=[]
    for keys in (["mode","step"],["mode","step","split"],["mode","step","split","arm"]):
        for tag,items in grouped(counts,keys):
            v={k:total(items,k) for k in ["anchors","positive","negative","invalid","state","positive1","state_positive1"]}
            require(v["positive"]+v["negative"]+v["invalid"]==v["anchors"],"counts")
            coverage.append(dict({"split":"all","arm":"all",**tag},**v,
                class_valid=v["positive"]+v["negative"],state_rate=v["state"]/v["anchors"],
                state_positive_rate=v["state_positive1"]/v["positive1"] if v["positive1"] else None))
    write_csv(ROOT/"coverage.csv",coverage)
    result=[]
    for keys in (["split"],["arm"],["split","arm"],["direction","arm"],["direction","band","arm"],
                 ["direction","mu_bin","arm"],["direction","duration_ms","arm"],["direction","phase","arm"]):
        for tag,items in grouped(motion,keys):
            n=total(items,"event")
            delay=[float(x["delay_ms"]) for x in items if x["delay_ms"]]
            result.append(dict(by="+".join(keys),**tag,tracks=len(items),events=n,rate=n/len(items),
                delay_ms=np.median(delay) if n else None,**{f:np.median([float(r[f]) for r in items])
                for f in ["pre_height_m","pre_omega","post40_height_m","speed_mps","max_tilt_deg"]}))
    write_csv(ROOT/"outcomes.csv",result)
    events={(r["source_group"],r["arm"]):int(r["event"]) for r in motion}
    pairs=[]
    for d in ["all","down","horizontal"]:
        rows=[x for x in plan if d in ("all",x["direction"])]
        c=Counter((events[x["group"],"P"],events[x["group"],"LP"]) for x in rows)
        pairs.append(dict(direction=d,groups=len(rows),both=c[1,1],P_only=c[1,0],LP_only=c[0,1],neither=c[0,0]))
    write_csv(ROOT/"pairs.csv",pairs)
    cells=[]
    for d in SPEC_DIRECTIONS:
        for j in range(5):
            for dur in sorted({x["duration_ticks"] for x in plan if x["direction"]==d}):
                members=Counter(x["split"] for x in plan if x["direction"]==d and x["mu_bin"]==j and x["duration_ticks"]==dur)
                cells.append(dict(direction=d,mu_bin=j,duration_ms=20*dur,**{k:members[k] for k in SPLITS}))
    write_csv(ROOT/"cells.csv",cells)
    quality=csv_rows(ROOT/"checks_by_track.csv")
    summary=dict(tracks=len(paths),raw_bytes=sum(f.stat().st_size for f in paths),events=sum(bool(x["onset"]) for x in raw),
        causes=dict(Counter(x["cause"] for x in raw if x["cause"])),controls=total(raw,"controls"),
        events_in_groups=sum(x["both"]+x["P_only"]+x["LP_only"] for x in pairs[:1]),
        min_mu=min(float(r["contact_mu"]) for r in raw if "L" in r["arm"]),
        max_mu=max(float(r["contact_mu"]) for r in raw if "L" in r["arm"]),
        **{k:total(quality,k) for k in ("off_grid","short_history","after_onset","censored","anchors")})
    write_json(ROOT/"summary.json",summary)
    weights=read_json("stage03b/formal/class_weights.json")["counts"]
    weights_out=[]
    for j,step in enumerate((10,25,50)):
        row=next(x for x in coverage if x["split"]=="train" and x["arm"]=="all" and x["mode"]=="protocol"
                 and int(x["step"])==step)
        for arm in ("A","B"):
            neg,pos=weights[j]
            if arm=="B":
                neg+=row["negative"]
                pos+=row["positive"]
            weights_out.append(dict(arm=arm,step=step,negative=neg,positive=pos,w0=(neg+pos)/(2*neg),w1=(neg+pos)/(2*pos)))
    write_csv(ROOT/"proposed_weights.csv",weights_out)
    old_valid=next(x for x in read_json(DATA/"split_checks.json")["split_checks"] if x["split"]=="validation")["usable_anchors"]
    n0=sum(weights[0])
    new_train=sum(int(r["sampled"]) for r in quality if r["split"]=="train")
    new_valid=sum(int(r["anchors"]) for r in quality if r["split"]=="validation")
    budget=[]
    for model,source,memory in [("classifier","stage03b/formal/epochs.csv","cuda_peak_reserved_bytes"),
                                ("full","stage04c/review/resources.csv","peak_reserved"),
                                ("xgb","stage03a/validation_metrics.csv","peak_rss_bytes")]:
        table=[r for r in csv_rows(Path(source)) if r["model"]==model]
        require(len(table)=={"classifier":60,"full":3,"xgb":9}[model],"cost basis")
        for arm in ("A","B"):
            nt=n0+(new_train if arm=="B" else 0)
            nv=old_valid+new_valid
            base_train=sum(float(r.get("train_s",r.get("fit_wall_s"))) for r in table)
            base_val=sum(float(r.get("validation_s",0)) for r in table)
            fit=base_train*nt/n0
            val=base_val*nv/old_valid
            budget.append(dict(arm=arm,model=model,train_anchors=nt,validation_anchors=nv,
                v1_train_s=base_train,v1_validation_s=base_val,estimated_train_s=fit,estimated_validation_s=val if base_val else None,
                total_s=fit+val,prior_peak_bytes=max(int(r[memory]) for r in table),memory_kind=memory,source=source))
    write_csv(ROOT/"budget.csv",budget)
    print(utc(),summary)


SPEC_DIRECTIONS=("down","horizontal")
if __name__=="__main__":
    main()
