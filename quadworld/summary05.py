"""Paired differences and descriptive tables for all three seeds."""
from collections import defaultdict
from itertools import combinations
from pathlib import Path
import numpy as np

from .alarm05 import (B,C,OUT,DATA,SEEDS,SEAL,MODELS,require,read_json,write_json,
                      write_csv,digest,verify,csv_rows,utc)


def grouped(rows,keys):
    groups=defaultdict(list)
    for r in rows:
        groups[tuple(r[k] for k in keys)].append(r)
    for ids,group in groups.items():
        yield dict(zip(keys,ids)),group


def stats(rows,keys,fields):
    summary=[]
    for tag,group in grouped(rows,keys):
        result=dict(**tag,runs=len(group))
        for k in fields:
            a=[float(r[k]) for r in group if r.get(k) not in (None,"")]
            result[k+"_n"]=len(a)
            result[k+"_mean"]=np.mean(a) if a else None
            result[k+"_sd"]=np.std(a,ddof=1) if len(a)>1 else None
        summary.append(result)
    return summary


def export(name,rows,keys,fields,order=None):
    write_csv(OUT/(name+"_summary.csv"),stats(rows,keys+["model"],fields))
    if order is None:
        return
    pairs=[]
    for tag,group in grouped(rows,keys):
        matches={(r["model"],str(r["seed"])):r for r in group}
        for a,b in combinations(order,2):
            for seed in SEEDS:
                left=matches[a,str(seed)]
                right=matches[b,str(seed) if b!="hold" else ""]
                if "windows" in left:
                    require(left["windows"]==right["windows"],"state support")
                p=dict(**tag,left=a,right=b,seed=seed)
                for k in fields:
                    p[k]=None if left[k] in ("",None) or right[k] in ("",None) else float(left[k])-float(right[k])
                pairs.append(p)
    write_csv(OUT/(name+"_paired.csv"),pairs)
    write_csv(OUT/(name+"_paired_summary.csv"),stats(pairs,keys+["left","right"],fields))


def state_table():
    values=[]
    for split in ("validation","test","unknown"):
        for root in (B,C):
            f=root/split/"state_by_seed.csv"
            hashes=read_json(root/"frozen.json")["validation_sha256"] if split=="validation" else read_json(
                root/"evaluation_complete.json")["results"][split]
            verify(f,hashes[f.name])
            for r in csv_rows(f):
                if r["model"]=="hold" and root==C:
                    a=next(x for x in values if all(x[k]==r[k] for k in ("split","model","horizon_s","group")))
                    require(a==r,"inconsistent hold")
                else:
                    values.append(r)
    require(len(values)==576,"state table")
    write_csv(OUT/"states.csv",values)
    export("states",values,["split","horizon_s","group","unit","windows","coverage"],["mae","rmse"],
           ["full","history_only","no_future_loss","auxiliary","forecast","hold"])


def timing():
    times=[]
    raw=[]
    for task in ("trees","sequence"):
        payload=read_json(OUT/("cpu_"+task+".json"))
        require(payload['freeze']==digest(SEAL),"bench seal")
        if task=="trees":
            ids=payload["validation_rows"]
        else:
            require(ids==payload["validation_rows"],"benchmark IDs")
        for r in payload["records"]:
            samples=r.pop("ms")
            require(len(samples)==300 and min(samples)>0,"timings")
            times.append(r)
            raw.extend(dict(model=r["model"],task=r["task"],ms=t) for t in samples)
    require(len(times)==31,"models timed")
    summary=[]
    for tag,group in grouped(raw,["model","task"]):
        x=[r["ms"] for r in group]
        summary.append(dict(**tag,n=len(x),median_ms=np.median(x),p95_ms=np.percentile(x,95)))
    write_csv(OUT/"timing.csv",times)
    write_csv(OUT/"timing_pooled.csv",summary)


def main():
    result=read_json(OUT/"evaluated.json")
    verify(SEAL,result["freeze"])
    for n,h in result["sha256"].items():
        verify(OUT/n,h)
    order=["full","history_only","no_future_loss","auxiliary","classifier","xgb","rf"]
    cls=["ap","precision","recall","f1","predicted_positives"]
    export("classification",csv_rows(OUT/"classification.csv"),["split","horizon_s"],cls,order)
    export("warning",csv_rows(OUT/"warning.csv"),["split"],
           ["hits","event_recall","median_lead_s","false_alarms","fa_per_min"],order)
    export("slices",csv_rows(OUT/"slices.csv"),["split","horizon_s","group","name","n","positives"],cls)
    export("alarm_groups",csv_rows(OUT/"alarm_groups.csv"),["split","group","name","events","negative_minutes"],
           ["hits","event_recall","median_lead_s","false_alarms","fa_per_min","positive_alarms"])
    export("risk",csv_rows(OUT/"risk.csv"),["split","horizon_s","group","name","label","n"],
           ["p05","p50","p95","p99","mean","classified","above_alarm"])
    events=csv_rows(OUT/"events.csv")
    table=[]
    for kind in ("band_ms","direction","condition","cause"):
        for tag,g in grouped(events,["split","model","seed",kind]):
            delays=[float(r["evolution_s"]) for r in g if r["evolution_s"]]
            leads=[float(r["lead_s"]) for r in g if r["lead_s"]]
            hits=len(leads)
            name=tag.pop(kind)
            table.append(dict(**tag,group=kind,name=name,n=len(g),hits=hits,event_recall=hits/len(g),
                              delay_s=np.median(delays) if delays else None,median_lead_s=np.median(leads) if hits else None))
    write_csv(OUT/"evolution.csv",table)
    export("evolution",table,["split","group","name","n"],["delay_s","hits","event_recall","median_lead_s"])
    state_table()
    timing()
    print(utc(),result['rows'],"all tables and timings checked")
    for r in csv_rows(OUT/"warning_summary.csv"):
        if r["split"]!="validation":
            print(r["split"],r["model"],*[r[k+"_mean"] for k in ("hits","event_recall","median_lead_s","fa_per_min")])


if __name__=="__main__":
    main()
