"""Read frozen scores, replay alarms, and annotate after inference."""
from collections import defaultdict
from pathlib import Path
import json

import numpy as np
from sklearn.metrics import average_precision_score

from .alarm05 import (A,B,C,H,OUT,DATA,MODELS,SEEDS,SPEC,SEAL,proof,index,metadata,
                      scores,alarms,utc,verify,require,read_json,write_json,write_csv,digest,csv_rows)


def describe(rows):
    raw=[json.loads(l) for l in (DATA/"run.jsonl").read_text(encoding="utf8").splitlines()]
    result=[]
    for i,(r,s) in enumerate(zip(raw,rows,strict=True)):
        require(r["trajectory_id"]==s["trajectory_id"] and r["sha256"]==s["sha256"],"metadata")
        fx=r["effects"]
        first=min((a["start_s"] for a in fx),default=None)
        force=next((a for a in fx if a["kind"]=="push"),None)
        direction="none"
        if force:
            z=force["force_world_n"][2]
            direction="down" if z<0 else "horizontal" if z==0 else "up"
        start=force["start_s"] if force else None
        origin=start if force else first
        onset=r["event_onset_s"]
        dt=None if onset is None or origin is None else round(onset-origin,8)
        band="none" if dt is None else ["<100","100-250","250-500","500-1000",">=1000"][
            np.searchsorted(SPEC["evolution_bins_s"],dt,side="right")]
        result.append(dict(episode=i,id=r['trajectory_id'],condition=r["kind"],outcome=r['outcome'],
                           first_s=first,push_s=start,direction=direction,onset_s=onset,cause=r['event_cause'],
                           from_first_s=round(onset-first,8) if onset is not None and first is not None else None,
                           evolution_s=dt,band_ms=band))
    return result


def measures(y,s,cut):
    positive=int(y.sum())
    n=len(y)
    flags=s>=cut
    tp=int(y[flags].sum())
    fp=int(flags.sum())-tp
    return dict(n=n,positives=positive,prevalence=positive/n if n else None,
                ap=average_precision_score(y,s) if 0<positive<n else None,
                precision=tp/(tp+fp) if tp+fp else None,recall=tp/positive if positive else None,
                f1=2*tp/(positive+tp+fp) if positive else None,tn=n-positive-fp,fp=fp,fn=positive-tp,tp=tp,
                predicted_positives=tp+fp)


def references(split):
    refs={}
    check=read_json(A/"delivery_checks.json")
    verify(A/"metrics_by_seed.csv",check["result_sha256"]["metrics_by_seed.csv"])
    for f in [A/"metrics_by_seed.csv",B/split/"classification_by_seed.csv",C/split/"classification_by_seed.csv"]:
        for r in csv_rows(f):
            if r["split"]==split:
                refs[r["model"],int(r["seed"]),float(r["horizon_s"])]=r
    require(len(refs)==63,"reference")
    return refs


def phases(meta,e,t):
    clock=t/50
    for name in ("first_s","push_s"):
        start=np.array([r[name] for r in meta],float)[e]
        known=np.isfinite(start)
        yield np.where(~known,"none",np.where(clock<start-1e-9,"before","on_after"))


def groups(meta,e,t):
    def prop(key):
        return np.asarray([m[key] for m in meta])[e]
    condition=prop("condition")
    force=prop("direction")
    phase,push=phases(meta,e,t)
    yield "all","all",np.ones(len(e),bool)
    for kind in np.unique(condition):
        a=condition==kind
        yield "condition",kind,a
        if kind!="normal":
            for v in ("before","on_after"):
                yield "condition_phase",kind+"/"+v,a&(phase==v)
    for v in ("before","on_after"):
        yield "first_phase",v,phase==v
    for d in np.unique(force):
        if d!="none":
            yield "direction",d,force==d
            for v in ("before","on_after"):
                yield "direction_phase",d+"/"+v,(force==d)&(push==v)


def replay(meta,e,t,y,x,z,cut,a,sets,records):
    phase,push=phases(meta,e,t)
    first={}
    for k in a:
        i=int(e[k])
        r=meta[i]
        good=y[k]==1
        status="false"
        lead=None
        if good:
            lead=round(r["onset_s"]-t[k]/50,8)
            require(0<lead<=1,"warning window")
            status="repeat" if i in first else "hit"
            first.setdefault(i,k)
        records['alarms'].append(dict(**z,**r,tick=t[k],alarm_s=t[k]/50,score=x[k],threshold=cut,
                                       status=status,lead_s=lead,first_phase=phase[k],push_phase=push[k]))
    selected=np.unique(e[y==1])
    for i in selected:
        k=first.get(i)
        records["events"].append(dict(**z,**meta[i],hit=int(k is not None),
            first_alarm_s=t[k]/50 if k is not None else None,
            lead_s=round(meta[i]["onset_s"]-t[k]/50,8) if k is not None else None))
    for group,name,mask in sets:
        neg=int(np.sum(mask&(y==0)))
        alarms_in=a[mask[a]]
        fp=int((y[alarms_in]==0).sum())
        v=dict(**z,group=group,name=name,threshold=cut,negative_minutes=neg/3000,
               false_alarms=fp,fa_per_min=fp*3000/neg if neg else None,alarms=len(alarms_in),
               positive_alarms=int((y[alarms_in]==1).sum()))
        if "phase" not in group:
            ids=np.unique(e[mask&(y==1)])
            leads=[meta[i]["onset_s"]-t[first[i]]/50 for i in ids if i in first]
            v.update(events=len(ids),hits=len(leads),event_recall=len(leads)/len(ids) if len(ids) else None,
                     median_lead_s=np.median(leads) if leads else None)
        records["alarm_groups"].append(v)
        if group=="all":
            records["warning"].append(v)
            print(z,len(leads),len(ids),v["median_lead_s"],fp,flush=True)


def main():
    require(not (OUT/"evaluated.json").exists(),"Evaluation already completed")
    frozen=read_json(SEAL)
    require(frozen["hashes"]==proof() and frozen["spec"]==SPEC,"Invalid seal")
    verify(OUT/"thresholds.csv",frozen["table_sha256"])
    chosen={(r["model"],r["seed"]):r for r in frozen["models"]}
    start=utc()
    require(frozen["created_utc"]<start,"time")
    print(start,"seal",digest(SEAL),flush=True)
    rows=metadata()
    meta=describe(rows)
    records=defaultdict(list)
    for split in ("validation","test","unknown"):
        print(utc(),"reading",split,flush=True)
        ep,tick,Y,onset=index(split,rows)
        ref=references(split)
        k=Y[:,2]>=0
        e,t,y=ep[k],tick[k],Y[k,2]
        masks=list(groups(meta,ep,tick))
        sets=[(g,n,a[k]) for g,n,a in masks]
        pack=dict(episode_index=ep,control_frame=tick,labels=Y)
        for m,seed,R,thresholds in scores(split,Y):
            require(R.shape==Y.shape and np.isfinite(R[Y>=0]).all() and
                    np.all((R[Y>=0]>=0)&(R[Y>=0]<=1)),"scores")
            z=dict(split=split,model=m,seed=seed)
            key=m+"_"+str(seed)
            pack[key]=np.where(Y>=0,R,np.nan)
            sel=chosen[m,seed]
            cut=sel["threshold"]
            x=R[k,2]
            a=alarms(e,t,x,cut)
            pack["alarm_"+key]=np.flatnonzero(k)[a]
            replay(meta,e,t,y,x,z,cut,a,sets,records)
            if split=="validation":
                last=records['warning'][-1]
                require(last["hits"]==sel["hits"] and last["false_alarms"]==sel["false_alarms"] and
                        last["fa_per_min"]<=.5,"selection mismatch")
            for j,h in enumerate(H):
                for group,name,mask in masks:
                    valid=mask&(Y[:,j]>=0)
                    l,s=Y[valid,j],R[valid,j]
                    tag=dict(**z,horizon_s=h,group=group,name=name,threshold=thresholds[j])
                    stat=measures(l,s,thresholds[j])
                    records["slices"].append(dict(**tag,**stat))
                    if group=="all":
                        expected=ref[m,seed,h]
                        for field in ["threshold","ap","precision","recall","f1","tp","fp","tn","fn","n","positives"]:
                            actual=thresholds[j] if field=="threshold" else stat[field]
                            if actual is None:
                                require(expected[field]=="",field)
                            else:
                                np.testing.assert_allclose(actual,float(expected[field]),atol=1e-10,rtol=0)
                        records["classification"].append(dict(**tag,**stat))
                    for label in (0,1):
                        data=s[l==label]
                        if not len(data):
                            continue
                        quant=np.quantile(data,[.05,.25,.5,.75,.95,.99])
                        records["risk"].append(dict(**tag,label=label,n=len(data),mean=data.mean(),
                            **dict(zip(["p05","p25","p50","p75","p95","p99"],quant)),
                            classified=int((data>=thresholds[j]).sum()),
                            above_alarm=int((data>=cut).sum()) if j==2 and cut is not None else None))
        np.savez_compressed(OUT/f"{split}_windows.npz",**pack)
    require(len(records["classification"])==189 and len(records["events"])==696*21,"incomplete")
    for name,data in records.items():
        write_csv(OUT/(name+".csv"),data)
    write_json(OUT/"evaluated.json",dict(start_utc=start,end_utc=utc(),freeze=digest(SEAL),
        rows={k:len(v) for k,v in records.items()},
        sha256={f.name:digest(f) for f in [*(OUT/(n+".csv") for n in records),*OUT.glob("*_windows.npz")]}))


if __name__=="__main__":
    main()
