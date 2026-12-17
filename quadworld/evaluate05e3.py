"""Evaluate fixed predictions. Holdout entry points have no selection path."""
import argparse
from collections import defaultdict
from pathlib import Path
import numpy as np
from sklearn.metrics import precision_recall_curve
from .alarm05 import A,B,C as OLD
from .data05e3 import (C,ROOT,SEEDS,MODELS,Frames,check_pack,read_json,write_json,write_csv,
                       verify,digest,require,utc,sources)
from .alarm05e3 import select,fire,metrics
from .summary05 import stats
from .graded05e3 import graded,select_graded,replay


def validation_dir(phase):
    return ROOT/("analysis_"+phase if phase=="smoke" else "validation_"+phase)


def novel_cells():
    from .data05e3 import V2,csv_rows
    path=V2.parent/"groups.csv"
    verify(path,read_json(V2.parent/"allocation.json")["files"][path.as_posix()])
    seen=set()
    held={}
    for r in csv_rows(path):
        cell=(r["direction"],r["mu_bin"],r["duration_ticks"])
        if r["split"]=="test":
            held[r["group"]]=cell
        else:
            seen.add(cell)
    require(len(held)==50 and len(set(held.values()))==10 and seen.isdisjoint(held.values()),"novel cells")
    return {k:"lp_cell_"+"_".join(v) for k,v in held.items()}


def original(model,seed):
    alarm=next(x["threshold"] for x in read_json("stage05/frozen.json")["models"]
               if (x["model"],x["seed"])==(model,seed))
    if model=="xgb":
        sel=[r for r in read_json(A/"frozen.json")["main"] if r["model"]==model and r["seed"]==seed]
        cuts=[r["threshold"] for r in sorted(sel,key=lambda r:r["horizon_index"])]
    else:
        root=B if model=="classifier" else OLD
        cuts=next(r["thresholds"] for r in read_json(root/"frozen.json")["models"]
                  if (r["model"],r["seed"])==(model,seed))
    return cuts,alarm


def key(arm,m,s):
    return f"{arm}_{m}_{s}"


def pred(phase,arm,m,s,split="validation"):
    name=key(arm,m,s)
    if split!="validation" or arm=="T0":
        if split!="validation":
            from .freeze05e3 import check_joint
            check_joint()
        root=ROOT/("reference" if split=="validation" else "final")
        work=(root if split=="validation" else root/split)/name
        path=work/"pred.npz"
        receipt=read_json(work/"inference.json")
        from .infer05e3 import model_files
        require(receipt["weights"]==[h for _,h in model_files(m,s,arm)],"weights")
        require(receipt["key"]==name and receipt["split"]==split,"inference")
        verify(path,receipt["sha256"])
    else:
        work=ROOT/phase/name
        path=work/"validation.npz"
        receipt=read_json(work/"record.json")
        verify(path,receipt["validation"])
    with np.load(path) as z:
        scores=z["scores"].astype(float)
        states=z["states"] if "states" in z else None
    if phase=="formal" and split=="validation" and arm!="T0":
        replay=ROOT/"replay_formal"/name
        proof=read_json(replay/"inference.json")
        require(proof["weights"]==[receipt["weights"]] and proof["key"]==name and
                proof["split"]=="validation","replay")
        verify(replay/"pred.npz",proof["sha256"])
        with np.load(replay/"pred.npz") as z:
            if m=="classifier" and not np.allclose(z["scores"],scores,atol=1e-4,rtol=1e-4):
                # Only explicitly audited file pairs can use the cross-backend exception.
                # CUDA scores remain authoritative for all validation thresholds.
                from .data05e3 import csv_rows
                audit=read_json(ROOT/"precision.json")
                verify(ROOT/"precision.csv",audit["report"])
                verify(ROOT/"precision_outliers.csv",audit["detail"])
                row=next(t for t in csv_rows(ROOT/"precision.csv") if t["key"]==name)
                require(row["gpu"]==receipt["validation"] and row["cpu"]==proof["sha256"]
                        and float(row["cpu_fp64_max"])<1e-5 and float(row["abs_max"])<.001
                        and max(abs(float(row["ap_gap"+str(i)])) for i in range(3))<1e-5,
                        "unaudited replay mismatch")
            else:
                np.testing.assert_allclose(z["scores"],scores,atol=1e-4,rtol=1e-4)
            if m=="full":
                states=z["states"]
    return scores,states


def groups(d):
    rows=d.rows
    cells=novel_cells() if d.split=="test" and rows[0]["version"]=="v2" else {}
    by=defaultdict(list)
    failed=defaultdict(set)
    for r in rows:
        if r["version"]=="v2" and r["onset"]>=0:
            failed[r["group"]].add(r["arm"])
    for i,r in enumerate(rows):
        v,a,dr=r["version"],r["arm"],r["direction"]
        labels=["all",v,v+"_"+a]
        if cells and a=="LP":
            labels.append(cells[r["group"]])
        if r["impact"]>=0:
            labels.append(v+"_"+a+"_"+dr)
            if r["onset"]>=0 and r["low_start"]>=0:
                period="restored" if 0<=r["recovery"]<=r["onset"] else "low"
                labels.append(v+"_"+a+"_"+period)
                labels.append(v+"_"+a+"_"+dr+"_"+period)
        if v=="v2" and {"P","LP"}<=failed[r["group"]] and a in ("P","LP"):
            labels.extend(["common_"+a,"common_"+a+"_"+dr])
        for n in labels:
            by[n].append(i)
    return {n:np.asarray(x) for n,x in by.items()}


def feasibility(r,k):
    # The action at p is applied AFTER observing frame p. First response is p+20 ms.
    p,T=r["impact"],r["onset"]
    if p<0 or T<0:
        return {}
    earliest=p+20*k
    return dict(response_ms=T-p,observations=max(0,(T-p-1)//20),
                first_response_ms=p+20,earliest_confirm_ms=earliest,margin_ms=T-earliest,
                feasible=int(T>earliest),feasible100=int(T-earliest>=100),feasible200=int(T-earliest>=200))


def phases(r,ms,k):
    if r["impact"]<0:
        return "no_impact"
    if ms<=r["impact"]:
        return "pre"
    if ms-20*(k-1)<=r["impact"]:
        return "mixed"
    return "post"


def stream(d,scores,threshold,k,high=None):
    good=d.y[:,2]>=0
    ep,t,y,x=d.ep[good],d.tick[good]*20,d.y[good,2],scores[good,2]
    fired=fire(ep,t//20,x,threshold,k) if high is None else graded(ep,t//20,x,threshold,high)
    np.testing.assert_array_equal(fired,replay(ep,t//20,x,threshold,k,high))
    hit={}
    widths={}
    after={}
    false=np.zeros(len(d.rows),int)
    alerts=[]
    for j in fired:
        i=int(ep[j])
        r=d.rows[i]
        width=1 if high is not None and x[j]>=high else k
        if r["impact"]>=0 and t[j]>r["impact"]:
            after.setdefault(i,int(t[j])-r["impact"])
        status="false"
        if y[j]:
            status="repeat" if i in hit else "hit"
            hit.setdefault(i,int(t[j]))
            widths.setdefault(i,width)
        else:
            false[i]+=1
        alerts.append(dict(id=r["id"],alarm_ms=int(t[j]),status=status,phase=phases(r,t[j],width),
                           frames=width,score=x[j]))
    negatives=np.bincount(ep[y==0],minlength=len(d.rows))
    records=[]
    for i,r in enumerate(d.rows):
        lead=r["onset"]-hit[i] if i in hit else None
        require(lead is None or 0<lead<=1000,"alarm interval")
        records.append(dict(id=r["id"],group=r["group"],version=r["version"],condition=r["arm"],
            direction=r["direction"],impact_ms=r["impact"],onset_ms=r["onset"],event=int(r["onset"]>=0),
            period=("restored" if 0<=r["recovery"]<=r["onset"] else "low") if r["low_start"]>=0 and r["onset"]>=0 else "",
            alarm_ms=hit.get(i),hit=int(i in hit),lead_ms=lead,hit_phase=phases(r,hit[i],widths[i]) if i in hit else "",
            frames=widths.get(i),first_after_ms=after.get(i),
            hit_delay_ms=hit[i]-r["impact"] if i in hit and hit[i]>r["impact"]>=0 else None,
            success100=int(lead is not None and lead>=100),success200=int(lead is not None and lead>=200),
            false_alarms=int(false[i]),negative_steps=int(negatives[i]),**feasibility(r,widths.get(i,1 if high is not None else k))))
    return records,alerts


def event_stats(part):
    total=lambda name:sum(r[name] for r in part)
    events=total("event")
    leads=[r["lead_ms"] for r in part if r["hit"]]
    post=[r["hit_delay_ms"] for r in part if r["hit_phase"]=="post"]
    raw=[r["first_after_ms"] for r in part if r["first_after_ms"] is not None]
    minutes=total("negative_steps")/3000
    return dict(events=events,hits=len(leads),event_recall=len(leads)/events if events else None,
        success100=total("success100")/events if events else None,
        success200=total("success200")/events if events else None,
        negative_minutes=minutes,false_alarms=total("false_alarms"),
        fa_per_min=total("false_alarms")/minutes if minutes else None,
        median_ms=np.median(leads) if leads else None,
        post_delay_ms=np.median(post) if post else None,post_n=len(post),
        first_after_ms=np.median(raw) if raw else None,after_n=len(raw),
        single_hits=sum(r["frames"]==1 for r in part),
        **{n+"_hits":sum(r["hit_phase"]==n for r in part) for n in ("pre","mixed","post","no_impact")})


def timing(d):
    rows=[]
    for r in d.rows:
        for k in (1,2,3):
            info=feasibility(r,k)
            if info:
                rows.append(dict(id=r["id"],group=r["group"],version=r["version"],condition=r["arm"],
                    direction=r["direction"],k=k,impact_ms=r["impact"],onset_ms=r["onset"],**info))
    return rows


def state_errors(d,prediction,tag,by,output):
    for name,indices in by.items():
        pop=np.isin(d.ep,indices)
        for h in range(3):
            use=d.valid[:,h]&pop
            if not use.any():
                continue
            truth=d.raw[d.future[use,h],:30]
            values=d.raw[d.ends[use],:30] if prediction is None else prediction[use,h]
            err=values.astype(float)-truth
            for field,a,b,unit in (("gravity",0,3,"1"),("angular_velocity",3,6,"rad/s"),
                                   ("joint_position",6,18,"rad"),("joint_velocity",18,30,"rad/s")):
                v=err[:,a:b]
                output.append(dict(**tag,subset=name,horizon=C["horizons"][h],field=field,unit=unit,
                    n=len(v),coverage=len(v)/int(pop.sum()),mae=np.abs(v).mean(),rmse=np.sqrt((v*v).mean())))


def risk_timing(d,x,tag,output):
    p=np.array([r["impact"] for r in d.rows])[d.ep]
    rel=d.tick*20-p
    near=(p>=0)&(d.y[:,2]>=0)
    for name,ids in groups(d).items():
        if name in ("all","v1","v2") or not any(d.rows[i]["impact"]>=0 for i in ids):
            continue
        pop=np.isin(d.ep,ids)&near
        for phase,keep in (("pre",rel<=0),("post",rel>0),("last200",(rel>-200)&(rel<=0)),
                           ("first100",(rel>0)&(rel<=100))):
            for val in (0,1):
                sel=pop&keep&(d.y[:,2]==val)
                values=x[sel,2]
                if len(values):
                    output.append(dict(**tag,subset=name,phase=phase,label=val,n=len(values),
                        tracks=len(np.unique(d.ep[sel])),mean=values.mean(),median=np.median(values),
                        p10=np.quantile(values,.1),p90=np.quantile(values,.9)))


def evaluate_one(d,folder,tag,x,states,cal,by,out):
    require(x.shape==d.y.shape and np.isfinite(x).all(),"predictions")
    if states is not None:
        state_errors(d,states,tag,by,out["states"])
    risk_timing(d,x,tag,out["risk_timing"])
    curves={}
    for name,ii in by.items():
        chosen=np.isin(d.ep,ii)
        for j,h in enumerate(C["horizons"]):
            valid=chosen&(d.y[:,j]>=0)
            y,v=d.y[valid,j],x[valid,j]
            cut=cal["class_thresholds"][j]
            row=dict(**tag,subset=name,horizon=h,threshold=cut,**metrics(y,v,cut))
            out["classification"].append(row)
            if name in ("all","v1","v2","v2_LP") and y.sum():
                p,r,t=precision_recall_curve(y,v)
                curves[f"{name}_h{j}"]=np.stack([p,r,np.r_[t,np.nan]])
    np.savez_compressed(folder/(key(**tag)+"_pr.npz"),**curves)
    for policy in cal["alarm"]+([cal["graded"]] if "graded" in cal else [])+[dict(k=3,threshold=cal["legacy"])]:
        k=policy["k"]
        rule=f"k{k}" if "events" in policy else "V1_k3"
        if "high" in policy:
            rule="graded"
        fields=dict(**tag,rule=rule,threshold=policy["threshold"],high=policy.get("high"))
        records,alerts=stream(d,x,policy["threshold"],k,policy.get("high"))
        out["episodes"].extend(dict(**fields,**r) for r in records)
        out["alerts"].extend(dict(**fields,**r) for r in alerts)
        for name,ii in by.items():
            part=[records[i] for i in ii]
            summary=event_stats(part)
            if name=="all" and d.split=="validation" and rule!="V1_k3":
                require(summary["fa_per_min"]<=.5 and summary["hits"]==policy["hits"],"budget")
            out["warning"].append(dict(**fields,subset=name,**summary))


def run(phase,split="validation"):
    check_pack()
    held=split!="validation"
    if held:
        from .freeze05e3 import check_joint
        check_joint()
    d=Frames("A",split,phase=="smoke")
    by=groups(d)
    folder=validation_dir(phase) if not held else ROOT/("results_"+split)
    folder.mkdir(exist_ok=True)
    out=defaultdict(list)
    thresholds={}
    names=("xgb",) if phase=="trees" else MODELS if phase in ("reference","joint") else MODELS[1:]
    arms=("T0",) if phase=="reference" else ("T0","A","B") if held else ("A","B")
    state_errors(d,None,dict(arm="hold",m="hold",s=0),by,out["states"])
    write_csv(folder/"feasibility.csv",timing(d))
    for m in names:
        for arm in arms:
            for s in (SEEDS[:1] if phase=="smoke" else SEEDS):
                tag=dict(arm=arm,m=m,s=s)
                name=key(**tag)
                x,states=pred(phase,arm,m,s,split)
                if held:
                    cal=read_json(ROOT/"joint.json")["calibration"][name]
                else:
                    old,legacy=original(m,s)
                    cal=dict(**select(d,x),legacy=legacy)
                    if phase!="smoke":
                        cal["graded"]=select_graded(d,x)
                    if arm=="T0":
                        cal["class_thresholds"]=old
                    else:
                        r=read_json(ROOT/phase/name/"record.json")
                        np.testing.assert_allclose(cal["class_thresholds"],r["class_thresholds"],rtol=0,atol=1e-7)
                        if "alarm" in r:
                            require(r["alarm"]==cal["alarm"],"pilot threshold agreement")
                    thresholds[name]=cal
                evaluate_one(d,folder,tag,x,states,cal,by,out)
                print(utc(),split,name,flush=True)
    if not held:
        write_json(folder/"calibration.json",thresholds)
    out["warning_summary"]=stats(out["warning"],["arm","m","rule","subset","events"],
                      ["event_recall","success100","success200","median_ms","fa_per_min","hits",
                       "post_delay_ms","post_n","first_after_ms","after_n","single_hits"])
    out["class_summary"]=stats(out["classification"],["arm","m","subset","horizon","n","positives"],
                       ["ap","precision","recall","f1"])
    out["state_summary"]=stats(out["states"],["arm","m","subset","horizon","field","unit","n"],["mae","rmse"])
    paired(out)
    for n,table in out.items():
        write_csv(folder/(n+".csv"),table)
    write_json(folder/"verified.json",dict(split=split,phase=phase,utc=utc(),records=len(out["episodes"]),
        hashes={f.name:digest(f) for f in folder.iterdir() if f.is_file() and f.name!="verified.json"}))


def paired(out):
    for source,fields,dims in [
        ("warning",["event_recall","success100","success200","fa_per_min","median_ms","post_delay_ms"],["rule","subset"]),
        ("classification",["ap","precision","recall","f1"],["horizon","subset"]),
        ("states",["mae","rmse"],["horizon","subset","field"])]:
        a={}
        for r in out[source]:
            keys={k:r[k] for k in ["m","s"]+dims}
            idx=tuple(keys.values())
            if r["arm"]=="A":
                a[idx]=r
            if r["arm"]=="B":
                for k in fields:
                    x,y=a[idx][k],r[k]
                    if x is not None and y is not None:
                        out["paired"].append(dict(**keys,metric=k,A=x,B=y,delta=y-x))
    hits={}
    for r in out["episodes"]:
        if not r["hit"]:
            continue
        idx=(r["m"],r["s"],r["id"],r["rule"])
        if r["arm"]=="A":
            hits[idx]=r["lead_ms"]
        if r["arm"]=="B" and idx in hits:
            out["common_leads"].append(dict(m=r["m"],s=r["s"],rule=r["rule"],id=r["id"],version=r["version"],
                direction=r["direction"],condition=r["condition"],group=r["group"],
                A=hits[idx],B=r["lead_ms"],delta=r["lead_ms"]-hits[idx]))


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("phase",choices=["smoke","trees","reference","formal","joint"])
    a=p.parse_args()
    sources()
    if a.phase=="joint":
        for split in ("test","unknown","v2test"):
            run(a.phase,split)
    else:
        run(a.phase)
