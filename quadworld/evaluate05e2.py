"""Full-resolution frozen transfer. Test outputs are separate and never used for selection."""
from pathlib import Path
from collections import defaultdict
import numpy as np
from sklearn.metrics import average_precision_score, precision_recall_curve
from .alarm05 import (A,B,C,MODELS,SEEDS,alarms,verify,digest,read_json,write_json,
                      write_csv,csv_rows,require,utc)
from .summary05 import stats
from .design05e2 import ROOT, DATA2 as M, SPLITS, ARMS, SEAL
from .score05e2 import manifest

BASE=ROOT/"baseline"
H=(.2,.5,1.)
FIELDS=["ap","precision","recall","f1","event_recall","success100","success200",
        "median_ms","fa_per_min","hits","false_alarms"]


def load_baseline():
    rows=manifest()
    quality=read_json(ROOT/"quality.json")
    for n,h in quality["files"].items():
        verify(ROOT/n,h)
    idx,scores={},{}
    weights={}
    for f in ("trees","2027","2028","2029"):
        receipt=read_json(BASE/(f+".json"))
        require(receipt["manifest"]==digest(M/"manifest.csv") and receipt["seal"]==digest(SEAL)
                and receipt["allocation"]==digest(ROOT/"allocation.json"),"score provenance")
        weights.update(receipt["weights"])
        path=BASE/(f+".npz")
        verify(path,receipt["sha256"])
        with np.load(path) as z:
            for k in ("episode","tick","label"):
                np.testing.assert_array_equal(z[k],idx.setdefault(k,z[k]))
            for k in set(z.files)-set(idx):
                scores[k]=z[k].astype(float)
    require(len(weights)==33 and set(scores)=={f"{m}_{s}" for m in MODELS for s in SEEDS},"models")
    with np.load(M/"targets.npz") as z:
        pos=np.flatnonzero(z["label_valid"].any(1))
        ep=np.searchsorted(z["episode_offsets"],pos,side="right")-1
        np.testing.assert_array_equal(ep,idx["episode"])
        np.testing.assert_array_equal(pos-z["episode_offsets"][ep],idx["tick"])
        np.testing.assert_array_equal(z["label"][pos],idx["label"])
    window={}
    for x in read_json(A/"frozen.json")["main"]:
        window[x["model"],x["seed"],x["horizon_index"]]=x["threshold"]
        require(weights[(A/x["model_file"]).as_posix()]==x["artifact_sha256"][Path(x["model_file"]).name],"tree")
    for root in (B,C):
        for x in read_json(root/"frozen.json")["models"]:
            if "thresholds" in x:
                require(weights[(root/x["weights"]).as_posix()]==x["weights_sha256"],"weights")
                for j,cut in enumerate(x["thresholds"]):
                    window[x["model"],x["seed"],j]=cut
    cut={(r["model"],r["seed"]):r["threshold"] for r in read_json(SEAL)["models"]}
    require(len(cut)==21 and len(window)==63,"thresholds")
    return rows,idx,scores,window,cut


def slices(rows):
    yield "all",np.arange(len(rows))
    for a in ARMS:
        yield a,np.array([i for i,x in enumerate(rows) if x["arm"]==a])
        if "P" in a:
            for d in ("horizontal","down"):
                yield a+"_"+d,np.array([i for i,x in enumerate(rows) if x["arm"]==a and x["direction"]==d])


def evaluate(split,rows,idx,scores,window,cut):
    out=BASE/("sealed_test" if split=="test" else split)
    out.mkdir(exist_ok=True)
    ids=np.array([i for i,r in enumerate(rows) if r["split"]==split])
    subset=[rows[i] for i in ids]
    remap=np.full(len(rows),-1)
    remap[ids]=np.arange(len(ids))
    valid=remap[idx["episode"]]>=0
    ep=remap[idx["episode"][valid]]
    tick=idx["tick"][valid]
    label=idx["label"][valid]
    loc=np.flatnonzero(label[:,2]>=0)
    e,t,y=ep[loc],tick[loc],label[loc,2]
    offsets=np.searchsorted(e,np.arange(len(ids)+1))
    require(np.all(np.diff(offsets)>0),"no eligible episode")
    metrics,detail,alerts=[],[],[]
    curves={}
    for m in MODELS:
        for seed in SEEDS:
            key=f"{m}_{seed}"
            x=scores[key][valid]
            require(np.isfinite(x).all() and x.min()>=0 and x.max()<=1,key)
            threshold=cut[m,seed]
            score=x[loc,2]
            fired=alarms(e,t,score,threshold)
            first={}
            fp=defaultdict(int)
            tag=dict(split=split,model=m,seed=seed)
            for k in fired:
                i=int(e[k])
                status="false"
                if y[k]:
                    status="repeat" if i in first else "hit"
                    first.setdefault(i,round(float(subset[i]["onset"])*1000-int(t[k])*20,4))
                else:
                    fp[i]+=1
                alerts.append(dict(**tag,id=subset[i]["id"],tick=t[k],score=score[k],threshold=threshold,status=status))
            events=[]
            for i,r in enumerate(subset):
                lo,hi=offsets[i:i+2]
                value=dict(**tag,id=r["id"],group=r["group"],arm=r["arm"],direction=r["direction"],
                     event=int(bool(r["onset"])),hit=int(i in first),lead_ms=first.get(i),
                     false_alarms=fp[i],negative_steps=int((y[lo:hi]==0).sum()),
                     threshold=threshold,peak=score[lo:hi].max())
                detail.append(value)
                events.append(value)
            for sub,ii in slices(subset):
                chosen=np.zeros(len(subset),bool)
                chosen[ii]=True
                sel=chosen[ep]
                group=[events[i] for i in ii]
                n=sum(r["event"] for r in group)
                lead=[r["lead_ms"] for r in group if r["hit"]]
                minutes=sum(r["negative_steps"] for r in group)/3000
                false=sum(r["false_alarms"] for r in group)
                event=dict(events=n,hits=len(lead),event_recall=len(lead)/n if n else None,
                    success100=sum(v>=100 for v in lead)/n if n else None,
                    success200=sum(v>=200 for v in lead)/n if n else None,
                    median_ms=np.median(lead) if lead else None,negative_minutes=minutes,
                    false_alarms=false,fa_per_min=false/minutes,alarm_threshold=threshold)
                for j,h in enumerate(H):
                    if sub!="all" and j!=2:
                        continue
                    a=sel & (label[:,j]>=0)
                    yy,xx=label[a,j],x[a,j]
                    threshold_w=window[m,seed,j]
                    pred=xx>=threshold_w
                    tp=int((pred & (yy==1)).sum())
                    pp=int(pred.sum())
                    positive=int(yy.sum())
                    if sub=="all":
                        pr,rc,th=precision_recall_curve(yy,xx)
                        curves[f"{key}_h{j}"]=np.stack([pr,rc,np.r_[th,np.nan]])
                    row=dict(**tag,subset=sub,horizon=h,tracks=len(ii),windows=len(yy),positive=positive,
                        prevalence=yy.mean(),ap=average_precision_score(yy,xx) if positive else None,
                        threshold=threshold_w,precision=tp/pp if pp else 0.,recall=tp/positive if positive else None,
                        f1=2*tp/(positive+pp) if positive else None,tp=tp,fn=positive-tp,fp=pp-tp,tn=len(yy)-positive-pp+tp)
                    if j==2:
                        require(positive==50*n,"event labels")
                        row.update(event)
                    metrics.append(row)
    write_csv(out/"metrics.csv",metrics)
    write_csv(out/"summary.csv",stats(metrics,["split","model","subset","horizon","tracks","windows","positive"],FIELDS))
    write_csv(out/"episodes.csv",detail)
    write_csv(out/"alarms.csv",alerts)
    np.savez_compressed(out/"pr.npz",**curves)
    return {f.name:digest(f) for f in out.iterdir() if f.suffix in (".csv",".npz")}


def main():
    print(utc(),"fixed threshold transfer",flush=True)
    data=load_baseline()
    files={}
    for split in SPLITS:
        files[split]=evaluate(split,*data)
        print(utc(),split,"done",flush=True)
    write_json(BASE/"results.json",dict(files=files,allocation=digest(ROOT/"allocation.json"),
        seal=digest(SEAL),plan=digest(ROOT/"增量训练方案.md"),end=utc(),thresholds_refit=False))


if __name__=="__main__":
    main()
