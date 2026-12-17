"""Fixed-policy metrics, paired inference and stratified group uncertainty."""
from collections import defaultdict
from pathlib import Path
from time import perf_counter
import argparse
import numpy as np
from sklearn.metrics import precision_recall_curve
from threadpoolctl import threadpool_limits
from .infer05e4 import data
from .protocol05e4 import DEST,SEAL,PLAN,NAMES,KEYS,frozen
from .model05e4 import six_indices
from .alarm05 import require,verify,digest,read_json,write_json,write_csv,utc,csv_rows
from .alarm05e3 import metrics as classify
from .evaluate05e3 import groups,risk_timing,timing
from .response05e4 import event_rows,metrics
from .bootstrap05e3 import resamples,ap_replicates
from .summary05 import stats

FIELDS=["event_recall","success50","success100","success200","fa_per_min"]
PAIRS=[(a,b) for i,a in enumerate(NAMES) for b in NAMES[:i]]
RULES=[(m,r) for m in PLAN["modes"] for r in PLAN["rules"]]


def parts(d):
    by=groups(d)
    if d.split=="regression":
        return {k:np.flatnonzero([r["split"]==s and r["version"]==v for r in d.rows])
                for k,v,s in [("regular","v1","test"),("unknown","v1","unknown"),("old_matched","v2","test")]}
    impact=[i for i,r in enumerate(d.rows) if r["impact"]>=0]
    by["fast200"]=np.array([i for i in impact if 0<d.rows[i]["onset"]-d.rows[i]["impact"]<=200],int)
    by["no_impact"]=np.array([i for i,r in enumerate(d.rows) if r["impact"]<0],int)
    return {k:v for k,v in by.items() if k!="v2" and len(v)}


def state(d,model,seed,forecast,output):
    ix,masks=six_indices(d)
    delay=np.array([r["onset"] for r in d.rows])[d.ep]-20*d.tick
    lp=np.array([r["arm"]=="LP" for r in d.rows])[d.ep]
    near=(delay>0)&(delay<=100)
    for j,k in enumerate(PLAN["steps"]):
        truth=d.raw[ix[:,j],:30]
        pred=d.raw[d.ends,:30] if forecast is None else forecast[:,j]*d.scale[:30]+d.mean[:30]
        err=pred.astype(float)-truth
        for name,sel in [("all",np.ones(len(delay),bool)),("LP",lp),("last100",near),
                         ("strict_last100",near&(delay>20*k)),("LP_last100",near&lp)]:
            mask=masks[:,j]&sel
            a=err[mask]
            for field,values in [("norm",a/d.scale[:30]),("gravity",a[:,:3]),("omega",a[:,3:6]),
                                 ("joint",a[:,6:18]),("velocity",a[:,18:])]:
                output.append(dict(model=model,seed=seed,subset=name,ms=20*k,field=field,
                    n=len(a),eligible=int(sel.sum()),mae=np.abs(values).mean() if len(a) else None,
                    rmse=np.sqrt(np.mean(values**2)) if len(a) else None))


def analyze(split):
    j=frozen()
    d=data(split)
    by=parts(d)
    out=DEST/split
    done=read_json(out/"done.json")
    require(done["seal"]==digest(SEAL),"joint seal")
    folder=out/"results"
    folder.mkdir(exist_ok=True)
    tables=defaultdict(list)
    if split=="independent":
        state(d,"hold",0,None,tables["states"])
        t=timing(d)
        for row in t:
            row["feasible50"]=int(row["margin_ms"]>=50)
        write_csv(folder/"feasibility.csv",t)
    for key,run in zip(KEYS,done["runs"],strict=True):
        detail=j["models"][key]
        require(run["key"]==key and run["token"]["weights"]==detail["sha"],"run")
        for f,h in run["files"].items():
            verify(out/key/f,h)
        scores=np.load(out/key/"scores.npy")
        tag=dict(model=detail["model"],seed=detail["seed"])
        if split=="independent":
            if tag["model"]!="classifier":
                state(d,**tag,forecast=np.load(out/key/"states.npy",mmap_mode="r"),output=tables["states"])
            risk_timing(d,scores,tag,tables["phase_scores"])
        curves={}
        for subset,ids in by.items():
            use=np.isin(d.ep,ids)
            for h,ms in enumerate((200,500,1000)):
                eligible=use&(d.y[:,h]>=0)
                y=d.y[eligible,h]
                x=scores[eligible,h]
                cut=detail["cuts"][h]
                tables["classification"].append(dict(**tag,subset=subset,ms=ms,threshold=cut,**classify(y,x,cut)))
                if subset in ("all","v2_LP","regular","unknown","old_matched") and y.sum():
                    precision,recall,threshold=precision_recall_curve(y,x)
                    curves[f"{subset}_{ms}"]=np.stack((precision,recall,np.r_[threshold,np.nan]))
        np.savez_compressed(folder/(key+"_pr.npz"),**curves)
        for mode,rule in RULES:
            policy=detail["alarm"][mode][rule]
            meta=dict(**tag,mode=mode,rule=rule)
            rows,alerts=event_rows(d,scores,mode,policy)
            tables["events"].extend(dict(**meta,**r) for r in rows)
            tables["notifications"].extend(dict(**meta,**r) for r in alerts)
            for name,ii in by.items():
                tables["alarms"].append(dict(**meta,subset=name,**metrics([rows[i] for i in ii])))
        print(utc(),split,key,flush=True)
    for name,rows in tables.items():
        write_csv(folder/(name+".csv"),rows)
    for name,dims,fields in [("classification",["ms"],["ap","precision","recall","f1"]),
                             ("alarms",["mode","rule"],FIELDS+["median_ms","post_delay_ms","hits","false_alarms"]),
                             ("states",["ms","field"],["rmse","mae"])]:
        if name in tables:
            write_csv(folder/(name+"_summary.csv"),stats(tables[name],["model","subset",*dims],fields))
    return tables


def samples(d,records,idx,w):
    def total(field):
        return w@np.bincount(idx,weights=[r[field] for r in records],minlength=w.shape[1])
    def ratio(x,y):
        return np.divide(x,y,out=np.full(len(x),np.nan),where=y>0)
    n=total("event")
    return np.stack([ratio(total(field),n) for field in ["hit","success50","success100","success200"]]
                    +[ratio(total("false_alarms")*3000,total("negative_steps"))])


def bootstrap(tables):
    d=data("independent")
    folder=DEST/"independent/results"
    idx,w,keys=resamples(d)
    require(len(keys)==200 and w.shape==(5001,200),"bootstrap")
    np.savez_compressed(folder/"draws.npz",weights=w[1:].astype(np.uint8),groups=keys)
    ev=defaultdict(list)
    for r in tables["events"]:
        ev[r["model"],r["seed"],r["mode"],r["rule"]].append(r)
    use=d.y[:,2]>=0
    samples_by={}
    leads={}
    for m in NAMES:
        for s in PLAN["seeds"]:
            x=np.load(DEST/"independent"/f"{m}_{s}"/"scores.npy")
            ap=ap_replicates(x[use,2],d.y[use,2],idx[d.ep[use]],w)
            for mode,rule in RULES:
                key=(m,s,mode,rule)
                rows=ev[key]
                require([r["id"] for r in rows]==[r["id"] for r in d.rows],"pairing")
                samples_by[key]=np.vstack([ap,samples(d,rows,idx,w)])
                leads[key]=np.asarray([r["lead_ms"] if r["hit"] else np.nan for r in rows])
            print(utc(),"bootstrap",m,s,flush=True)
    detail,ci=[],[]
    def compare(a,b,kind,mode,rule):
        values=[]
        tag=dict(comparison=kind,a=a,b=b,mode=mode,rule=rule)
        for s in PLAN["seeds"]:
            lhs=(a,s,mode,rule)
            rhs=(b,s,mode,rule)
            if kind=="scoring":
                rhs=(a,s,"one",rule)
            elif kind=="confirmation":
                rhs=(a,s,mode,"k3")
            change=samples_by[lhs]-samples_by[rhs]
            lv,rv=leads[lhs],leads[rhs]
            shared=np.isfinite(lv)&np.isfinite(rv)
            if kind=="interaction":
                change-=samples_by[a,s,"one",rule]-samples_by[b,s,"one",rule]
            values.append(change)
            detail.append(dict(**tag,seed=s,**dict(zip(["ap",*FIELDS],change[:,0])),
                common=int(shared.sum()) if kind!="interaction" else None,
                common_median_ms=np.median(lv[shared]-rv[shared]) if shared.any() and kind!="interaction" else None))
        a3=np.array(values)
        diff=a3.mean(0)
        for i,field in enumerate(["ap",*FIELDS]):
            if field=="ap" and kind!="model":
                continue
            dist=diff[i,1:]
            dist=dist[np.isfinite(dist)]
            ci.append(dict(**tag,metric=field,delta=diff[i,0],positive_seeds=int((a3[:,i,0]>0).sum()),
                           valid=len(dist),lo=np.quantile(dist,.025),hi=np.quantile(dist,.975)))
    for a,b in PAIRS:
        for mode,rule in RULES:
            compare(a,b,"model",mode,rule)
        for rule in PLAN["rules"]:
            compare(a,b,"interaction","blend",rule)
    for a in NAMES:
        for rule in PLAN["rules"]:
            compare(a,a,"scoring","blend",rule)
        for mode in PLAN["modes"]:
            compare(a,a,"confirmation",mode,"graded")
    write_csv(folder/"paired_seed.csv",detail)
    write_csv(folder/"paired_ci.csv",ci)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("split",choices=["independent","regression"])
    split=parser.parse_args().split
    with threadpool_limits(2):
        t=analyze(split)
        if split=="independent":
            bootstrap(t)
    print("PASS",split,utc())
