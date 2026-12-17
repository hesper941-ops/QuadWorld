"""Compare fixed score combinations and confirmation independently on validation."""
import argparse
import numpy as np
from sklearn.metrics import average_precision_score
from .data05e3 import ROOT,require,verify,read_json,write_json,write_csv,utc,digest
from .model05e4 import inputs,OUT,SPEC
from .alarm05e3 import select
from .graded05e3 import optimize
from .evaluate05e3 import stream,event_stats,groups
from .summary05 import stats


def combine(scores,name):
    require(scores.ndim==2 and scores.shape[1]==3 and np.isfinite(scores).all(),"scores")
    require(((scores>=0)&(scores<=1)).all(),"sigmoid")
    w=np.asarray(SPEC["alarm_scores"][name],float)
    # Do not use label masks as features or condition the fusion on future availability.
    return (scores[:,0]*w[0]+scores[:,1]*w[1]+scores[:,2]*w[2])/w.sum()


def calibrate(d,x):
    require(d.split=="validation","no holdout calibration")
    known=d.y[:,2]>=0
    y=d.y[known,2]
    mins=float((y==0).sum())/3000
    k3=select(d,x)["alarm"][2]
    dual=optimize(d.ep[known],d.tick[known],y,x[known,2],mins*SPEC["alarm_budget"])
    return {"k3":k3,"graded":dual}


def measure(d,scores,mode,policies):
    x=scores.astype(float).copy()
    x[:,2]=combine(x,mode)
    by=groups(d)
    for rule,p in policies.items():
        episodes,_=stream(d,x,p["threshold"],p["k"],p.get("high"))
        for sub in ("all","v1","v2","v2_P","v2_LP","v2_LP_down","v2_LP_horizontal"):
            if sub not in by:
                continue
            ii=by[sub]
            use=(d.y[:,2]>=0)&np.isin(d.ep,ii)
            truth=d.y[use,2]
            ap=average_precision_score(truth,x[use,2]) if truth.sum() else None
            metrics=event_stats([episodes[i] for i in ii])
            if sub=="all" and d.split=="validation":
                require(metrics["fa_per_min"]<=SPEC["alarm_budget"] and
                        metrics["hits"]==p["hits"] and metrics["false_alarms"]==p["false_alarms"],"budget")
            yield dict(mode=mode,rule=rule,subset=sub,ap=ap,entry=p["threshold"],high=p.get("high"),**metrics)


def run(smoke):
    d=inputs("validation",smoke)
    stage="smoke" if smoke else "historical"
    folder=OUT/"alarm"/stage
    folder.mkdir(parents=True,exist_ok=True)
    rows=[]
    settings={}
    if smoke:
        records=read_json(OUT/"cpu/complete.json")["records"]
    else:
        records=[x for x in read_json(ROOT/"formal/complete.json")["records"] if x["arm"]=="B"]
    for r in records:
        name,seed=r["model"],r["seed"]
        key=f"B_{name}_{seed}"
        path=OUT/"cpu"/(name+".npz") if smoke else ROOT/"formal"/key/"validation.npz"
        verify(path,r["scores" if smoke else "validation"])
        with np.load(path) as z:
            scores=z["scores"].astype(float)
        require(scores.shape==d.y.shape,"rows")
        for mode in SPEC["alarm_scores"]:
            x=scores.copy()
            x[:,2]=combine(x,mode)
            policies=calibrate(d,x)
            if not smoke and mode=="one":
                prev=read_json(ROOT/"joint.json")["calibration"][key]
                for rule,old in (("k3",prev["alarm"][2]),("graded",prev["graded"])):
                    for field in ("threshold","high","hits","false_alarms"):
                        require(policies[rule].get(field)==old.get(field),"reference drift")
            settings[key+"_"+mode]=policies
            for item in measure(d,scores,mode,policies):
                rows.append(dict(model=name,seed=seed,**item))
            print(utc(),stage,key,mode,policies["k3"]["hits"],policies["graded"]["hits"],flush=True)
    write_csv(folder/"all.csv",rows)
    write_csv(folder/"summary.csv",stats(rows,["model","mode","rule","subset","events"],
        ["ap","event_recall","success100","success200","fa_per_min","median_ms","post_delay_ms"]))
    write_json(folder/"diagnostic_only.json",dict(utc=utc(),split="validation",smoke=smoke,tracks=len(d.rows),
        formal=False,settings=settings))


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--smoke",action="store_true")
    run(p.parse_args().smoke)
