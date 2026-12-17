"""Keep the frozen 05E.3 event semantics; quantify inference delay separately."""
import numpy as np
from .current05e4 import P,BASE
from .model05e4 import inputs,OUT
from .timing05e4 import smoke_paths
from .data05e3 import ROOT,read_json,write_json,write_csv,require,csv_rows,verify
from .alarm05e4 import combine,calibrate
from .evaluate05e3 import stream,event_stats
from .alarm05e3 import fire
from .graded05e3 import graded


def event_rows(d,scores,mode,policy):
    x=scores.astype(float).copy()
    x[:,2]=combine(x,mode)
    rows,alerts=stream(d,x,policy["threshold"],policy["k"],policy.get("high"))
    for r in rows:
        r["success50"]=int(bool(r["hit"]) and r["lead_ms"]>=50)
        r["feasible50"]=int(r["margin_ms"]>=50) if "margin_ms" in r else None
        if r["impact_ms"]>=0 and r["onset_ms"]>=0:
            for k in (1,2,3):
                r[f"feasible50_k{k}"]=int(r["onset_ms"]-r["impact_ms"]-20*k>=50)
    return rows,alerts


def metrics(rows):
    result=event_stats(rows)
    n=result["events"]
    result["success50"]=sum(r["success50"] for r in rows)/n if n else None
    return result


def schedule(ep,tick,times,busy):
    times=np.asarray(times,dtype=float)
    require(len(times)>0 and np.isfinite(times).all() and (times>=0).all(),"latencies")
    if not busy:
        return np.arange(len(ep)),np.resize(times,len(ep))
    # One inference worker. Skip frames received while busy, without queuing them.
    accepted=[]
    ready=-1
    for i,(e,t) in enumerate(zip(ep,tick*20)):
        if i==0 or e!=ep[i-1] or t>=ready:
            ready=t+times[len(accepted)%len(times)]
            accepted.append(i)
    return np.array(accepted,dtype=int),np.resize(times,len(accepted))


def adjusted(d,score,policy,indices,times):
    # Input scores are frozen. Use acquisition time for negative exposure/FP.
    # An in-window alarm delivered at or after onset is a late miss.
    keep=d.y[indices,2]>=0
    ix=indices[keep]
    ep,t,x=d.ep[ix],d.tick[ix],score[ix]
    lo,hi=policy["threshold"],policy.get("high")
    j=fire(ep,t,x,lo,policy["k"]) if hi is None else graded(ep,t,x,lo,hi)
    onset=np.array([r["onset"] for r in d.rows])
    positive=d.y[ix[j],2]==1
    lead=onset[ep[j]]-20*t[j]-times[keep][j]
    available=np.zeros(len(onset))
    np.maximum.at(available,ep[j[positive]],lead[positive])
    n=int((onset>=0).sum())
    good=available[available>0]
    fa=int((~positive).sum())
    minutes=float((d.y[:,2]==0).sum())/3000
    return dict(events=n,hits=len(good),event_recall=len(good)/n if n else None,
                median_ms=float(np.median(good)) if len(good) else None,
                **{"success"+str(k):float((available>=k).sum())/n if n else None for k in P["lead_ms"]},
                false_alarms=fa,fa_per_min=fa/minutes if minutes else None,
                late_notifications=int((positive&(lead<=0)).sum()),dropped=len(d.ep)-len(indices))


def main(folder):
    d=inputs("validation",True)
    raw=csv_rows(folder/"times.csv")
    results=[]
    settings={}
    records=[]
    for name,_,path in smoke_paths():
        trace=np.array([float(x["ms"]) for x in raw if x["model"]==name])
        require(len(trace)==320,"timing")
        schedules={k:schedule(d.ep,d.tick,t,b) for k,t,b in [
            ("ideal",[0.],False),("delay",trace,False),("busy",trace,True),
            ("busy25",[25.],True)]}
        with np.load(path) as data:
            scores=data["scores"].astype(float)
        for mode in P["modes"]:
            x=scores.copy()
            x[:,2]=combine(scores,mode)
            policies=calibrate(d,x)
            settings[name+"_"+mode]=policies
            for rule,policy in policies.items():
                tag=dict(model=name,mode=mode,rule=rule)
                rows,_=event_rows(d,scores,mode,policy)
                records.extend(dict(**tag,**r) for r in rows)
                baseline=metrics(rows)
                require(baseline["fa_per_min"]<=P["budget"] and baseline["hits"]==policy["hits"],"budget")
                for label,sch in schedules.items():
                    row=adjusted(d,x[:,2],policy,*sch)
                    if label=="ideal":
                        for k in ("hits","false_alarms","median_ms","success50","success100","success200"):
                            require(row[k]==baseline[k],"replay "+k)
                    results.append(dict(**tag,scenario=label,**row))
    write_csv(folder/"response.csv",results)
    if folder!=BASE:
        require(settings==read_json(BASE/"validation_only.json"),"threshold drift")
        require([r["hits"] for r in results if r["scenario"]=="ideal"]==
                [int(r["hits"]) for r in csv_rows(BASE/"response.csv") if r["scenario"]=="ideal"],"replay drift")
        print("PASS repeat",len(results))
        return
    write_csv(BASE/"events.csv",records)
    write_json(BASE/"validation_only.json",settings)
    d=inputs("validation")
    prior=read_json(OUT/"alarm/historical/diagnostic_only.json")["settings"]
    joint=read_json(ROOT/"joint.json")
    path=ROOT/"formal/complete.json"
    verify(path,joint["hashes"][path.as_posix()])
    archive=[]
    for r in read_json(path)["records"]:
        if r["arm"]!="B":
            continue
        key=f"B_{r['model']}_{r['seed']}"
        folder=ROOT/"formal"/key
        verify(folder/"best.pt",r["weights"])
        verify(folder/"validation.npz",r["validation"])
        with np.load(folder/"validation.npz") as z:
            scores=z["scores"]
        for mode in P["modes"]:
            for rule,p in prior[key+"_"+mode].items():
                rows,_=event_rows(d,scores,mode,p)
                a=metrics(rows)
                require(a["hits"]==p["hits"] and a["false_alarms"]==p["false_alarms"],"legacy")
                archive.append(dict(model=r["model"],seed=r["seed"],mode=mode,rule=rule,
                                    weights=r["weights"],**a))
    require(len(archive)==24,"controls")
    write_csv(BASE/"controls.csv",archive)
    print("PASS",len(results),len(archive))


if __name__=="__main__":
    import argparse
    parser=argparse.ArgumentParser()
    parser.add_argument("--repeat",action="store_true")
    main(BASE/"repeat" if parser.parse_args().repeat else BASE)
