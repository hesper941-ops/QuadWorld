"""Matched-block exploration, no fitting and no threshold search."""
from collections import defaultdict
from pathlib import Path
from math import comb
import json
import numpy as np

from .alarm05 import (SEEDS,MODELS,verify,digest,read_json,write_json,write_csv,require,
                      csv_rows,alarms,utc)
from .score05e1 import ROOT,M,SEAL,SPEC,manifest

ARMS=SPEC["conditions"]


def subsets(rows):
    yield "all","all",rows
    for by in ("direction","band","phase"):
        for key in sorted({x[by] for x in rows}):
            yield by,key,[r for r in rows if r[by]==key]


def estimate(v,rng):
    v=np.asarray(v,float)
    if not len(v):
        return dict(n=0)
    b=rng.choice(v,(SPEC["replicates"],len(v)),replace=True).mean(1)
    return dict(n=len(v),mean=v.mean(),median=np.median(v),low=np.quantile(b,.025),high=np.quantile(b,.975),
                positive=int((v>1e-7).sum()),negative=int((v<-1e-7).sum()))


def read_data():
    rows,cuts=manifest()
    scores={}
    base={}
    for f in ["trees","sequence"]:
        info=read_json(ROOT/(f+".json"))
        require(info["seal"]==digest(SEAL) and info["manifest"]==digest(M/"manifest.csv"),"version")
        file=ROOT/(f+".npz")
        verify(file,info["sha256"])
        with np.load(file) as z:
            for k in ("episode","tick","label"):
                np.testing.assert_array_equal(z[k],base.setdefault(k,z[k]))
            for name in set(z.files)-set(base):
                scores[name]=z[name].astype(float)
    require(set(scores)=={f"{m}_{s}" for m in MODELS for s in SEEDS},"21 runs")
    return rows,cuts,base,scores


def main():
    print(utc(),"start",flush=True)
    rows,cuts,index,scores=read_data()
    groups=sorted({r['group'] for r in rows})
    lookup={(r['group'],r['arm']):i for i,r in enumerate(rows)}
    outputs=defaultdict(list)
    window=np.flatnonzero(index['label'][:,2]>=0)
    ep,t,y=index['episode'][window],index['tick'][window],index['label'][window,2]
    pos=np.flatnonzero(y==1)
    idx={(int(i),int(j)):k for k,(i,j) in enumerate(zip(ep,t))}
    require(len(idx)==len(t),"duplicates")
    summary={}
    for i,r in enumerate(rows):
        f=M/r["trajectory"]
        verify(f,r["sha256"])
        with np.load(f) as a:
            tick=int(r['push_tick'])
            speed=np.linalg.norm(a['body_linear_mps'][:,:2],axis=1)
            tilt=np.max(np.abs(a["roll_pitch_deg"]),axis=1)
            rate=np.linalg.norm(a["input_45"][:,3:6],axis=1)
            height=a["height_m"]
            valid=a["history_eligible"]&a["label_valid"][:,2]
            np.testing.assert_array_equal(t[ep==i],np.flatnonzero(valid))
            event=int(bool(r["onset"]))
            require(int((y[ep==i]==1).sum())==50*event,"incomplete event")
            summary[i]=dict(group=r['group'],arm=r['arm'],id=r['id'],direction=r["direction"],
                            band=r["band"],phase=r["phase"],unstable=event,cause=r['cause'],
                            delay_ms=round((float(r["onset"])-tick/50)*1000,3) if event else None,
                            min_height_m=float(a["sim_height_m"].min()),peak_tilt_deg=float(np.abs(a["sim_roll_pitch_deg"]).max()),
                            pre_speed_mps=speed[tick-1],pre_tilt_deg=tilt[tick-1],pre_height_m=height[tick-1],
                            pre_omega=rate[tick-1],negative_steps=int((y[ep==i]==0).sum()))
            offsets={"pre_low":int(r["low_tick"])-1,"pre_push":tick-1,"at_push":tick}
            offsets.update({"plus"+str(j*20):tick+j for j in SPEC["post_ticks"]})
            for point,j in offsets.items():
                k=idx.get((i,j))
                if k is None:
                    continue
                outputs["motion_points"].append(dict(id=r["id"],group=r["group"],arm=r["arm"],point=point,
                    tick=j,height_m=height[j],tilt_deg=tilt[j],omega_rad_s=rate[j],speed_mps=speed[j],
                    contact_legs=int(a["foot_contact"][j].sum()),label=y[k]))
    outputs["motion"]=list(summary.values())
    rng=np.random.default_rng(SPEC['bootstrap_seed'])
    blocks=[r for r in summary.values() if r["arm"]=="N"]
    for by,level,block in subsets(blocks):
        ids=[r["group"] for r in block]
        state=lambda g,arm:summary[lookup[g,arm]]
        for arm in ARMS:
            armdata=[state(g,arm) for g in ids]
            events=[a for a in armdata if a["unstable"]]
            fields=["pre_speed_mps","pre_omega","pre_height_m","pre_tilt_deg","min_height_m","peak_tilt_deg"]
            outputs["conditions"].append(dict(by=by,level=level,arm=arm,groups=len(ids),events=len(events),
                event_rate=len(events)/len(ids),delay_median_ms=np.median([v["delay_ms"] for v in events]) if events else None,
                **{k+"_median":np.median([v[k] for v in armdata]) for k in fields}))
        delta=np.array([state(g,"LP")["unstable"]-state(g,"P")["unstable"] for g in ids])
        n=int(np.abs(delta).sum())
        p=min(1.,2*sum(comb(n,i) for i in range(min((delta==1).sum(),(delta==-1).sum())+1))/2**n)
        both=sum(state(g,"LP")["unstable"]*state(g,"P")["unstable"] for g in ids)
        outputs['event_pairs'].append(dict(by=by,level=level,both=both,neither=len(ids)-n-both,only_LP=sum(delta==1),
            only_P=sum(delta==-1),p_exact=p,**estimate(delta,rng)))
    require(len(pos)==50*sum(r["unstable"] for r in summary.values()),"event labels")
    for model in MODELS:
        mean=np.mean([scores[f"{model}_{seed}"][window,2] for seed in SEEDS],axis=0)
        for seed in SEEDS:
            cut=cuts[model,seed]
            x=scores[f"{model}_{seed}"][window,2]
            fired=alarms(ep,t,x,cut)
            lead={}
            fp=defaultdict(int)
            for k in fired:
                i=int(ep[k])
                status="false"
                if y[k]:
                    status="repeat" if i in lead else "hit"
                    lead.setdefault(i,round((float(rows[i]['onset'])-t[k]/50)*1000,4))
                else:
                    fp[i]+=1
                outputs["alarms"].append(dict(model=model,seed=seed,id=rows[i]['id'],tick=t[k],
                    alarm_s=t[k]/50,score=x[k],threshold=cut,status=status))
            for i,v in summary.items():
                outputs["episodes"].append(dict(**v,model=model,seed=seed,threshold=cut,hit=int(i in lead),
                     lead_ms=lead.get(i),false_alarms=fp[i],max_score=x[ep==i].max()))
            for by,level,block in subsets(blocks):
                for arm in ARMS:
                    use=[lookup[r["group"],arm] for r in block]
                    n=sum(summary[i]["unstable"] for i in use)
                    delays=[lead[i] for i in use if i in lead]
                    minutes=sum(summary[i]["negative_steps"] for i in use)/3000
                    false=sum(fp[i] for i in use)
                    outputs["metrics"].append(dict(model=model,seed=seed,by=by,level=level,arm=arm,groups=len(use),
                        events=n,hits=len(delays),event_recall=len(delays)/n if n else None,
                        median_lead_ms=np.median(delays) if delays else None,
                        success100=sum(v>=100 for v in delays)/n if n else None,
                        success200=sum(v>=200 for v in delays)/n if n else None,
                        false_alarms=false,negative_min=minutes,fa_per_min=false/minutes))
        for g in groups:
            i=[lookup[g,arm] for arm in ARMS]
            base=rows[i[0]]
            low,push=int(base["low_tick"]),int(base["push_tick"])
            def values(j):
                positions=[idx.get((a,j)) for a in i]
                return [mean[k] if k is not None else None for k in positions]
            before=values(low-1)
            pre=values(push-1)
            at=values(push)
            require(np.ptp(before)<1e-5 and abs(pre[0]-pre[2])<1e-5 and abs(pre[1]-pre[3])<1e-5,"prefix")
            require(abs(at[0]-at[2])<1e-5 and abs(at[1]-at[3])<1e-5,"push leakage")
            tag=dict(model=model,group=g,direction=base["direction"],band=base["band"],phase=base["phase"])
            for point,j in [("pre_low",low-1),("pre_push",push-1),("at_push",push)]+[
                    ("plus"+str(v*20),push+v) for v in SPEC["post_ticks"]]:
                N,L,P,LP=values(j)
                outputs["paired_scores"].append(dict(**tag,point=point,tick=j,N=N,L=L,P=P,LP=LP,
                    natural=N-before[0],friction=L-N,low_DID=(L-before[1])-(N-before[0]),
                    impact_normal=P-N if P is not None else None,impact_low=LP-L if LP is not None else None,
                    interaction=(LP-L)-(P-N) if P is not None and LP is not None else None))
        data=[r for r in outputs["paired_scores"] if r["model"]==model]
        for by,level,block in subsets(blocks):
            if by not in ('all','direction'):
                continue
            for point in dict.fromkeys(r["point"] for r in data):
                gset={r["group"] for r in block}
                sample=[r for r in data if r["point"]==point and r['group'] in gset]
                for k in ("N","L","P","LP","natural","friction","low_DID","impact_normal","impact_low","interaction"):
                    vals=[r[k] for r in sample if r[k] is not None]
                    outputs["contrasts"].append(dict(model=model,by=by,level=level,point=point,metric=k,**estimate(vals,rng)))
        print(utc(),model,"done",flush=True)
    from .summary05 import stats
    outputs["metrics_summary"]=stats(outputs["metrics"],["model","by","level","arm","groups","events"],
        ["hits","event_recall","median_lead_ms","success100","success200","false_alarms","fa_per_min"])
    for name,data in outputs.items():
        write_csv(ROOT/(name+".csv"),data)
    write_json(ROOT/"analysis.json",dict(end=utc(),seal=digest(SEAL),rows={n:len(d) for n,d in outputs.items()},
              files={k:digest(ROOT/(k+".csv")) for k in outputs}))


if __name__=="__main__":
    main()
