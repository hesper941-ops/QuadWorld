"""Recompute all E4 decisions with episode-local threshold matrices and a scalar counter."""
from collections import defaultdict
import numpy as np

from .alarm05 import (OUT,DATA,SEAL,proof,verify,require,digest,read_json,write_json,csv_rows,utc)


def brute(ep,t,y,x):
    grid=np.unique(x)
    delta=np.zeros((2,len(grid)+1),dtype=np.int64)
    edges=np.r_[0,np.flatnonzero(ep[1:]!=ep[:-1])+1,len(y)]
    for a,b in zip(edges,edges[1:]):
        cuts=np.unique(x[a:b])
        high=x[a:b,None]>=cuts
        # Runs qualify on the third sample only. Columns enumerate all distinct regimes.
        fire=high[2:]&high[1:-1]&high[:-2]
        adjacent=np.diff(t[a:b])==1
        fire &= (adjacent[1:]&adjacent[:-1])[:,None]
        fire[1:] &= ~(high[:-3]&adjacent[:-2,None])
        positive=y[a+2:b]==1
        local=np.array([fire[positive].any(0),fire[~positive].sum(0)],dtype=np.int64)
        delta[:,0]+=local[:,0]
        delta[:,np.searchsorted(grid,cuts)+1]+=np.diff(local,axis=1,append=np.zeros((2,1),dtype=int))
    hit,fp=delta[:,:-1].cumsum(axis=1)
    feasible=(hit+fp>0)&(fp*6000<=np.sum(y==0))
    if not feasible.any():
        return None,0
    select=feasible&(hit==hit[feasible].max())
    select &= fp==fp[select].min()
    return float(grid[select].max()),int(feasible.sum())


def main():
    seal=read_json(SEAL)
    proof_file=read_json(OUT/"evaluated.json")
    verify(SEAL,proof_file["freeze"])
    require(seal["hashes"]==proof() and seal["created_utc"]<proof_file["start_utc"],"freeze")
    for name,h in proof_file["sha256"].items():
        verify(OUT/name,h)
    logs=defaultdict(list)
    events=defaultdict(dict)
    stats={}
    for name,kind in [("alarms",logs),("events",events),("warning",stats)]:
        for r in csv_rows(OUT/(name+".csv")):
            key=r["split"],r["model"],int(r["seed"])
            if name=="events":
                kind[key][int(r["episode"])]=r
            elif name=="alarms":
                kind[key].append(r)
            else:
                kind[key]=r
    rows=csv_rows(DATA/"splits.csv")
    checked=0
    for split in ["validation","test","unknown"]:
        with np.load(OUT/(split+"_windows.npz")) as z:
            ids=np.flatnonzero(z["labels"][:,2]>=0)
            ep,t,y=z['episode_index'][ids],z['control_frame'][ids],z['labels'][ids,2]
            for rec in seal['models']:
                model,seed,cut=rec["model"],rec["seed"],rec["threshold"]
                key=split,model,seed
                tag=f"{model}_{seed}"
                x=z[tag][ids,2]
                if split=="validation":
                    threshold,n=brute(ep,t,y,x)
                    require(threshold==cut and n==rec["feasible"],("threshold",key,threshold,n))
                stream=[]
                run=0
                prev=None
                for j,(i,k,v) in enumerate(zip(ep,t,x)):
                    if prev!=(i,k-1):
                        run=0
                    run=run+1 if cut is not None and v>=cut else 0
                    if run==3:
                        stream.append(j)
                    prev=i,k
                np.testing.assert_array_equal(z["alarm_"+tag],ids[stream])
                seen={}
                fp=0
                for j,r in zip(stream,logs[key],strict=True):
                    i=ep[j]
                    require(int(r["episode"])==i and int(r["tick"])==t[j] and float(r["score"])==x[j],"alignment")
                    T=rows[i]["event_onset_s"]
                    delay=round(float(T)-t[j]/50,8) if T else None
                    if T and 0<delay<=1:
                        require(r['status']==("repeat" if i in seen else "hit"),"duplicate")
                        seen.setdefault(i,delay)
                    else:
                        require(r["status"]=="false" and y[j]==0,"early or false")
                        fp+=1
                    checked+=1
                eligible={i for i,r in enumerate(rows) if r["split"]==split and r["event_onset_s"]}
                require(set(events[key])==eligible,"missing events")
                for i,r in events[key].items():
                    require(int(r['hit'])==int(i in seen) and
                            (float(r['lead_s']) if r['lead_s'] else None)==seen.get(i),"event lead")
                v=stats[key]
                require(len(seen)==int(v["hits"]) and fp==int(v["false_alarms"]),"counts")
                np.testing.assert_allclose(float(v["fa_per_min"]),fp*3000/(y==0).sum(),atol=1e-12)
                if seen:
                    np.testing.assert_allclose(float(v["median_lead_s"]),np.median(list(seen.values())),atol=1e-9)
                else:
                    require(v["median_lead_s"]=="","undefined")
            print(utc(),split,"independent checks passed",flush=True)
    require(checked==proof_file["rows"]["alarms"] and len(stats)==63,"alarm table")
    out=dict(passed=True,completed=utc(),seal=digest(SEAL),optimal_thresholds=21,
             policies_checked=63,alarm_rows=checked,event_rows=sum(map(len,events.values())))
    write_json(OUT/"checks.json",out)
    print(out)


if __name__=="__main__":
    main()
