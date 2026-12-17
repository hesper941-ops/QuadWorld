"""Validation-only exact two-threshold alarm search, one notification per risk run."""
from pathlib import Path
from collections import Counter
import numpy as np

from .alarm05 import continuous
from .alarm05e3 import scan,fire
from .data05e3 import require,read_json

SPEC=Path("configs/stage05e3_evaluation.json")
PLAN=read_json(SPEC)


def graded(ep,t,x,medium,high):
    if medium is None:
        return np.empty(0,int)
    require(high>medium,"levels")
    active=x>=medium
    starts=np.flatnonzero(active & ~(continuous(ep,t)&np.roll(active,1)))
    single=starts[x[starts]>=high]
    pair=starts[(x[starts]<high)&(starts+1<len(x))]+1
    return np.sort(np.r_[single,pair[active[pair]&continuous(ep,t)[pair]]])


def optimize(ep,t,y,x,budget):
    # A two-frame FALSE alarm cannot become a hit by moving it one frame earlier.
    # This lower bound is valid only because labels are nondecreasing within a run.
    join=continuous(ep,t)
    require(not (join&(y<np.roll(y,1))).any(),"non-monotone labels")
    grid,_,fp=scan(ep,t,y,x,2)
    prev=np.where(join,np.roll(x,1),-np.inf)
    top=float(grid[-1])
    best=(0,0,-np.inf,-np.inf)
    considered=0
    viable=0
    for m in grid[(fp<=budget)&(grid<top)]:
        start=np.flatnonzero((prev<m)&(x>=m))
        pair=start[start+1<len(x)]+1
        pair=pair[join[pair]&(x[pair]>=m)]
        # Initially no immediate triggers. Lower high, replacing second-frame
        # notifications by first-frame notifications at each run's first score.
        counts=Counter(ep[pair[y[pair]==1]].tolist())
        false=int((y[pair]==0).sum())
        changes={top:[]}
        for j in start[x[start]>m]:
            changes.setdefault(float(x[j]),[]).append(j)
        for h in sorted(changes,reverse=True):
            for i in changes[h]:
                if i+1<len(x) and join[i+1] and x[i+1]>=m:
                    if y[i+1]:
                        counts[ep[i]]-=1
                        if counts[ep[i]]==0:
                            del counts[ep[i]]
                    else:
                        false-=1
                if y[i]:
                    counts[ep[i]]+=1
                else:
                    false+=1
            considered+=1
            if false<=budget and (counts or false):
                viable+=1
                best=max(best,(len(counts),-false,float(m),h))
    hits,neg,medium,high=best
    if not np.isfinite(medium):
        medium=high=None
    alarms=graded(ep,t,x,medium,high)
    require(len(np.unique(ep[alarms[y[alarms]==1]]))==hits and (y[alarms]==0).sum()==-neg,"replay")
    return dict(k=2,threshold=medium,high=high,hits=hits,false_alarms=-neg,
                candidates=considered,feasible=viable)


def select_graded(d,scores):
    require(d.split=="validation" and len(d.rows)==PLAN["validation_tracks"] and
            len(scores)==PLAN["validation_windows"] and scores.shape==d.y.shape,"merged validation only")
    use=d.y[:,2]>=0
    ep,t,y,x=d.ep[use],d.tick[use],d.y[use,2],scores[use,2].astype(float)
    require(np.isfinite(x).all(),"finite")
    minutes=float((y==0).sum())/3000
    r=optimize(ep,t,y,x,minutes*PLAN["budget_negative_min"])
    events=len(np.unique(ep[y==1]))
    return dict(**r,negative_minutes=minutes,events=events,fa_per_min=r["false_alarms"]/minutes,
                recall=r["hits"]/events)


def replay(ep,t,x,threshold,k,high=None):
    """Independent scalar implementation, also used to audit fixed test decisions."""
    rows=[]
    if threshold is None:
        return rows
    length=0
    notified=False
    for i,p in enumerate(x):
        if i==0 or ep[i]!=ep[i-1] or t[i]!=t[i-1]+1 or p<threshold:
            length=0
            notified=False
        length+=int(p>=threshold)
        if not notified and (length>=k or (high is not None and p>=high)):
            rows.append(i)
            notified=True
    return rows


def tests():
    rng=np.random.default_rng(225)
    n=0
    for size in range(2,100):
        ep=np.arange(size)//14
        t=np.cumsum(rng.choice([1,1,1,2],size))
        y=(np.arange(size)%14>7).astype(int)
        x=rng.integers(0,10,size)/10
        cap=int(rng.integers(0,7))
        best=(0,0,None,None)
        for lo in np.unique(x):
            for hi in np.unique(x):
                if hi<=lo:
                    continue
                idx=np.asarray(replay(ep,t,x,lo,2,hi),int)
                np.testing.assert_array_equal(idx,graded(ep,t,x,lo,hi))
                neg=int((y[idx]==0).sum())
                if len(idx) and neg<=cap:
                    best=max(best,(len(np.unique(ep[idx[y[idx]==1]])),-neg,lo,hi))
                n+=1
        r=optimize(ep,t,y,x,cap)
        require((r["hits"],-r["false_alarms"],r["threshold"],r["high"])==best,"exhaustive search")
    print(n,"threshold pairs and 98 exhaustive searches passed")


if __name__=="__main__":
    tests()
