"""Paired directional cluster bootstrap. Recompute pooled AP including exact ties."""
import argparse
import numpy as np
from sklearn.metrics import average_precision_score
from threadpoolctl import threadpool_limits
from .data05e3 import (ROOT,C,Frames,SEEDS,read_json,write_csv,write_json,require,utc,digest)
from .evaluate05e3 import pred,key,groups,stream

FIELDS=("ap","event_recall","success100","success200","fa_per_min")


def resamples(d):
    group={}
    for r in d.rows:
        if r["version"]=="v2":
            group.setdefault(r["group"],[]).append(r)
    keys=sorted(group)
    index={g:i for i,g in enumerate(keys)}
    for g,items in group.items():
        require({r["arm"] for r in items}=={"N","L","P","LP"} and len(items)==4
                and len({r["direction"] for r in items})==1,"block")
    rng=np.random.default_rng(C["bootstrap_seed"])
    weights=np.ones((1+C["bootstrap"],len(keys)),np.float32)
    for direction in ("down","horizontal"):
        col=[index[g] for g in keys if group[g][0]["direction"]==direction]
        n=len(col)
        require(n>0,"missing stratum")
        weights[1:,col]=rng.multinomial(n,np.full(n,1/n),size=len(weights)-1)
        require((weights[:,col].sum(1)==n).all(),"stratum size")
    return np.array([index.get(r["group"],-1) for r in d.rows]),weights,keys


def ap_replicates(x,y,g,w):
    # At each distinct positive score, tabulate all rows and positives >= that score by block.
    levels=np.unique(x[y==1])[::-1]
    if len(levels)==0:
        return np.full(len(w),np.nan)
    idx=np.searchsorted(-levels,-x,side="left")
    shape=(len(levels)+1,w.shape[1])
    bins=idx*w.shape[1]+g
    def counts(b):
        return np.bincount(b,minlength=np.prod(shape)).reshape(shape)[:-1].astype(np.float32)
    denom=counts(bins).cumsum(0)
    increments=counts(bins[y==1])
    ans=[]
    for i in range(0,len(w),256):
        a=w[i:i+256].T
        n=denom@a
        step=increments@a
        hits=step.cumsum(0)
        precision=np.divide(hits,n,out=np.zeros_like(n,dtype=float),where=n>0,dtype=float)
        ans.append(np.divide((precision*step).sum(0),hits[-1],out=np.full(n.shape[1],np.nan),where=hits[-1]>0))
    result=np.concatenate(ans)
    for b in [0,1,7,13]:
        if np.isfinite(result[b]):
            actual=average_precision_score(y,x,sample_weight=w[b,g])
            require(abs(actual-result[b])<1e-10,"weighted AP")
    return result


def samples(d,x,records,idx,w,ii):
    ep=idx[ii]
    require(ep.min()>=0,"V2 only")
    keep=np.isin(d.ep,ii)&(d.y[:,2]>=0)
    ap=ap_replicates(x[keep,2],d.y[keep,2],idx[d.ep[keep]],w)
    def total(field):
        return w@np.bincount(ep,weights=[records[j][field] for j in ii],minlength=w.shape[1])
    def ratio(a,b):
        return np.divide(a,b,out=np.full(len(a),np.nan),where=b>0)
    events=total("event")
    return np.stack([ap,ratio(total("hit"),events),ratio(total("success100"),events),
                     ratio(total("success200"),events),ratio(total("false_alarms")*3000,total("negative_steps"))])


def main(phase):
    test=phase=="joint"
    if test:
        from .freeze05e3 import check_joint
        check_joint()
    split="v2test" if test else "validation"
    d=Frames("A",split)
    target=ROOT/("results_v2test" if test else "analysis_"+phase)
    cal=read_json(ROOT/"joint.json")["calibration"] if test else read_json(target/"calibration.json")
    by=groups(d)
    idx,w,keys=resamples(d)
    require(len(keys)==50 and len(w)==5001,"design")
    dest=ROOT/("boot_"+phase)
    dest.mkdir(exist_ok=True)
    rows=[]
    np.savez_compressed(dest/"draws.npz",weights=w[1:].astype(np.uint8),groups=keys)
    for m in (["xgb"] if phase=="trees" else C["models"] if test else C["models"][1:]):
        values={}
        for seed in SEEDS:
            for arm in ("A","B"):
                x,_=pred(phase,arm,m,seed,split)
                policy=cal[key(arm,m,seed)]["alarm"][2]
                require(policy["k"]==3,"primary")
                records,_=stream(d,x,policy["threshold"],3)
                for name in ("v2","v2_LP","v2_P","v2_LP_down","v2_LP_horizontal","common_P","common_LP"):
                    if name in by:
                        values[name,seed,arm]=samples(d,x,records,idx,w,by[name])
        delta_arrays={}
        for sub in sorted({k[0] for k in values}):
            a,b=[np.stack([values[sub,s,arm] for s in SEEDS]) for arm in ("A","B")]
            for seed,aa,bb in list(zip(SEEDS,a,b))+[("mean",a.mean(0),b.mean(0))]:
                for j,field in enumerate(FIELDS):
                    delta=bb[j]-aa[j]
                    usable=delta[1:][np.isfinite(delta[1:])]
                    ci=np.quantile(usable,[.025,.975]) if len(usable) else [None,None]
                    rows.append(dict(split=split,m=m,subset=sub,s=seed,metric=field,
                        A=aa[j,0] if np.isfinite(aa[j,0]) else None,B=bb[j,0] if np.isfinite(bb[j,0]) else None,
                        delta=delta[0] if np.isfinite(delta[0]) else None,low=ci[0],high=ci[1],
                        valid=len(usable),repeats=len(w)-1))
                    if seed=="mean":
                        delta_arrays[sub+"_"+field]=delta[1:]
        np.savez_compressed(dest/(m+".npz"),**delta_arrays)
        print(utc(),split,m,len(rows),flush=True)
    write_csv(dest/"paired.csv",rows)
    write_json(dest/"checks.json",dict(utc=utc(),groups=len(keys),repeats=len(w)-1,seed=C["bootstrap_seed"],
        deltas=digest(dest/"paired.csv"),draws=digest(dest/"draws.npz"),weighted_ap_checked=True))


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("phase",choices=["trees","formal","joint"])
    with threadpool_limits(limits=1,user_api="blas"):
        main(p.parse_args().phase)
