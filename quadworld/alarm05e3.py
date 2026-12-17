"""Exact run-length threshold scan with the same objective as stage 05."""
import numpy as np
from sklearn.metrics import precision_recall_curve, average_precision_score
from .alarm05 import require,continuous


def fire(ep,tick,x,cut,k):
    if cut is None or len(x)<k:
        return np.empty(0,int)
    high=x>=cut
    joins=continuous(ep,tick)
    n=len(x)-k+1
    starts=(high & ~(joins & np.roll(high,1)))[:n]
    for lag in range(1,k):
        starts &= joins[lag:lag+n]&high[lag:lag+n]
    return np.flatnonzero(starts)+k-1


def scan(ep,tick,y,x,k):
    require(k in (1,2,3) and len(x)>0 and np.isfinite(x).all(),"rule")
    grid,rank=np.unique(x,return_inverse=True)
    join=continuous(ep,tick)
    i=np.arange(max(0,len(x)-k+1))
    hi=rank[i].copy()
    for lag in range(1,k):
        hi=np.where(join[i+lag],np.minimum(hi,rank[i+lag]),-1)
    lo=np.where(join[i],rank[i-1]+1,0)
    keep=lo<=hi
    i,lo,hi=i[keep]+k-1,lo[keep],hi[keep]
    neg=y[i]==0
    fp=(np.bincount(lo[neg],minlength=len(grid)+1)-np.bincount(hi[neg]+1,minlength=len(grid)+1)).cumsum()[:-1]
    # Union all threshold ranges producing a hit within the same episode.
    hits=np.zeros(len(grid)+1,dtype=int)
    ranges={}
    for j in np.flatnonzero(~neg):
        ranges.setdefault(ep[i[j]],[]).append((lo[j],hi[j]))
    for values in ranges.values():
        last=-1
        for a,b in sorted(values):
            if b>last:
                hits[max(a,last+1)]+=1
                hits[b+1]-=1
                last=b
    return grid,hits.cumsum()[:-1],fp


def f1(y,x):
    p,r,t=precision_recall_curve(y,x)
    v=np.divide(2*p*r,p+r,out=np.zeros_like(p),where=p+r>0)[:-1]
    return float(t[np.flatnonzero(np.isclose(v,v.max(),atol=1e-12,rtol=0))[-1]])


def select(d,scores):
    require(d.split=="validation" and scores.shape==d.y.shape,"validation only")
    windows=[]
    for j in range(3):
        use=d.y[:,j]>=0
        windows.append(f1(d.y[use,j],scores[use,j]))
    use=d.y[:,2]>=0
    e,t,y,x=d.ep[use],d.tick[use],d.y[use,2],scores[use,2].astype(float)
    neg=float((y==0).sum())/3000
    n=len(np.unique(e[y==1]))
    rules=[]
    for k in (1,2,3):
        grid,hits,fp=scan(e,t,y,x,k)
        ok=np.flatnonzero((fp/neg<=.5)&(hits+fp>0))
        cut=None
        if len(ok):
            best=ok[np.lexsort((-grid[ok],fp[ok],-hits[ok]))[0]]
            cut=float(grid[best])
        activated=fire(e,t,x,cut,k)
        h=len(np.unique(e[activated[y[activated]==1]]))
        false=int((y[activated]==0).sum())
        if cut is not None:
            require(h==hits[best] and false==fp[best],"stream")
        rules.append(dict(k=k,threshold=cut,hits=h,events=n,recall=h/n if n else None,
            negative_minutes=neg,false_alarms=false,fa_per_min=false/neg,candidates=len(grid),feasible=len(ok)))
    return dict(class_thresholds=windows,alarm=rules)


def metrics(y,x,cut):
    positive=int(y.sum())
    pred=x>=cut
    tp=int((pred & (y==1)).sum())
    pp=int(pred.sum())
    return dict(n=len(y),positives=positive,prevalence=positive/len(y) if len(y) else None,
        ap=float(average_precision_score(y,x)) if positive else None,
        precision=tp/pp if pp else None,recall=tp/positive if positive else None,
        f1=2*tp/(pp+positive) if positive else None,tp=tp,fp=pp-tp,fn=positive-tp,tn=len(y)-pp-positive+tp)


def tests():
    from .alarm05 import sweep
    random=np.random.default_rng(2027)
    checks=0
    for n in range(1,120):
        e=np.arange(n)//26
        t=np.cumsum(random.choice([1,1,1,1,2],n))
        y=(np.arange(n)%26>=11).astype(int)
        x=random.integers(0,12,n)/11
        for k in (1,2,3):
            arrays=scan(e,t,y,x,k)
            if k==3 and n>=3:
                for a,b in zip(arrays,sweep(e,t,y,x)):
                    np.testing.assert_array_equal(a,b)
            for cut,h,f in zip(*arrays):
                actual=[]
                run=0
                for j,score in enumerate(x):
                    if not j or e[j]!=e[j-1] or t[j]!=t[j-1]+1 or score<cut:
                        run=0
                    run+=int(score>=cut)
                    if run==k:
                        actual.append(j)
                np.testing.assert_array_equal(fire(e,t,x,cut,k),actual)
                require(f==sum(y[j]==0 for j in actual) and h==len({e[j] for j in actual if y[j]}),"brute")
                checks+=1
    print(checks,"thresholds consistent with streaming replay, 117 original 3-frame scans matched")


if __name__=="__main__":
    tests()
