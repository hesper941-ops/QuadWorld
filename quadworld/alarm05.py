"""Stage 05. Choose thresholds using the validation split alone."""
from datetime import datetime, timezone
from pathlib import Path
import json
import numpy as np

from .baseline_cache import digest, read_json, write_csv, write_json
from .data02 import csv_rows

DATA = Path("stage02/dataset")
A = Path("outputs/stage03a")
B = Path("outputs/stage03b/formal")
C = Path("outputs/stage04c/formal")
OUT = Path("outputs/stage05")
CFG = Path("configs/stage05.json")
SPEC = read_json(CFG)
SEEDS = SPEC["seeds"]
MODELS = ("rf","xgb","classifier","auxiliary","full","history_only","no_future_loss")
H = (.2,.5,1.)
SEAL = OUT/"frozen.json"


def require(value, msg):
    if not value:
        raise ValueError(msg)


def utc():
    return datetime.now(timezone.utc).isoformat()


def verify(path, expected):
    require(digest(path) == expected, str(path))


def proof():
    require((SPEC['hz'],SPEC['consecutive'],SPEC['horizon_s'],SPEC['budget_per_min'],SEEDS)
            == (50,3,1,.5,[2027,2028,2029]), "Protocol changed")
    verify(DATA/"delivery_checks.json","f7246f85403faa3545736399dd55083d3410322293041d87a92b043d9fffb047")
    src = [CFG,Path(__file__),DATA/"delivery_checks.json"]
    for f in ("targets.npz","splits.csv","events.csv","config.json","run.jsonl","normalization.json"):
        verify(DATA/f, read_json(DATA/"delivery_checks.json")["sha256"][f])
    for root, public in [(A,"stage03a"),(B,"stage03b/formal"),(C,"stage04c/formal")]:
        f = root/"frozen.json"
        verify(f,digest(Path(public)/"frozen.json"))
        src.append(f)
    return {str(f.name if f==Path(__file__) else f.as_posix()):digest(f) for f in src}


def metadata():
    rows = csv_rows(DATA/"splits.csv")
    events = {r["trajectory_id"]:r for r in csv_rows(DATA/"events.csv")}
    require(len(rows)==len({r["trajectory_id"] for r in rows})==5000 and len(events)==1623,"dataset")
    for i,r in enumerate(rows):
        require(int(r["raw_index"])==i,"raw_index")
        rec = events.get(r["trajectory_id"])
        require(bool(rec)==bool(r["event_onset_s"]), "event table")
        if rec:
            require(float(rec['time_first_s'])==float(r['event_onset_s']) and
                    rec["full_one_second_warning_history"]=="True","event observation")
    return rows


def index(split, rows):
    a = A/f"{split}_prediction_index.npz"
    if split=="validation":
        verify(a,read_json(A/"frozen.json")["validation_prediction_index_sha256"])
    with np.load(a) as z:
        ep,tick,y = (z[k] for k in ["episode_index","control_frame","label"])
        np.testing.assert_array_equal(z["valid"],y>=0)
    for root in (B,C):
        with np.load(root/split/"index.npz") as z:
            for key,target in zip(["episode_index","control_frame","label","label_valid"],[ep,tick,y,y>=0]):
                np.testing.assert_array_equal(z[key],target)
    with np.load(DATA/"targets.npz") as z:
        offsets=z["episode_offsets"]
        valid=z["history_eligible"] & z["label_valid"].any(axis=1)
        ids=[i for i,r in enumerate(rows) if r["split"]==split]
        expected=np.concatenate([np.flatnonzero(valid[offsets[i]:offsets[i+1]])+offsets[i] for i in ids])
        loc=offsets[ep]+tick
        np.testing.assert_array_equal(np.sort(loc),np.sort(expected))
        np.testing.assert_array_equal(z["label"][loc],y)
        require(np.all(tick>=24) and np.all(loc<offsets[ep+1]),"anchor")
    require(set(ep)==set(ids) and np.all(np.diff(loc)>0),"order")
    onset=np.array([float(r["event_onset_s"] or "nan") for r in rows])
    count=np.bincount(ep[y[:,2]==1],minlength=len(rows))
    # One eligible event per episode, all 50 observed warning frames required.
    require(np.all(count[ids]==50*np.isfinite(onset[ids])),"incomplete history")
    np.testing.assert_array_equal(y[:,2]==1,(tick/50>=onset[ep]-1-1e-9)&(tick/50<onset[ep]-1e-9))
    return ep,tick,y,onset


def scores(split, y):
    sealed = read_json(A/"frozen.json")
    for m in MODELS[:2]:
        for seed in SEEDS:
            result=np.full(y.shape,np.nan)
            thresholds=np.zeros(3)
            for rec in sealed["main"]:
                if (rec["model"],rec["seed"])!=(m,seed):
                    continue
                j=rec["horizon_index"]
                if split=="validation":
                    f=(A/rec["model_file"]).parent/"scores.npz"
                    verify(f,rec["artifact_sha256"][f.name])
                else:
                    f=A/"evaluation"/split/(rec["key"]+"_scores.npz")
                with np.load(f) as z:
                    np.testing.assert_array_equal(z["row"],np.flatnonzero(y[:,j]>=0))
                    result[z["row"],j]=z["scores"]
                thresholds[j]=rec["threshold"]
            yield m,seed,result,thresholds
    for root in (B,C):
        frozen=read_json(root/"frozen.json")
        if split=="validation":
            refs=frozen["validation_sha256"]
        else:
            receipt=read_json(root/"evaluation_complete.json")
            verify(root/"frozen.json",receipt["freeze_sha256"])
            refs=receipt["results"][split]
        verify(root/split/"index.npz",refs["index.npz"])
        for r in frozen["models"]:
            if "thresholds" not in r:
                continue
            name=f"{r['model']}_{r['seed']}.npz"
            verify(root/split/name,refs[name])
            with np.load(root/split/name) as z:
                yield r["model"],r["seed"],z["scores"].astype(float),np.asarray(r["thresholds"])


def continuous(ep,tick):
    return np.r_[False,(ep[1:]==ep[:-1])&(np.diff(tick)==1)]


def alarms(ep,tick,x,threshold):
    if threshold is None:
        return np.array([],dtype=int)
    high=x>=threshold
    joins=continuous(ep,tick)
    start=high & ~(joins & np.roll(high,1))
    return np.flatnonzero(start[:-2]&joins[1:-1]&high[1:-1]&joins[2:]&high[2:])+2


def sweep(ep,tick,y,x):
    """An alarm at i occurs for score[i-3] < t <= min(score[i-2:i+1]).
    A discontinuity removes the lower bound. Union hit intervals within each event.
    """
    grid,rank=np.unique(x,return_inverse=True)
    join=continuous(ep,tick)
    i=np.flatnonzero(join[1:-1]&join[2:])+2
    lo=np.where(join[i-2],rank[i-3]+1,0)
    hi=np.minimum(np.minimum(rank[i],rank[i-1]),rank[i-2])
    valid=hi>=lo
    i,lo,hi=i[valid],lo[valid],hi[valid]
    def counts(sel):
        return (np.bincount(lo[sel],minlength=len(grid))-
                np.bincount(hi[sel]+1,minlength=len(grid)+1)[:-1]).cumsum()
    fp=counts(y[i]==0)
    hits=np.zeros(len(grid)+1,dtype=int)
    last={}
    for j in np.flatnonzero(y[i]==1):
        last.setdefault(ep[i[j]],[]).append((lo[j],hi[j]))
    for intervals in last.values():
        end=-1
        for a,b in sorted(intervals):
            if b>end:
                hits[max(a,end+1)]+=1
                hits[b+1]-=1
                end=b
    return grid,hits[:-1].cumsum(),fp


def tests():
    rng=np.random.default_rng(5)
    for n in range(3,90):
        e=np.arange(n)//25
        t=np.cumsum(rng.choice([1,1,1,1,2],n))
        y=(np.arange(n)%25>=11).astype(int)
        x=rng.integers(0,12,n)/11
        grid,hits,fp=sweep(e,t,y,x)
        for threshold,h,f in zip(grid,hits,fp):
            a=[]
            run=0
            for k,score in enumerate(x):
                if k==0 or e[k]!=e[k-1] or t[k]!=t[k-1]+1 or score<threshold:
                    run=0
                if score>=threshold:
                    run+=1
                if run==3:
                    a.append(k)
            np.testing.assert_array_equal(alarms(e,t,x,threshold),a)
            require(f==sum(y[j]==0 for j in a) and h==len({e[j] for j in a if y[j]}),"brute force")
    np.testing.assert_array_equal(alarms(np.zeros(10),np.arange(10),
                                         np.array([1,1,1,1,1,0,1,1,1,1]),1),[2,8])
    print("87 brute-force sweeps passed, including ties, gaps and repeated alarms",flush=True)


def main():
    require(not SEAL.exists(),"Use the existing seal, do not retune")
    OUT.mkdir(exist_ok=True,parents=True)
    tests()
    before=proof()
    rows=metadata()
    ep,tick,Y,_=index("validation",rows)
    k=Y[:,2]>=0
    e,t,y=ep[k],tick[k],Y[k,2]
    minutes=float((y==0).sum())/3000
    events=len(np.unique(e[y==1]))
    record=[]
    for m,seed,result,_ in scores("validation",Y):
        x=result[k,2]
        require(np.all((x>=0)&(x<=1)),m)
        grid,hits,fp=sweep(e,t,y,x)
        ok=np.flatnonzero((fp/minutes<=SPEC["budget_per_min"])&(hits+fp>0))
        threshold=None
        if len(ok):
            best=ok[np.lexsort((-grid[ok],fp[ok],-hits[ok]))[0]]
            threshold=float(grid[best])
        a=alarms(e,t,x,threshold)
        n=len(np.unique(e[a[y[a]==1]]))
        f=int((y[a]==0).sum())
        if threshold is not None:
            require(n==hits[best] and f==fp[best],"sweep/stream mismatch")
        entry=dict(model=m,seed=seed,threshold=threshold,feasible=len(ok),candidates=len(grid),
                   events=events,hits=n,recall=n/events,negative_minutes=minutes,false_alarms=f,
                   fa_per_min=f/minutes,policy="fire" if threshold is not None else "never")
        record.append(entry)
        print(entry,flush=True)
    require(len(record)==len({(r['model'],r['seed']) for r in record})==21,"model list")
    write_csv(OUT/"thresholds.csv",record)
    write_json(SEAL,dict(created_utc=utc(),split="validation",spec=SPEC,hashes=before,
                         table_sha256=digest(OUT/"thresholds.csv"),models=record))
    print("Frozen",digest(SEAL),flush=True)


if __name__=="__main__":
    main()
