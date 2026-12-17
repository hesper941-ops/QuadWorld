"""Frozen V1 scoring on the new matched population, with separate seed processes."""
from pathlib import Path
from time import perf_counter
import sys
import platform
import numpy as np
from .alarm05 import A,B,C,DATA,SEEDS,verify,digest,read_json,write_json,require,csv_rows,utc
from .data02 import statistics
from .design05e2 import ROOT, DATA2 as M, SEAL, SPEC, allocation


def manifest():
    plan,_=allocation()
    info=read_json(M/"verified.json")
    require(info["passed"] and info["blocks"]==250 and info["allocation"]==digest(ROOT/"allocation.json"),"incomplete")
    verify(M/"manifest.csv",info["manifest"])
    rows=csv_rows(M/"manifest.csv")
    expected=[(p["group"],p["split"],a) for p in plan for a in SPEC["conditions"]]
    require([(x["group"],x["split"],x["arm"]) for x in rows]==expected,"membership")
    seal=read_json(SEAL)
    for f,h in seal["hashes"].items():
        verify(Path("quadworld")/f if f=="alarm05.py" else Path(f),h)
    return rows


def load():
    rows=manifest()
    x,y,ends,ep,tick=[],[],[],[],[]
    n=0
    for i,r in enumerate(rows):
        f=M/r["trajectory"]
        verify(f,r["sha256"])
        with np.load(f) as z:
            a=z["input_45"]
            t=np.flatnonzero(z["history_eligible"]&z["label_valid"].any(axis=1))
            require(t.min()>=24 and len(t)==t[-1]-t[0]+1 and a.shape[1]==45 and np.isfinite(a).all(),"anchors")
            np.testing.assert_allclose(z['time_s'][t],t/50,rtol=0,atol=1e-8)
            tick.append(t)
            ends.append(t+n)
            ep.append(np.full(len(t),i))
            x.append(a)
            y.append(z["label"][t])
            n+=len(a)
    return dict(episode=np.concatenate(ep),tick=np.concatenate(tick),label=np.concatenate(y)),np.concatenate(x),np.concatenate(ends)


def main(family):
    start=perf_counter()
    ts=utc()
    index,x,end=load()
    order=end[:,None]+np.arange(-24,1)
    log=dict(start=ts,python=platform.python_version(),numpy=np.__version__,seal=digest(SEAL),
             manifest=digest(M/"manifest.csv"),windows=len(end),weights={})
    results={}
    log.update(batch_size=512 if family!="trees" else 1024,allocation=digest(ROOT/"allocation.json"))
    dest=ROOT/"baseline"
    dest.mkdir(exist_ok=True)
    require(not (dest/(family+".json")).exists(),"already scored")
    print(ts,family,len(end),flush=True)
    if family=="trees":
        from .baseline03a import model_load,score
        import sklearn,xgboost
        log.update(sklearn=sklearn.__version__,xgboost=xgboost.__version__)
        features=np.concatenate([statistics(x[order[j:j+1024]]) for j in range(0,len(end),1024)])
        for rec in read_json(A/"frozen.json")["main"]:
            path=A/rec["model_file"]
            verify(path,rec["artifact_sha256"][path.name])
            log["weights"][path.as_posix()]=digest(path)
            name=rec["model"]
            key=name+"_"+str(rec["seed"])
            model=model_load(name,path)
            model.set_params(n_jobs=1)
            results.setdefault(key,np.full((len(end),3),np.nan))[:,rec["horizon_index"]]=score(model,features)
        require(len(log["weights"])==18,"tree models")
    elif family in {str(s) for s in SEEDS}:
        import torch
        from .rssm04 import RSSM
        from .sequence03b import LSTMModel
        torch.set_num_threads(3)
        torch.set_num_interop_threads(1)
        log.update(torch=torch.__version__,device="cpu",threads=3)
        norm=read_json(DATA/"normalization.json")["sequence_45"]
        mean,scale=[np.asarray(norm[k],np.float32) for k in ("mean","scale")]
        frames=torch.from_numpy((x-mean)/scale)
        batches=torch.from_numpy(order).split(512)
        with torch.inference_mode():
            for root in (B,C):
                frozen=read_json(root/"frozen.json")
                verify(root/"run.json",frozen["run_sha256"])
                cfg=read_json(root/"run.json")["effective"]
                for rec in frozen["models"]:
                    if "thresholds" not in rec or str(rec["seed"])!=family:
                        continue
                    name=rec["model"]
                    path=root/rec["weights"]
                    verify(path,rec["weights_sha256"])
                    log["weights"][path.as_posix()]=digest(path)
                    net=LSTMModel(name,cfg['hidden_size']) if root==B else RSSM(cfg,name)
                    net.load_state_dict(torch.load(path,map_location="cpu",weights_only=True))
                    net.eval()
                    key=name+"_"+str(rec["seed"])
                    logits=[]
                    for batch in batches:
                        output=net(frames[batch])
                        logits.append(output[0] if root==B else output.logits)
                    results[key]=torch.cat(logits).sigmoid().numpy()
                    print(utc(),key,round(perf_counter()-start,2),flush=True)
        require(len(log["weights"])==5,"sequence models")
    else:
        raise ValueError(family)
    for arr in results.values():
        require(np.all((arr>=0)&(arr<=1)),"scores")
    f=dest/(family+".npz")
    np.savez_compressed(f,**index,**results)
    log.update(end=utc(),wall_s=perf_counter()-start,sha256=digest(f))
    write_json(dest/(family+".json"),log)
    print(log["wall_s"],log["sha256"],flush=True)


if __name__=="__main__":
    main(sys.argv[1])
