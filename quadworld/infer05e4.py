"""Joint validation calibration and sealed scoring. No fitting on held-out trajectories."""
from concurrent.futures import ProcessPoolExecutor
from time import perf_counter
from pathlib import Path
import argparse
import numpy as np
import torch
from sklearn.metrics import average_precision_score
from .protocol05e4 import DEST,GPU,PLAN,KEYS,CONF,DESIGN,SEAL,TEST,frozen
from .current05e4 import make,BASE
from .model05e4 import Batch,inputs,SPEC
from .data05e3 import ROOT,PACK,Frames,read_json,write_json,write_csv,digest,verify,require,utc,count_labels
from .alarm05e3 import f1
from .alarm05e4 import combine,calibrate
from .response05e4 import event_rows,metrics


def sources():
    old=read_json(ROOT/"joint.json")
    path=ROOT/"formal/complete.json"
    verify(ROOT/"joint.json",SPEC["source_seal"])
    verify(path,old["hashes"][path.as_posix()])
    old_records=[r for r in read_json(path)["records"] if r["arm"]=="B"]
    proof=read_json(DEST/"receipt.json")
    require(len(proof["jobs"])==12,"GPU receipt")
    verify(DEST/"runs05e4.tar.gz",proof["sha256"])
    require(sum(t["updates"] for t in proof["jobs"] if t["phase"]=="formal")==117900,"updates")
    for line in (DEST/"received/RESULTS.sha256").read_text().splitlines():
        h,f=line.split("  ",1)
        verify(DEST/"received"/f,h)
    info={}
    for r in old_records+read_json(GPU/"formal/complete.json")["runs"]:
        key=f"{r['model']}_{r['seed']}"
        legacy=r["model"] in PLAN["reuse"]
        folder=ROOT/"formal"/("B_"+key) if legacy else GPU/"formal"/key
        model=folder/"best.pt"
        score=folder/"validation.npz"
        h=r["weights"] if legacy else r["files"]["best.pt"]
        verify(model,h)
        verify(score,r["validation"] if legacy else r["files"]["validation.npz"])
        require(r["epochs"]==20 and r["updates"]==13100 and r["windows"]==167436,"training")
        info[key]=dict(path=model.as_posix(),sha=h,original=score.as_posix(),seed=r["seed"],
                       model=r["model"],best_epoch=r["best_epoch"],gpu_ap=r["best_ap"] if legacy else r["ap"][2])
    require(sorted(info)==sorted(KEYS),"runs")
    return info


def data(split):
    if split=="validation":
        return inputs(split)
    frozen()
    if split=="independent":
        receipt=read_json(TEST/"complete.json")
        require(receipt["seal"]==digest(SEAL) and receipt["tracks"]==800,"test provenance")
        for f,h in receipt["files"].items():
            verify(TEST/f,h)
        parts=[(TEST/"index.json",TEST/"frames.npz")]
    else:
        require(split=="regression","split")
        root=ROOT/"holdout"
        check=read_json(root/"verified.json")
        require(check["seal"]==SPEC["source_seal"],"previous regression")
        for f,h in check["files"].items():
            verify(root/f,h)
        parts=[(root/(f+".json"),root/(f+".npz")) for f in ("v1_test","v1_unknown","v2_test")]
    d=Frames.__new__(Frames)
    d.split=split
    d.rows=[]
    cursor=0
    blocks=[]
    for index,values in parts:
        with np.load(values) as z:
            array=z["frames"]
            blocks.append((array,z["ends"]+cursor,z["y"],z["valid"]))
        d.rows.extend(dict(t,start=t["start"]+cursor,stop=t["stop"]+cursor) for t in read_json(index))
        cursor+=len(array)
    d.raw,d.ends,d.y,d.valid=(np.concatenate(v) for v in zip(*blocks))
    starts=np.array([r["start"] for r in d.rows])
    d.ep=np.searchsorted(starts,d.ends,side="right")-1
    d.tick=d.ends-starts[d.ep]
    d.future=np.where(d.valid,d.ends[:,None]+[10,25,50],d.ends[:,None])
    d.counts=count_labels(d.y)
    normal=read_json(PACK/"normalization.json")["sequence_45"]
    d.mean,d.scale=[np.asarray(normal[k],np.float32) for k in ("mean","scale")]
    require(len(d.rows)==(800 if split=="independent" else 1375) and d.tick.min()>=24 and
            all(d.rows[i]["start"]==d.rows[i-1]["stop"] for i in range(1,len(d.rows))) and
            len(d.raw)==d.rows[-1]["stop"] and np.isfinite(d.raw).all(),"data layout")
    return d


def init_worker(split):
    global D,STORE
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    D=data(split)
    STORE=Batch(D,torch.device("cpu"))


@torch.inference_mode()
def infer(key,detail):
    start=perf_counter()
    name=detail["model"]
    folder=DEST/D.split/key
    folder.mkdir(exist_ok=True,parents=True)
    path=folder/"scores.npy"
    receipt=folder/"receipt.json"
    token=dict(weights=detail["sha"],source=digest(__file__),
               seal=None if D.split=="validation" else digest(SEAL),split=D.split)
    if receipt.exists():
        r=read_json(receipt)
        require(r["token"]==token,"stale scores")
        for f,h in r["files"].items():
            verify(folder/f,h)
        return r
    verify(detail["path"],detail["sha"])
    model=make("short" if name=="full" and D.split=="independent" else name).eval()
    model.load_state_dict(torch.load(detail["path"],map_location="cpu",weights_only=True),strict=True)
    save_states=D.split=="independent" and name!="classifier"
    if save_states:
        states=np.lib.format.open_memmap(folder/"states.npy",mode="w+",dtype=np.float32,shape=(len(D.y),6,30))
    scores=[]
    for i in range(0,len(D.y),256):
        b=slice(i,i+256)
        x=STORE.inputs(b)
        out=model(x)
        if save_states:
            if name=="full" and i==0:
                old=make("full").eval()
                old.load_state_dict(model.state_dict())
                torch.testing.assert_close(old(x).logits,out.logits,atol=2e-6,rtol=1e-5)
            states[b]=out.states.numpy()
            require(np.isfinite(states[b]).all(),"finite states")
        scores.append(out[0].sigmoid().numpy())
    x=np.concatenate(scores)
    require(x.shape==D.y.shape and np.isfinite(x).all(),"scores")
    np.save(path,x)
    files={path.name:digest(path)}
    if save_states:
        states.flush()
        del states
        files["states.npy"]=digest(folder/"states.npy")
    result=dict(key=key,token=token,files=files,seconds=perf_counter()-start)
    if D.split=="validation":
        with np.load(detail["original"]) as z:
            gpu=z["scores"]
        discrepancy=np.abs(gpu-x)
        cuts=[]
        gap=[]
        ap=[]
        for j in range(3):
            use=D.y[:,j]>=0
            y=D.y[use,j]
            cuts.append(f1(y,x[use,j]))
            ap.append(float(average_precision_score(y,x[use,j])))
            gap.append(abs(ap[-1]-float(average_precision_score(y,gpu[use,j]))))
        require(abs(float(average_precision_score(y,gpu[use,2]))-detail["gpu_ap"])<1e-9,"selection")
        require(max(gap)<1e-4 and discrepancy.max()<.002,"cross-backend discrepancy")
        policy={}
        for mode in PLAN["modes"]:
            z=x.astype(float)
            z[:,2]=combine(z,mode)
            policy[mode]=calibrate(D,z)
            for rule,p in policy[mode].items():
                events,_=event_rows(D,x,mode,p)
                result_check=metrics(events)
                require(result_check["hits"]==p["hits"] and result_check["false_alarms"]==p["false_alarms"]
                        and result_check["fa_per_min"]<=PLAN["budget"],"validation budget")
        result.update(cuts=cuts,alarm=policy,ap=ap,ap_gap=gap,max_abs=float(discrepancy.max()))
    write_json(receipt,result)
    print(utc(),D.split,key,result["seconds"],flush=True)
    return result


def run(split,workers):
    validation=split=="validation"
    verify(DESIGN,PLAN["holdout"])
    if validation:
        require(not SEAL.exists() and not TEST.exists(),"already frozen")
        info=sources()
    else:
        info=frozen()["models"]
    with ProcessPoolExecutor(max_workers=workers,initializer=init_worker,initargs=(split,)) as pool:
        records=list(pool.map(infer,KEYS,[info[k] for k in KEYS]))
    if validation:
        paths=[CONF,DESIGN,BASE/"upload.json",DEST/"receipt.json",ROOT/"joint.json",
               PACK/"normalization.json",Path("configs/stage05e4.json"),Path("configs/stage05e3.json"),
               Path("configs/stage05e2.json"),Path("configs/stage05e3_evaluation.json")]
        paths.extend(sorted(Path("quadworld").glob("*05e4.py")))
        paths.extend(Path("quadworld")/(f+".py") for f in ("collect05e1","collect05e2","labels","alarm05",
           "alarm05e3","bootstrap05e3","graded05e3","evaluate05e3","data05e3","rssm04","sequence03b","net05e3"))
        chosen={}
        for k,r in zip(KEYS,records):
            require(k==r["key"],"pair")
            chosen[k]=dict(**info[k],**{f:r[f] for f in ("alarm","cuts","ap","ap_gap","max_abs")})
            paths.append(DEST/"validation"/k/"receipt.json")
        write_json(SEAL,dict(models=chosen,utc=utc(),hashes={f.as_posix():digest(f) for f in paths}))
        frozen()
    write_json(DEST/split/"done.json",dict(utc=utc(),seal=digest(SEAL),runs=records))
    print("Complete",split,digest(SEAL))


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("split",choices=["validation","independent","regression"])
    parser.add_argument("--workers",type=int,default=3)
    args=parser.parse_args()
    run(args.split,args.workers)
