"""Fresh A/B XGBoost fits. No evaluation outside combined validation."""
import os
os.environ["OMP_NUM_THREADS"]="6"
from pathlib import Path
from time import perf_counter
import argparse
import numpy as np
import xgboost,sklearn
from sklearn.metrics import average_precision_score
from .baseline03a import (MemorySampler,make_model,model_parameters,model_load,score,
                         threshold_f1,metrics,log)
from .data05e3 import (C,CFG,ROOT,Frames,SEEDS,check_pack,sources,require,utc,
                      verify,digest,write_json,read_json,write_csv)


def check_cache(d,x):
    sp=d.split
    root=Path("outputs/stage03a/cache")/sp
    meta=read_json("stage03a/frozen.json")[sp+"_cache"]
    for name in ("x.npy","index.npy","y.npy"):
        verify(root/name,meta[name])
    old=np.load(root/"x.npy",mmap_mode="r")
    idx=np.load(root/"index.npy")
    n=len(old)
    np.testing.assert_array_equal(d.y[:n],np.load(root/"y.npy"))
    np.testing.assert_array_equal(d.tick[:n],idx[:,1])
    np.testing.assert_array_equal(np.array([r["raw_index"] for r in d.rows])[d.ep[:n]],idx[:,0])
    np.testing.assert_array_equal(x[:n],old)
    print(utc(),"V1 cache identical",sp,n,flush=True)


def main(smoke):
    sources()
    data_id=check_pack()
    config=read_json("configs/stage03a.json")
    records=read_json("stage03a/frozen.json")["main"]
    tasks=[r for r in records if r["model"]=="xgb"]
    out=ROOT/("smoke_tree" if smoke else "trees")
    out.mkdir(exist_ok=True)
    require(config["cpu_threads"]==6,"frozen thread count")
    protocol=dict(data=data_id,spec=digest(CFG),xgb=xgboost.__version__,sklearn=sklearn.__version__,omp_threads=6,
        source=digest(Path(__file__)),smoke=smoke)
    require(protocol["xgb"]=="3.0.5" and len(tasks)==9,"frozen versions")
    if not smoke:
        require(read_json(ROOT/"smoke_tree/complete.json")["protocol"]==dict(protocol,smoke=True),"pilot first")
    start=perf_counter()
    val=Frames("A","validation",smoke)
    val_x=val.stats()
    if not smoke:
        check_cache(val,val_x)
    receipts=[]
    for arm in "AB":
        d=Frames(arm,"train",smoke)
        x=d.stats()
        if not smoke:
            check_cache(d,x)
        log(out,"data",arm=arm,windows=len(x),counts=d.counts.tolist(),prep_elapsed=perf_counter()-start)
        for seed in (SEEDS[:1] if smoke else SEEDS):
            work=out/f"{arm}_xgb_{seed}"
            work.mkdir(exist_ok=True)
            rows=[]
            pred=np.empty(val.y.shape,dtype=np.float64)
            for h in range(3):
                meta=next(x for x in tasks if x["seed"]==seed and x["horizon_index"]==h)
                model=make_model("xgb",int(meta["key"].split("_c")[-1]),config,seed)
                params=model_parameters(model)
                require(meta["parameters"]==params,"configuration mismatch")
                target=work/f"h{h}.ubj"
                receipt=work/f"h{h}.json"
                ok=d.y[:,h]>=0
                y=d.y[ok,h]
                weights=len(y)/(2*d.counts[h])
                require((d.counts[h]>0).all(),"class support")
                if receipt.exists():
                    obj=read_json(receipt)
                    require(obj["protocol"]==protocol and obj["params"]==params,"resume")
                    verify(target,obj["sha256"])
                else:
                    log(out,"start",arm=arm,seed=seed,h=h)
                    with MemorySampler() as mem:
                        data=x[ok]
                        w=weights[y]
                        tic=perf_counter()
                        model.fit(data,y,sample_weight=w)
                        elapsed=perf_counter()-tic
                        del data,w
                    require(model.get_booster().num_boosted_rounds()==128,"tree rounds")
                    model.save_model(target)
                    if not smoke and arm=="A":
                        verify(target,meta["artifact_sha256"]["model.ubj"])
                    obj=dict(arm=arm,model="xgb",seed=seed,horizon=C["horizons"][h],windows=len(y),
                        negatives=int(d.counts[h,0]),positives=int(d.counts[h,1]),
                        weights=weights.tolist(),fit_s=elapsed,peak_rss=mem.peak,rounds=128,sha256=digest(target),
                        protocol=protocol,params=params)
                    write_json(receipt,obj)
                loaded=model_load("xgb",target)
                loaded.set_params(n_jobs=6)
                tic=perf_counter()
                pred[:,h]=score(loaded,val_x)
                duration=perf_counter()-tic
                valid=val.y[:,h]>=0
                yy,ss=val.y[valid,h],pred[valid,h]
                threshold=threshold_f1(yy,ss)
                row=dict(**{k:v for k,v in obj.items() if k not in ("protocol","params","weights")},
                    threshold=threshold,predict_s=duration,**{"val_"+k:v for k,v in metrics(yy,ss,threshold).items()})
                rows.append(row)
                print(utc(),arm,seed,h,len(y),round(obj["fit_s"],2),round(row["val_ap"],6),flush=True)
                log(out,"fit",**row)
            np.savez_compressed(work/"validation.npz",scores=pred)
            write_json(work/"record.json",dict(arm=arm,seed=seed,model="xgb",windows=len(d.y),
                updates=sum(r["rounds"] for r in rows),class_thresholds=[r["threshold"] for r in rows],
                validation=digest(work/"validation.npz"),weights=[r["sha256"] for r in rows],protocol=protocol))
            receipts.extend(rows)
        del x,d
    write_csv(out/"runs.csv",receipts)
    write_json(out/"complete.json",dict(end=utc(),protocol=protocol,runs=len(receipts),
               elapsed=perf_counter()-start,fit=sum(x["fit_s"] for x in receipts),
               peak_rss=max(r["peak_rss"] for r in receipts),records=digest(out/"runs.csv")))
    print(utc(),"done",len(receipts),flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--smoke",action="store_true")
    main(p.parse_args().smoke)
