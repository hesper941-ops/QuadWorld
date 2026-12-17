"""Seal after both arms finish. Never pick any threshold on held-out inputs."""
import argparse
import json
from pathlib import Path
from functools import lru_cache
import numpy as np
from .data05e3 import (ROOT,V1,V2,CFG,PACK,C,SEEDS,MODELS,sources,check_pack,
                       Frames,read_json,write_json,digest,require,verify,utc,build_part,csv_rows)
from .evaluate05e3 import key,pred,original,select,validation_dir
from .graded05e3 import SPEC,PLAN,select_graded
from .infer05e3 import model_files

SEAL=ROOT/"joint.json"


def checks(directory):
    report=read_json(directory/"verified.json")
    require(report["split"]=="validation","validation only")
    for n,h in report["hashes"].items():
        verify(directory/n,h)
    return read_json(directory/"calibration.json")


def verify_run(phase,name,receipt,manifest,data_id):
    folder=ROOT/phase/name
    r=receipt
    a,m,s=r["arm"],r["model"],r["seed"]
    require(name==key(a,m,s),"identity")
    n=139736 if a=="A" else 167436
    require(r["windows"]==n,"training size")
    if m=="xgb":
        p=manifest["protocol"]
        require(r["protocol"]==p and not p["smoke"] and p["data"]==data_id and p["spec"]==digest(CFG)
                and p["source"]==digest("quadworld/tree05e3.py") and r["updates"]==384,"tree protocol")
        for i,w in enumerate(r["weights"]):
            info=read_json(folder/f"h{i}.json")
            require(info["sha256"]==w and info["protocol"]==p and info["rounds"]==128,"fit")
    else:
        spec=manifest["spec"]
        require(spec["input"]==data_id and spec["environment"]["device"]=="cuda:0","CUDA")
        for module,h in spec["code"].items():
            verify(Path("quadworld")/(module+".py"),h)
        require(r in manifest["records"] and r["protocol"]==dict(phase="formal",**spec),"protocol")
        verify(folder/"epochs.csv",r["epochs_hash"])
        history=csv_rows(folder/"epochs.csv")
        require(r["causal"] and r["epochs"]==len(history)==20 and r["validation_rows"]==195394,"epochs")
        steps=(n+255)//256
        for j,row in enumerate(history,1):
            require(int(row["epoch"])==j and int(row["updates"])==steps and int(row["windows"])==n
                    and int(row["cumulative_updates"])==steps*j,"step count")
        ap=[float(t["ap1"]) for t in history]
        require(np.isfinite(ap).all() and r["best_epoch"]==int(np.argmax(ap))+1 and
                r["best_ap"]==max(ap) and r["updates"]==20*steps,"selection")


def seal():
    require(not SEAL.exists(),"already sealed")
    sources()
    data_id=check_pack()
    require((ROOT/"formal/complete.json").is_file(),"missing formal CUDA training")
    nets=read_json(ROOT/"formal/complete.json")
    pilot=read_json(ROOT/"pilot/complete.json")
    trees=read_json(ROOT/"trees/complete.json")
    verify(ROOT/"trees/runs.csv",trees["records"])
    require(pilot["spec"]==nets["spec"] and len(pilot["records"])==4
            and len(nets["records"])==12 and trees["runs"]==18,"incomplete")
    paths=[CFG,SPEC,PACK/"manifest.json",ROOT/"pilot/complete.json",ROOT/"trees/complete.json",
           ROOT/"formal/complete.json",Path("quadworld/summary05.py"),Path("quadworld/alarm05.py")]
    paths.extend([Path("quadworld/baseline_cache.py"),Path("quadworld/report03b.py"),Path("configs/stage05.json")])
    paths.extend(Path("quadworld").glob("*05e3.py"))
    paths.extend([ROOT/"precision.csv",ROOT/"precision.json",ROOT/"precision_outliers.csv"])
    audit=read_json(ROOT/"budget_audit.json")
    require(audit["policies"]==108 and audit["max_rate"]<=.5,"budget")
    verify(ROOT/"budget_audit.csv",audit["report"])
    paths.extend([ROOT/"budget_audit.csv",ROOT/"budget_audit.json"])
    paths.extend((ROOT/"replay_formal").glob("*/inference.json"))
    cal={}
    val=Frames("A","validation")
    for phase,arms,models in [("trees","AB",["xgb"]),("formal","AB",MODELS[1:]),("reference",["T0"],MODELS)]:
        directory=validation_dir(phase)
        selected=checks(directory)
        paths.extend([directory/"calibration.json",directory/"verified.json"])
        for m in models:
            for a in arms:
                for s in SEEDS:
                    name=key(a,m,s)
                    folder=ROOT/phase/name
                    weights=model_files(m,s,a)
                    require(len(weights)==(3 if m=="xgb" else 1),"models")
                    for path,h in weights:
                        verify(path,h)
                        paths.append(path)
                    x,_=pred(phase,a,m,s)
                    old,legacy=original(m,s)
                    checked=dict(**select(val,x),legacy=legacy,graded=select_graded(val,x))
                    if a=="T0":
                        checked["class_thresholds"]=old
                        paths.extend([folder/"inference.json",folder/"pred.npz"])
                    else:
                        record=read_json(folder/"record.json")
                        verify_run(phase,name,record,trees if m=="xgb" else nets,data_id)
                        np.testing.assert_allclose(record["class_thresholds"],checked["class_thresholds"],rtol=0,atol=1e-7)
                        paths.extend([folder/"record.json",folder/"validation.npz"])
                        if phase=="formal":
                            from sklearn.metrics import average_precision_score
                            ok=val.y[:,2]>=0
                            ap=average_precision_score(val.y[ok,2],x[ok,2])
                            require(abs(ap-record["best_ap"])<1e-10 and checked["alarm"]==record["alarm"],"best")
                            paths.append(folder/"epochs.csv")
                    require(checked==selected[name],"calibration")
                    cal[name]=checked
    require(len(cal)==27,"complete comparisons")
    result=dict(utc=utc(),calibration=cal,plan=PLAN,hashes={p.as_posix():digest(p) for p in paths})
    with SEAL.open("x",encoding="utf-8") as f:
        json.dump(result,f,indent=2,allow_nan=False)
    print(utc(),"sealed",digest(SEAL))


@lru_cache(maxsize=1)
def _verify(seal_hash):
    sources()
    check_pack()
    obj=read_json(SEAL)
    require(obj["plan"]==PLAN,"evaluation drift")
    require(set(obj["calibration"])=={key(a,m,s) for a in ["A","B","T0"] for m in MODELS for s in SEEDS},
            "incomplete joint seal")
    for f,h in obj["hashes"].items():
        verify(f,h)
    require(digest(SEAL)==seal_hash,"changed")
    return seal_hash


def check_joint():
    require(SEAL.is_file(),"test locked until joint freeze")
    _verify(digest(SEAL))
    folder=ROOT/"holdout"
    if folder.exists():
        receipt=read_json(folder/"verified.json")
        require(receipt["seal"]==digest(SEAL),"seal drift")
        for f,h in receipt["files"].items():
            verify(folder/f,h)


def prepare():
    check_joint()
    folder=ROOT/"holdout"
    require(not folder.exists(),"already prepared")
    ref=V2.parent/"baseline"
    for f,h in read_json(ref/"results.json")["files"]["test"].items():
        verify(ref/"sealed_test"/f,h)
    tmp=ROOT/"holdout.build"
    for dataset,split in [(V1,"test"),(V1,"unknown"),(V2,"test")]:
        build_part(dataset,split,tmp)
    files={p.name:digest(p) for p in tmp.iterdir() if p.name!="verified.json"}
    require(len(files)==6,"cache")
    write_json(tmp/"verified.json",dict(seal=digest(SEAL),files=files,utc=utc()))
    tmp.rename(folder)
    check_joint()
    for split,n in [("test",675),("unknown",500),("v2test",200)]:
        require(len(Frames("A",split).rows)==n,"split")


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("action",choices=["seal","prepare"])
    {"seal":seal,"prepare":prepare}[p.parse_args().action]()
