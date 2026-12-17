"""Recompute T0 on permitted inputs. Test inference requires the joint seal."""
import argparse
import numpy as np
from .data05e3 import (ROOT,SEEDS,MODELS,Frames,read_json,write_json,verify,digest,
                       utc,require,check_pack,sources)
from .alarm05 import A,B,C


def model_files(name,seed,arm):
    if arm=="T0":
        if name=="xgb":
            rows=[r for r in read_json(A/"frozen.json")["main"] if r["model"]==name and r["seed"]==seed]
            rows.sort(key=lambda r:r["horizon_index"])
            return [(A/r["model_file"],r["artifact_sha256"]["model.ubj"]) for r in rows]
        root=B if name=="classifier" else C
        r=next(r for r in read_json(root/"frozen.json")["models"] if r["model"]==name and r["seed"]==seed)
        return [(root/r["weights"],r["weights_sha256"])]
    p=ROOT/("trees" if name=="xgb" else "formal")/f"{arm}_{name}_{seed}"
    weights=read_json(p/"record.json")["weights"]
    if name=="xgb":
        return [(p/f"h{i}.ubj",w) for i,w in enumerate(weights)]
    return [(p/"best.pt",weights)]


def infer(d,split,family,root,arms):
    if split!="validation":
        from .freeze05e3 import check_joint
        check_joint()
    if family=="tree":
        from .baseline03a import model_load,score
        names=["xgb"]
        x=d.stats()
    else:
        import torch
        from .net05e3 import TensorStore,predict,network
        names=["classifier","full"]
        torch.set_num_threads(4)
        v=TensorStore(d,torch.device("cpu"))
    for name in names:
        for arm in arms:
            for seed in SEEDS:
                key=f"{arm}_{name}_{seed}"
                work=root/key
                work.mkdir(exist_ok=True,parents=True)
                files=model_files(name,seed,arm)
                for path,h in files:
                    verify(path,h)
                if (work/"inference.json").exists():
                    rec=read_json(work/"inference.json")
                    require(rec["weights"]==[h for _,h in files] and rec["split"]==split,"model drift")
                    verify(work/"pred.npz",rec["sha256"])
                    continue
                states=None
                if name=="xgb":
                    result=[]
                    for path,h in files:
                        model=model_load(name,path)
                        model.set_params(n_jobs=6)
                        result.append(score(model,x))
                    scores=np.stack(result,axis=1)
                else:
                    net=network(name,"cpu")
                    net.load_state_dict(torch.load(files[0][0],map_location="cpu",weights_only=True))
                    scores,states=predict(net,v,name,state=True)
                require(scores.shape==d.y.shape and np.isfinite(scores).all(),"scores")
                np.savez_compressed(work/"pred.npz",scores=scores,**({"states":states} if states is not None else {}))
                write_json(work/"inference.json",dict(split=split,key=key,weights=[h for _,h in files],
                    windows=len(scores),sha256=digest(work/"pred.npz"),utc=utc()))
                print(utc(),split,key,len(scores),flush=True)


def main(family,held,replay=False):
    sources()
    check_pack()
    if replay:
        require(not held and family=="neural","replay validation only")
        infer(Frames("A","validation"),"validation",family,ROOT/"replay_formal",["A","B"])
    elif held:
        from .freeze05e3 import check_joint
        check_joint()
        for split in ("test","unknown","v2test"):
            infer(Frames("A",split),split,family,ROOT/"final"/split,["T0","A","B"])
    else:
        infer(Frames("A","validation"),"validation",family,ROOT/"reference",["T0"])


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("family",choices=["tree","neural"])
    p.add_argument("--held",action="store_true")
    p.add_argument("--replay",action="store_true")
    a=p.parse_args()
    main(a.family,a.held,a.replay)
