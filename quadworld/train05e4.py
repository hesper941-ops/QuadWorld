"""Train only M2/M3/M4. All outputs are independent of the accepted pilot."""
import os
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG",":4096:8")
import argparse
import shutil
from pathlib import Path
from time import perf_counter
import filelock
import numpy as np
import torch
from sklearn.metrics import average_precision_score
from .current05e4 import P,PLAN,BASE,make
from .model05e4 import SPEC,CFG,CONF,Batch,compute
from .data05e3 import (Frames,check_pack,read_json,write_json,write_csv,digest,
                       require,verify,utc,PACK)
from .net05e3 import code_id
from .train03b import environment,resources,log,save_checkpoint,snapshot


def setup(cpu):
    torch.set_num_threads(4)
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    device=torch.device("cpu" if cpu else "cuda:0")
    if not cpu:
        require(torch.cuda.is_available() and torch.cuda.device_count()==1,"expose one CUDA GPU")
        env=environment(device)
        require("4090" in env["hardware"] and env["torch"]=="2.8.0+cu128"
                and env["numpy"]=="2.1.3" and env["sklearn"]=="1.6.1"
                and env["python"].startswith("3.12."),"verify 05E.3 environment")
        require(shutil.disk_usage(".").free>=3*1024**3,"free disk")
    require(check_pack()==SPEC["pack"] and P["train"]==["short","fusion","current"]
            and P["seeds"]==[2027,2028,2029],"training protocol")
    files=[PLAN,CONF,Path("configs/stage05.json")]
    files.extend(Path(__file__).with_name(n+".py") for n in ("train05e4","current05e4","model05e4"))
    spec=dict(environment=environment(device),input=SPEC["pack"],legacy=code_id(),
              code={p.as_posix() if not p.is_absolute() else p.name:digest(p) for p in files})
    return device,spec


def load_batches(device,small):
    train,val=[Batch(Frames("B",split,small),device) for split in ("train","validation")]
    sets=[]
    for i,b in enumerate((train,val)):
        d=b.data
        require(len(d.rows)==(104 if small else P["episodes"][i]) and
                len(d.y)==([4626,23163][i] if small else P["windows"][i]),"data size")
        sets.append({(r["version"],r["group"] if r["version"]=="v2" else r["id"]) for r in d.rows})
        if not small:
            proof=read_json(PACK/"manifest.json")["protocol"][("B_train","A_validation")[i]]
            np.testing.assert_array_equal(d.counts,proof["counts"])
    require(sets[0].isdisjoint(sets[1]),"overlap")
    return train,val


@torch.no_grad()
def causal(net,data):
    net.eval()
    i=int(np.flatnonzero(data.data.valid[:,2])[0])
    end=int(data.data.ends[i])
    b=slice(i,i+1)
    a=net(data.inputs(b))
    saved=data.x[end+1:end+51].clone()
    try:
        data.x[end+1:end+51]=float("nan")
        c=net(data.inputs(b))
        for left,right in [(a.logits,c.logits),(a.states,c.states)]:
            torch.testing.assert_close(left,right,atol=0,rtol=0)
    finally:
        data.x[end+1:end+51]=saved


@torch.inference_mode()
def validate(net,val):
    net.eval()
    all_scores=[]
    sse=torch.zeros(6,device=val.x.device,dtype=torch.float64)
    for b in torch.arange(len(val.y),device=val.x.device).split(P["batch_size"]):
        out=net(val.inputs(b))
        all_scores.append(out.logits.sigmoid())
        truth,mask=val.targets6(b)
        err=(out.states-truth).masked_fill(~mask[...,None],0)
        sse+=err.double().square().mean(-1).sum(0)
    scores=torch.cat(all_scores).cpu().numpy()
    rmse=(sse/val.valid6.sum(0).clamp_min(1)).sqrt().cpu().numpy()
    require(np.isfinite(scores).all() and np.isfinite(rmse).all(),"validation")
    y=val.data.y
    ap=[]
    for j in range(3):
        use=y[:,j]>=0
        ap.append(float(average_precision_score(y[use,j],scores[use,j])))
    return scores,ap,{f"rmse_{20*k}":float(x) for k,x in zip(P["steps"],rmse)}


def verify_run(folder,r,protocol,key):
    require(r["key"]==key and r["protocol"]==protocol and r["epochs"]==protocol["epochs"],"identity")
    for f in ("latest.pt","best.pt","epochs.csv","validation.npz"):
        verify(folder/f,r["files"][f])


def fit(out,name,seed,train,val,protocol,stop=None):
    key=f"{name}_{seed}"
    device=train.x.device
    epochs=protocol["epochs"]
    folder=out/key
    folder.mkdir(exist_ok=True)
    record=folder/"record.json"
    if record.exists():
        r=read_json(record)
        verify_run(folder,r,protocol,key)
        return r
    torch.manual_seed(seed)
    net=make(name,device)
    causal(net,train)
    opt=torch.optim.AdamW(net.parameters(),lr=CFG["learning_rate"],weight_decay=CFG["weight_decay"])
    hist=[]
    best=None
    latest=folder/"latest.pt"
    if latest.exists():
        state=torch.load(latest,weights_only=True,map_location="cpu")
        require(state["protocol"]==protocol and state["key"]==key,"incompatible resume")
        net.load_state_dict(state["model"])
        opt.load_state_dict(state["optimizer"])
        hist,best=state["history"],state["best"]
        require([r["epoch"] for r in hist]==list(range(1,len(hist)+1)) and len(hist)<=epochs,"epoch order")
        log(out,"resume",key=key,at=len(hist))
    n=len(train.y)
    w=train.weights()
    size=P["batch_size"]
    for epoch in range(len(hist)+1,epochs+1):
        # Shuffling and latent sampling are both reseeded at each epoch boundary.
        s=seed*10000+epoch
        torch.manual_seed(s)
        order=torch.randperm(n,generator=torch.Generator().manual_seed(s)).to(device)
        if device.type=="cuda":
            torch.cuda.reset_peak_memory_stats()
            torch.cuda.synchronize()
        start=perf_counter()
        peak=torch.zeros((),device=device)
        totals={}
        net.train()
        for step,b in enumerate(order.split(size),1):
            opt.zero_grad(set_to_none=True)
            terms=compute(net,name,train,b,w)
            terms["loss"].backward()
            norm=torch.nn.utils.clip_grad_norm_(net.parameters(),CFG["gradient_clip"],error_if_nonfinite=True)
            peak=torch.maximum(peak,norm)
            opt.step()
            for k,t in terms.items():
                totals[k]=totals.get(k,0)+t.detach()*len(b)
            if step%200==0:
                log(out,"progress",key=key,epoch=epoch,step=step)
        if device.type=="cuda":
            torch.cuda.synchronize()
        elapsed=perf_counter()-start
        values={k:float(t)/n for k,t in totals.items()}
        require(step==(n+size-1)//size and np.isfinite(list(values.values())).all() and float(peak)>0,"training")
        _,ap,rmse=validate(net,val)
        row=dict(key=key,epoch=epoch,updates=step,windows=n,**values,grad_max=float(peak),
                 train_s=elapsed,validation_s=perf_counter()-start-elapsed,ap02=ap[0],ap05=ap[1],
                 ap1=ap[2],**rmse,**resources(device))
        hist.append(row)
        if best is None or ap[2]>best["ap"]:
            best=dict(epoch=epoch,ap=ap[2],model={k:v.detach().cpu().clone() for k,v in net.state_dict().items()})
        save_checkpoint(latest,dict(protocol=protocol,key=key,history=hist,best=best,
                                     optimizer=opt.state_dict(),model=net.state_dict()))
        write_csv(folder/"epochs.csv",hist)
        log(out,"epoch",**row)
        if epoch==stop:
            return None
    net.load_state_dict(best["model"])
    causal(net,train)
    scores,ap,rmse=validate(net,val)
    require(ap[2]==best["ap"]==max(x["ap1"] for x in hist),"reload")
    save_checkpoint(folder/"best.pt",best["model"])
    np.savez_compressed(folder/"validation.npz",scores=scores)
    write_csv(folder/"epochs.csv",hist)
    files={f:digest(folder/f) for f in ("latest.pt","best.pt","epochs.csv","validation.npz")}
    r=dict(key=key,model=name,seed=seed,protocol=protocol,epochs=epochs,files=files,ap=ap,rmse=rmse,
           best_epoch=best["epoch"],updates=sum(x["updates"] for x in hist),windows=n,
           counts=train.data.counts.tolist(),parameters=sum(p.numel() for p in net.parameters()))
    write_json(record,r)
    log(out,"selected",key=key,epoch=best["epoch"],ap=ap)
    return r


def finished(phase,spec):
    out=BASE/phase
    doc=read_json(out/"complete.json")
    expected=[f"{m}_{s}" for s in (P["seeds"] if phase=="formal" else P["seeds"][:1]) for m in P["train"]]
    protocol=dict(spec=spec,phase=phase,epochs=P["epochs"] if phase=="formal" else 1)
    require([x["key"] for x in doc["runs"]]==expected and doc["protocol"]==protocol,"incomplete phase")
    for x in doc["runs"]:
        verify_run(out/x["key"],x,protocol,x["key"])
        require(read_json(out/x["key"]/"record.json")==x,"record")


def main(phase):
    device,spec=setup(phase in ("smoke","verify"))
    if phase in ("check","verify"):
        train,val=load_batches(device,False)
        for name in P["train"]:
            causal(make(name,device),train)
        print(utc(),spec,len(train.y),len(val.y),flush=True)
        return
    out=BASE/phase
    out.mkdir(exist_ok=True,parents=True)
    with filelock.FileLock(str(BASE/".lock"),timeout=0):
        if phase=="formal":
            finished("pilot",spec)
        protocol=dict(spec=spec,phase=phase,epochs={"formal":P["epochs"],"smoke":3,"pilot":1}[phase])
        snapshot(out,"protocol.json",protocol)
        log(out,"start",**protocol)
        train,val=load_batches(device,phase!="formal")
        runs=[]
        for seed in (P["seeds"] if phase=="formal" else P["seeds"][:1]):
            for name in (["current"] if phase=="smoke" else P["train"]):
                runs.append(fit(out,name,seed,train,val,protocol))
        write_json(out/"complete.json",dict(protocol=protocol,runs=runs,utc=utc()))
        if phase!="smoke":
            finished(phase,spec)
        log(out,"complete",runs=len(runs))


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("phase",choices=["verify","check","smoke","pilot","formal"])
    main(parser.parse_args().phase)
