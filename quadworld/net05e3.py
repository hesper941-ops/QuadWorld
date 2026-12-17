"""Single-device paired training. The upload contains no test loader inputs."""
import os
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG",":4096:8")
import argparse
import json
from pathlib import Path
from time import perf_counter
import filelock
import numpy as np
import torch
from sklearn.metrics import average_precision_score
from .data05e3 import (C,ROOT,SEEDS,check_pack,Frames,read_json,write_json,write_csv,
                       require,digest,utc,verify)
from .train03b import log,resources,environment,snapshot,save_checkpoint
from .sequence03b import LSTMModel,objective as classifier_loss
from .rssm04 import RSSM,objective as rssm_loss
from .alarm05e3 import select


def code_id():
    names=("net05e3","alarm05e3","data05e3","sequence03b","rssm04","data02","baseline_cache","alarm05","train03b","report03b")
    return {n:digest(Path(__file__).with_name(n+".py")) for n in names}


class TensorStore:
    def __init__(self,d,device):
        self.data=d
        self.x=torch.as_tensor((d.raw-d.mean)/d.scale,device=device)
        self.ends=torch.as_tensor(d.ends,device=device)
        self.history=torch.arange(-24,1,device=device)
        self.future=torch.as_tensor(d.future,device=device)
        self.mask=torch.as_tensor(d.valid,device=device)
        self.y=torch.as_tensor(d.y,dtype=torch.float32,device=device)

    def inputs(self,b):
        return self.x[self.ends[b,None]+self.history]

    def targets(self,b):
        return self.x[self.future[b],:30],self.mask[b]

    def weights(self):
        require(self.data.split=="train","weight source")
        c=self.data.counts
        require((c>0).all(),"class counts")
        return torch.as_tensor(c.sum(1,keepdims=True)/(2*c),dtype=torch.float32,device=self.x.device)


def network(name,device):
    cfg=C["net"][name]
    model=LSTMModel(name,cfg["hidden_size"]) if name=="classifier" else RSSM(cfg,"full")
    return model.to(device)


def loss(net,name,data,b,w):
    x=data.inputs(b)
    out=net(x)
    cfg=C["net"][name]
    if name=="classifier":
        return {"loss":classifier_loss(out,data,b,w,cfg["aux_state_weight"])}
    return rssm_loss(out,x,data.y[b],*data.targets(b),w,cfg,"full")


@torch.inference_mode()
def predict(net,d,name,state=False):
    net.eval()
    scores,forecast=[],[]
    for k in range(0,len(d.y),256):
        out=net(d.inputs(slice(k,k+256)))
        scores.append(out[0].sigmoid())
        if name=="full" and state:
            forecast.append(out.states)
    scores=torch.cat(scores).cpu().numpy()
    require(np.isfinite(scores).all(),"scores")
    states=None
    if forecast:
        states=torch.cat(forecast).cpu().numpy()*d.data.scale[:30]+d.data.mean[:30]
        require(np.isfinite(states).all(),"states")
    return scores,states


def causal_check(net,name,d):
    net.eval()
    with torch.no_grad():
        # Modify real future frame storage, including invalid or truncated horizons.
        eligible=np.flatnonzero(d.data.valid[:,0])
        k=int(eligible[len(eligible)//2])
        b=slice(k,k+1)
        end=int(d.data.ends[k])
        x=d.inputs(b)
        first=net(x)
        saved=d.x[end+1:end+51].clone()
        try:
            d.x[end+1:end+51]=float("nan")
            second=net(d.inputs(b))
            torch.testing.assert_close(first[0],second[0],rtol=0,atol=0)
            if name=="full":
                torch.testing.assert_close(first.states,second.states,rtol=0,atol=0)
        finally:
            d.x[end+1:end+51]=saved
        if name=="full":
            b=torch.as_tensor(np.flatnonzero(~d.data.valid[:,2])[:32],device=d.x.device)
            require(len(b)>0,"mask test")
            x=d.inputs(b)
            out=net(x)
            y,mask=d.targets(b)
            w=d.weights()
            def compute(target):
                return rssm_loss(out,x,d.y[b],target,mask,w,C["net"][name],name)["loss"]
            torch.testing.assert_close(compute(y),compute(y.masked_fill(~mask[...,None],float("nan"))),atol=0,rtol=0)


def fit(out,arm,name,seed,train,val,epochs,protocol):
    device=train.x.device
    cfg=C["net"][name]
    w=train.weights()
    key=f"{arm}_{name}_{seed}"
    work=out/key
    work.mkdir(exist_ok=True)
    if (work/"record.json").exists():
        record=read_json(work/"record.json")
        verify(work/"best.pt",record["weights"])
        verify(work/"validation.npz",record["validation"])
        verify(work/"epochs.csv",record["epochs_hash"])
        require(record["protocol"]==protocol and record["epochs"]==epochs,"resume mismatch")
        return record
    torch.manual_seed(seed)
    net=network(name,device)
    causal_check(net,name,train)
    opt=torch.optim.AdamW(net.parameters(),lr=cfg["learning_rate"],weight_decay=cfg["weight_decay"])
    last=work/"latest.pt"
    history=[]
    best=None
    if last.exists():
        state=torch.load(last,map_location="cpu",weights_only=True)
        require(state["protocol"]==protocol and state["key"]==key,"checkpoint mismatch")
        net.load_state_dict(state["model"])
        opt.load_state_dict(state["optimizer"])
        history,best=state["history"],state["best"]
        log(out,"resume",key=key,epochs=len(history))
    n=len(train.y)
    size=cfg["batch_size"]
    steps=(n+size-1)//size
    for epoch in range(len(history)+1,epochs+1):
        order_seed=seed*10000+epoch
        if name=="full":
            torch.manual_seed(order_seed)
        order=torch.randperm(n,generator=torch.Generator().manual_seed(order_seed)).to(device)
        if device.type=="cuda":
            torch.cuda.reset_peak_memory_stats()
            torch.cuda.synchronize()
        start=perf_counter()
        net.train()
        peak=torch.zeros((),device=device)
        totals={}
        updates=0
        for b in order.split(size):
            opt.zero_grad(set_to_none=True)
            parts=loss(net,name,train,b,w)
            parts["loss"].backward()
            grad=torch.nn.utils.clip_grad_norm_(net.parameters(),cfg["gradient_clip"],error_if_nonfinite=True)
            peak=torch.maximum(peak,grad)
            opt.step()
            updates+=1
            for key2,v in parts.items():
                totals[key2]=totals.get(key2,0)+v.detach()*len(b)
        if device.type=="cuda":
            torch.cuda.synchronize()
        elapsed=perf_counter()-start
        values={k:float(v)/n for k,v in totals.items()}
        require(updates==steps and np.isfinite(list(values.values())).all() and float(peak)>0,"training")
        scores,_=predict(net,val,name)
        aps=[]
        for j in range(3):
            use=val.data.y[:,j]>=0
            aps.append(float(average_precision_score(val.data.y[use,j],scores[use,j])))
        row=dict(arm=arm,model=name,seed=seed,epoch=epoch,windows=n,updates=updates,
            cumulative_updates=updates*epoch,**values,grad_max=float(peak),train_s=elapsed,
            validation_s=perf_counter()-start-elapsed,ap02=aps[0],ap05=aps[1],ap1=aps[2],**resources(device))
        history.append(row)
        if best is None or aps[-1]>best["ap"]:
            best=dict(epoch=epoch,ap=aps[-1],model={k:v.detach().cpu().clone() for k,v in net.state_dict().items()})
        save_checkpoint(last,dict(protocol=protocol,key=key,history=history,best=best,
                        optimizer=opt.state_dict(),model=net.state_dict()))
        log(out,"epoch",**row)
    net.load_state_dict(best["model"])
    causal_check(net,name,train)
    scores,states=predict(net,val,name,state=protocol["phase"]=="smoke")
    sel=select(val.data,scores)
    use=val.data.y[:,2]>=0
    require(abs(float(average_precision_score(val.data.y[use,2],scores[use,2]))-best["ap"])<1e-10,"reload")
    save_checkpoint(work/"best.pt",best["model"])
    np.savez_compressed(work/"validation.npz",scores=scores,**({"states":states} if states is not None else {}))
    write_csv(work/"epochs.csv",history)
    record=dict(arm=arm,model=name,seed=seed,protocol=protocol,windows=n,epochs=epochs,
        episodes=len(train.data.rows),validation_rows=len(val.y),counts=train.data.counts.tolist(),
        updates=sum(r["updates"] for r in history),best_epoch=best["epoch"],best_ap=best["ap"],
        best_updates=steps*best["epoch"],causal=True,weights=digest(work/"best.pt"),
        validation=digest(work/"validation.npz"),epochs_hash=digest(work/"epochs.csv"),**sel)
    write_json(work/"record.json",record)
    log(out,"selected",key=key,epoch=best["epoch"],ap=best["ap"],updates=record["updates"])
    return record


def main(phase):
    formal=phase=="formal"
    if phase!="smoke":
        require(torch.cuda.is_available(),"CUDA required, CPU fallback disabled")
    device=torch.device("cpu" if phase=="smoke" else "cuda:0")
    torch.set_num_threads(4)
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    pack=check_pack()
    out=ROOT/phase
    out.mkdir(exist_ok=True,parents=True)
    spec=dict(input=pack,code=code_id(),environment=environment(device))
    if formal:
        pilot=read_json(ROOT/"pilot/complete.json")
        require(pilot["spec"]==spec and len(pilot["records"])==4,"pilot required in same environment")
    protocol=dict(phase=phase,**spec)
    with filelock.FileLock(str(out/".lock"),timeout=0):
        snapshot(out,"protocol.json",protocol)
        log(out,"start",**protocol)
        val=TensorStore(Frames("A","validation",not formal),device)
        records=[]
        for arm in ("A","B"):
            train=TensorStore(Frames(arm,"train",not formal),device)
            for seed in (SEEDS if formal else SEEDS[:1]):
                for name in ("classifier","full"):
                    epochs=C["net"][name]["epochs"] if formal else (2 if phase=="smoke" else 1)
                    records.append(fit(out,arm,name,seed,train,val,epochs,protocol))
            del train
        write_json(out/"complete.json",dict(spec=spec,records=records,utc=utc()))
        log(out,"complete",runs=len(records))


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("phase",choices=("smoke","pilot","formal"))
    main(p.parse_args().phase)
