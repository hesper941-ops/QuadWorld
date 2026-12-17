"""CPU pilot only. Exercise four paired variants and save validation evidence."""
from time import perf_counter
import os
import numpy as np
import torch
from sklearn.metrics import average_precision_score
from .model05e4 import SPEC,OUT,CONF,build,compute,inputs,Batch,CFG,STEPS
from .data05e3 import utc,digest,read_json,write_json,write_csv,require
from .train03b import environment,resources,save_checkpoint


@torch.inference_mode()
def score(net,name,val,metrics=False):
    # For full, read out intermediate states from the exact same frozen weights.
    shadow=name=="full" and metrics
    if shadow:
        other=build("short")
        other.load_state_dict(net.state_dict(),strict=True)
        other.eval()
    net.eval()
    risks,states=[],[]
    for b in torch.arange(len(val.y)).split(256):
        x=val.inputs(b)
        out=net(x)
        risks.append(out[0].sigmoid())
        if metrics and name!="classifier":
            if shadow:
                extra=other(x)
                torch.testing.assert_close(extra.logits,out.logits,rtol=1e-5,atol=2e-6)
                torch.testing.assert_close(extra.states[:,3:],out.states,rtol=1e-5,atol=2e-6)
                out=extra
            states.append(out.states)
    risk=torch.cat(risks).numpy()
    require(np.isfinite(risk).all(),"finite")
    ap=[]
    for j in range(3):
        valid=val.data.y[:,j]>=0
        ap.append(float(average_precision_score(val.data.y[valid,j],risk[valid,j])))
    return ap,risk,torch.cat(states).numpy() if states else None


def run():
    torch.set_num_threads(4)
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    base=OUT/"cpu"
    base.mkdir(exist_ok=True,parents=True)
    require(not (base/"complete.json").exists(),"use a clean reproduction directory")
    cpu=torch.device("cpu")
    train=Batch(inputs("train",True),cpu)
    val=Batch(inputs("validation",True),cpu)
    w=train.weights()
    seed=SPEC["seeds"][0]
    results=[]
    history=[]
    errors=[]
    for name in SPEC["models"]:
        start=perf_counter()
        torch.manual_seed(seed)
        model=build(name)
        n_params=sum(t.numel() for t in model.parameters())
        optim=torch.optim.AdamW(model.parameters(),lr=CFG["learning_rate"],weight_decay=CFG["weight_decay"])
        best=-1.
        for epoch in range(1,SPEC["smoke_epochs"]+1):
            model.train()
            order_seed=seed*10000+epoch
            torch.manual_seed(order_seed)
            order=torch.randperm(len(train.y),generator=torch.Generator().manual_seed(order_seed))
            updates=0
            peak=0.
            totals={}
            tic=perf_counter()
            for b in order.split(CFG["batch_size"]):
                optim.zero_grad(set_to_none=True)
                parts=compute(model,name,train,b,w)
                parts["loss"].backward()
                grad=torch.nn.utils.clip_grad_norm_(model.parameters(),CFG["gradient_clip"],error_if_nonfinite=True)
                peak=max(peak,float(grad))
                optim.step()
                updates+=1
                for k,t in parts.items():
                    totals[k]=totals.get(k,0)+float(t.detach())*len(b)/len(order)
            elapsed=perf_counter()-tic
            require(np.isfinite(list(totals.values())).all() and peak>0,"stability")
            ap,risk,_=score(model,name,val)
            row=dict(model=name,epoch=epoch,updates=updates,windows=len(order),**totals,grad_max=peak,
                     train_s=elapsed,val_s=perf_counter()-tic-elapsed,ap02=ap[0],ap05=ap[1],ap1=ap[2],**resources(cpu))
            history.append(row)
            print(utc(),row,flush=True)
            write_csv(base/"epochs.csv",history)
            if ap[2]>best:
                best=ap[2]
                best_epoch=epoch
                save_checkpoint(base/(name+".pt"),model.state_dict())
                np.savez_compressed(base/(name+".npz"),scores=risk)
        net=build(name)
        net.load_state_dict(torch.load(base/(name+".pt"),weights_only=True,map_location="cpu"))
        ap,risk,forecast=score(net,name,val,True)
        with np.load(base/(name+".npz")) as z:
            np.testing.assert_array_equal(z["scores"],risk)
        require(ap[2]==best,"selected AP")
        if forecast is not None:
            d=val.data
            pred=forecast*d.scale[:30]+d.mean[:30]
            target=d.raw[val.indices.numpy(),:30]
            for j,step in enumerate(STEPS):
                keep=val.valid6[:,j].numpy()
                for field,l,u in (("gravity",0,3),("angular_velocity",3,6),("joint_position",6,18),("joint_velocity",18,30)):
                    truth=target[keep,j,l:u]
                    err=pred[keep,j,l:u].astype(float)-truth
                    persist=d.raw[d.ends[keep],l:u].astype(float)-truth
                    errors.append(dict(model=name,field=field,ms=step*20,n=int(keep.sum()),
                        mae=np.abs(err).mean(),rmse=np.sqrt(np.mean(err**2)),hold_rmse=np.sqrt(np.mean(persist**2))))
        results.append(dict(model=name,seed=seed,parameters=n_params,best_epoch=best_epoch,
            best_ap1=best,ap02=ap[0],ap05=ap[1],run_s=perf_counter()-start,
            train_tracks=len(train.data.rows),val_tracks=len(val.data.rows),train_windows=len(train.y),
            val_windows=len(val.y),weights=digest(base/(name+".pt")),scores=digest(base/(name+".npz"))))
        write_csv(base/"summary.csv",results)
        write_csv(base/"state_errors.csv",errors)
    write_json(base/"complete.json",dict(utc=utc(),environment=environment(cpu),config=digest(CONF),records=results,
               train_counts=train.data.counts.tolist(),validation_counts=val.data.counts.tolist(),
               train_ids=[r["id"] for r in train.data.rows],validation_ids=[r["id"] for r in val.data.rows]))
    print(utc(),"complete",len(results))


if __name__=="__main__":
    run()
