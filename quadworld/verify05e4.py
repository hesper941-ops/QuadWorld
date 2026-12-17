"""Exercise the production fit loop with small batches and a real reload."""
from pathlib import Path
from tempfile import TemporaryDirectory
import numpy as np
import torch
from .train05e4 import setup,fit,load_batches,causal
from .current05e4 import BASE,make,P
from .model05e4 import compute,losses,CFG
from .data05e3 import write_json,require,utc


def shrink(b):
    y=b.data.y
    ix=np.unique(np.r_[np.arange(256),*[np.flatnonzero(y[:,j]==1)[:16] for j in range(3)]])
    for field in ("ends","indices","valid6","y"):
        setattr(b,field,getattr(b,field)[ix])
    b.data.y=y[ix]


def main():
    dev,spec=setup(True)
    train,val=load_batches(dev,True)
    torch.manual_seed(2027)
    m=make("current").eval()
    torch.manual_seed(2027)
    ref=make("fusion").eval()
    torch.testing.assert_close(m.state_dict(),ref.state_dict(),atol=0,rtol=0)
    size=sum(p.numel() for p in m.parameters())
    require(size==81652,"M3 parity")
    causal(m,train)
    idx=torch.tensor(np.r_[np.arange(32),np.flatnonzero(~train.data.valid[:,0])[:32]])
    x=train.inputs(idx)
    o=m(x)
    torch.testing.assert_close(o.logits,ref(x).logits,atol=0,rtol=0)
    w=train.weights()
    target,mask=train.targets6(idx)
    clean=compute(m,"current",train,idx,w)
    dirty=losses(o,x,train.y[idx],target.masked_fill(~mask[...,None],float("nan")),mask,w,P["short_weight"])
    torch.testing.assert_close(clean,dirty)
    clean["loss"].backward()
    require(m.delta.weight.grad.norm()>0,"projection")
    torch.optim.AdamW(m.parameters(),lr=CFG["learning_rate"]).step()
    states=o.states.detach().requires_grad_()
    now=x[:,-1,:30].detach().requires_grad_()
    z=m.classify(o.context.detach(),states,now)
    altered=states.detach().clone()
    altered[:,:3]=float("nan")
    torch.testing.assert_close(z,m.classify(o.context.detach(),altered,now),atol=0,rtol=0)
    gs,gx,gg=torch.autograd.grad(z.square().sum(),[states,now,m.gate.weight])
    require(gs[:,:3].abs().sum()==0 and gs[:,3:].abs().sum()>0 and
            torch.all(gx.abs().sum(0)>0) and torch.all(gg.abs().sum(1)>0),"branch dependence")
    shrink(train)
    shrink(val)
    protocol=dict(spec=spec,epochs=2,phase="resume_test")
    checks=[]
    BASE.mkdir(exist_ok=True,parents=True)
    with TemporaryDirectory(dir=BASE) as temp:
        a,b=Path(temp)/"direct",Path(temp)/"restart"
        a.mkdir()
        b.mkdir()
        for name in P["train"]:
            def run(path,stop=None):
                return fit(path,name,2027,train,val,protocol,stop)
            direct=run(a)
            require(run(b,1) is None,"pause")
            resume=run(b)
            require(resume==run(b) and resume["ap"]==direct["ap"],"skip")
            def last(path):
                return torch.load(path/direct["key"]/"latest.pt",weights_only=True,map_location="cpu")
            v,u=last(a),last(b)
            for k in ("model","optimizer","best"):
                torch.testing.assert_close(v[k],u[k],atol=0,rtol=0)
            for i,j in zip(v["history"],u["history"]):
                for k in ("loss","bce","forecast","short","ap1","grad_max"):
                    require(i[k]==j[k],"metrics")
            with np.load(a/direct["key"]/"validation.npz") as s,np.load(b/direct["key"]/"validation.npz") as r:
                np.testing.assert_array_equal(s["scores"],r["scores"])
            checks.append(name)
    write_json(BASE/"verified.json",dict(utc=utc(),parameters=size,identical_initialization=True,
          early_direct_gradient=float(gs[:,:3].abs().sum()),current_gradient=float(gx.abs().sum()),
          gate_gradient=gg.abs().sum(1).tolist(),future_poison=True,invalid_nan=True,
          exact_resume=checks,epochs=2,train_probe=len(train.y),val_probe=len(val.y),spec=spec))
    print("PASS",checks)


if __name__=="__main__":
    main()
