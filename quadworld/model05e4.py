"""Short-horizon objectives and residual risk path, without changing the frozen model."""
from pathlib import Path
import numpy as np
import torch
from torch import nn
from .data05e3 import C,Frames,ROOT,check_pack,read_json,require,verify
from .net05e3 import TensorStore,network,loss as original_loss
from .rssm04 import RSSM,Output,distribution,objective

CONF=Path("configs/stage05e4.json")
SPEC=read_json(CONF)
OUT=Path("outputs/stage05e4")
STEPS=tuple(SPEC["steps"])
CFG=C["net"]["full"]


def inputs(split,smoke=False):
    require(split in ("train","validation"),"05E.4 restricted to B train/validation")
    require(check_pack()==SPEC["pack"],"data changed")
    verify(ROOT/"joint.json",SPEC["source_seal"])
    return Frames("B",split,smoke)


def six_indices(d):
    require(STEPS==(1,3,5,10,25,50),"step convention")
    positions=d.ends[:,None]+np.array(STEPS)
    stop=np.array([r["stop"] for r in d.rows])[d.ep,None]
    last_ms=np.array([r["last_ms"] for r in d.rows])[d.ep,None]
    valid=(positions<stop)&((d.tick[:,None]+STEPS)*20<=last_ms)
    safe=np.where(valid,positions,d.ends[:,None])
    np.testing.assert_array_equal(valid[:,3:],d.valid)
    np.testing.assert_array_equal(safe[:,3:],d.future)
    require((safe<stop).all() and np.all(np.diff(valid.astype(int),axis=1)<=0),"trajectory boundary")
    return safe,valid


class Batch(TensorStore):
    def __init__(self,d,device):
        super().__init__(d,device)
        ix,mask=six_indices(d)
        self.indices=torch.as_tensor(ix,device=device)
        self.valid6=torch.as_tensor(mask,device=device)

    def targets6(self,b):
        return self.x[self.indices[b],:30],self.valid6[b]


class ShortRSSM(RSSM):
    def __init__(self,fuse):
        super().__init__(CFG,"full")
        self.fuse=fuse
        if fuse:
            h=CFG["hidden"]
            self.gate=nn.Linear(h+CFG["latent"],3)
            self.delta=nn.Linear(30,h,bias=False)
            # Exactly the same risk function as the original at initialization.
            nn.init.zeros_(self.delta.weight)

    def classify(self,context,states,current):
        base=self.risk[0](torch.cat((context,states[:,3:].flatten(1)),-1))
        if self.fuse:
            weights=self.gate(context).softmax(-1)
            diff=states[:,:3]-current[:,None,:]
            base=base+self.delta((diff*weights[...,None]).sum(1))
        return self.risk[2](self.risk[1](base))

    def forward(self,x):
        if x.ndim!=3 or x.shape[1:]!=(25,45):
            raise ValueError("expected [B,25,45]")
        h=x.new_zeros(len(x),CFG["hidden"])
        z=x.new_zeros(len(x),CFG["latent"])
        eps=x.new_empty(75,*z.shape).normal_() if self.training else None
        hist,post=[],[]
        for t,e in enumerate(self.embed(x).unbind(1)):
            h=self.cell(torch.cat((z,x[:,t,42:]),-1),h)
            q=self.posterior(torch.cat((h,e),-1))
            mu,std=distribution(q)
            z=mu if eps is None else mu+std*eps[t]
            hist.append(torch.cat((h,z),-1))
            post.append(q)
        history=torch.stack(hist,1)
        pm,ps=distribution(self.prior(history[:,:,:h.size(1)]))
        qm,qs=distribution(torch.stack(post,1))
        kl=((ps.log()-qs.log())+0.5*((qs/ps).square()+((qm-pm)/ps).square()-1)).mean()
        context=hist[-1]
        future=[]
        for step in range(1,51):
            h=self.cell(torch.cat((z,x[:,-1,42:]),-1),h)
            mu,std=distribution(self.prior(h))
            z=mu if eps is None else mu+std*eps[24+step]
            if step in STEPS:
                future.append(torch.cat((h,z),-1))
        states=self.decode(torch.stack(future,1))
        logits=self.classify(context,states,x[:,-1,:30])
        return Output(logits,states,self.decode(history),kl,context)


def build(name,device="cpu"):
    require(name in SPEC["models"],"variant")
    if name in ("classifier","full"):
        return network(name,device)
    return ShortRSSM(name=="fusion").to(device)


def losses(out,x,y,target,valid,w,coefficient):
    # Preserve the entire previous objective, including its denominator.
    prior=objective(out._replace(states=out.states[:,3:]),x,y,target[:,3:],valid[:,3:],w,CFG,"full")
    keep=valid[:,:3]
    truth=target[:,:3].masked_fill(~keep[...,None],0)
    residual=(out.states[:,:3]-truth).masked_fill(~keep[...,None],0)
    short=residual.square().mean(-1).sum()/keep.sum().clamp_min(1)
    return dict(prior,short=short,loss=prior["loss"]+coefficient*short)


def compute(net,name,data,b,w):
    if name in ("classifier","full"):
        return original_loss(net,name,data,b,w)
    x=data.inputs(b)
    return losses(net(x),x,data.y[b],*data.targets6(b),w,SPEC["short_weight"])
