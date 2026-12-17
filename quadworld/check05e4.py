"""Paired functional tests on B data and single-window CPU timing."""
from time import perf_counter_ns
import numpy as np
import torch
from .model05e4 import SPEC,OUT,build,Batch,inputs,losses,compute,CFG
from .data05e3 import write_json,write_csv,read_json,require,utc,verify
from .alarm05e4 import combine,calibrate
from .graded05e3 import replay,graded


def main():
    torch.set_num_threads(4)
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    torch.manual_seed(SPEC["seeds"][0])
    cpu=torch.device("cpu")
    d=inputs("train",True)
    train=Batch(d,cpu)
    w=train.weights()
    indices=np.concatenate([np.arange(32),np.flatnonzero(~d.valid[:,0])[:32]])
    b=torch.tensor(indices)
    x=train.inputs(b)
    y=train.y[b]
    target,mask=train.targets6(b)
    require(mask.any() and (~mask).any(),"mixed batch")
    ref=build("full").eval()
    short=build("short").eval()
    short.load_state_dict(ref.state_dict())
    fuse=build("fusion").eval()
    fuse.load_state_dict(ref.state_dict(),strict=False)
    report={}
    for training in (False,True):
        torch.manual_seed(2027)
        baseline=ref.train(training)(x)
        for m in [short,fuse]:
            torch.manual_seed(2027)
            pred=m.train(training)(x)
            for a,z in [(baseline.logits,pred.logits),(baseline.states,pred.states[:,3:]),
                        (baseline.kl,pred.kl),(baseline.reconstruction,pred.reconstruction)]:
                torch.testing.assert_close(a,z,rtol=1e-5,atol=2e-6)
    ref.eval()
    report["old_path_and_zero_init"]="matched in train and eval"
    for m in (short,fuse):
        m.eval()
        o=m(x)
        def objective(t,keep):
            return losses(o,x,y,t,keep,w,SPEC["short_weight"])
        first=objective(target,mask)
        changed=objective(target.masked_fill(~mask[...,None],float("nan")),mask)
        torch.testing.assert_close(first["loss"],changed["loss"],rtol=0,atol=0)
        empty=objective(torch.full_like(target,float("nan")),torch.zeros_like(mask))
        require(empty["short"].item()==empty["forecast"].item()==0 and torch.isfinite(empty["loss"]),"missing")
        torch.testing.assert_close(empty["bce"],first["bce"])
        g=torch.autograd.grad(first["short"],o.states,retain_graph=True)[0]
        require((g[~mask]==0).all() and (g[:,3:]==0).all() and (g[:,:3].abs().sum((0,2))>0).all(),"short gradients")
        old_loss=compute(ref,"full",train,b,w)["loss"]
        torch.testing.assert_close(first["loss"]-SPEC["short_weight"]*first["short"],old_loss)
        first["loss"].backward()
        for part in [m.cell,m.prior,m.posterior,m.decode,m.risk]:
            require(all(p.grad is not None and torch.isfinite(p.grad).all() for p in part.parameters()) and
                    any(p.grad.abs().sum()>0 for p in part.parameters()),"gradient")
    report["masks_nan_all_missing_and_backward"]=True
    torch.optim.AdamW(fuse.parameters(),lr=.001).step()
    for name,m in [("short",short),("fusion",fuse)]:
        out=m(x)
        states=out.states.detach().requires_grad_()
        z=m.classify(out.context.detach(),states,x[:,-1,:30])
        grad=torch.autograd.grad(z.square().sum(),states,retain_graph=True)[0].abs().sum((0,2))
        require((grad[3:]>0).all() and ((grad[:3]>0).all() if m.fuse else (grad[:3]==0).all()),"direct path")
        if m.fuse:
            gate=torch.autograd.grad(z.square().sum(),m.gate.weight)[0]
            require(gate.abs().sum()>0 and torch.isfinite(gate).all(),"gate")
        report[name+"_risk_gradient"]=grad.tolist()
        for i in [0,150,420,990]:
            end=int(d.ends[i])
            old=train.x[end+1:end+51].clone()
            a=m(train.inputs(slice(i,i+1)))
            train.x[end+1:end+51]=float("nan")
            c=m(train.inputs(slice(i,i+1)))
            train.x[end+1:end+51]=old
            torch.testing.assert_close(a.logits,c.logits,atol=0,rtol=0)
            torch.testing.assert_close(a.states,c.states,atol=0,rtol=0)
    report["future_poison_checks"]=8
    try:
        calibrate(d,np.zeros_like(d.y))
    except ValueError as exc:
        require(str(exc)=="no holdout calibration","reject non-validation")
    else:
        raise RuntimeError("selection guard")
    scores=np.random.default_rng(2027).random((100,3))
    for mode in SPEC["alarm_scores"]:
        prefix=combine(scores[:48],mode)
        np.testing.assert_array_equal(prefix,combine(scores,mode)[:48])
        ep=np.zeros(100,int)
        idx=graded(ep,np.arange(100),combine(scores,mode),.55,.78)
        np.testing.assert_array_equal(idx[idx<48],replay(ep[:48],np.arange(48),prefix,.55,2,.78))
    report["alarm_prefix_and_calibration_guard"]=True
    write_json(OUT/"checks.json",dict(utc=utc(),**report))
    print(report,flush=True)


@torch.inference_mode()
def latency(destination=OUT):
    destination.mkdir(parents=True,exist_ok=True)
    folder=OUT/"cpu"
    records=read_json(folder/"complete.json")["records"]
    d=inputs("validation",True)
    anchors=np.random.default_rng(2027).choice(d.ends,288,replace=False)
    rows=[]
    raw=[]
    for rec in records:
        name=rec["model"]
        net=build(name).eval()
        path=folder/(name+".pt")
        verify(path,rec["weights"])
        net.load_state_dict(torch.load(path,map_location="cpu",weights_only=True))
        times=[]
        for i,end in enumerate(anchors):
            tic=perf_counter_ns()
            x=torch.from_numpy(((d.raw[end-24:end+1]-d.mean)/d.scale)[None])
            score=net(x)[0].sigmoid()[0].tolist()
            blend=sum(score)/3
            ms=(perf_counter_ns()-tic)/1e6
            if i>=32:
                times.append(ms)
                raw.append(dict(model=name,index=i-32,end=end,ms=ms))
            require(0<=blend<=1,"blend")
        rows.append(dict(model=name,n=len(times),median_ms=np.median(times),p95_ms=np.quantile(times,.95),
                         peak_ms=max(times),over20=int(np.sum(np.array(times)>20))))
    write_csv(destination/"latency_samples.csv",raw)
    write_csv(destination/"latency.csv",rows)
    print(utc(),torch.get_num_threads(),rows)


if __name__=="__main__":
    import argparse
    parser=argparse.ArgumentParser()
    parser.add_argument("--repeat-latency",action="store_true")
    if parser.parse_args().repeat_latency:
        torch.set_num_interop_threads(1)
        torch.use_deterministic_algorithms(True)
        for n in (1,4):
            torch.set_num_threads(n)
            latency(OUT/f"repeat_{n}")
    else:
        main()
        latency()
