"""Pilot diagnostics. Never recalibrate on occluded features or subset labels."""
from time import perf_counter
import numpy as np
import torch
from sklearn.metrics import average_precision_score
from .model05e4 import inputs,OUT,build,Batch,STEPS
from .data05e3 import read_json,write_csv,verify,require,utc


@torch.inference_mode()
def main():
    torch.set_num_threads(4)
    torch.set_num_interop_threads(1)
    d=inputs("validation",True)
    data=Batch(d,torch.device("cpu"))
    onset=np.array([r["onset"] for r in d.rows])[d.ep]
    delay=onset-20*d.tick
    lp=np.array([r["arm"]=="LP" and r["direction"]=="down" for r in d.rows])[d.ep]
    near=(delay>0)&(delay<=100)
    metrics=[]
    checks=[]
    for rec in read_json(OUT/"cpu/complete.json")["records"]:
        m=rec["model"]
        if m=="classifier":
            continue
        path=OUT/"cpu"/(m+".pt")
        verify(path,rec["weights"])
        model=build("fusion" if m=="fusion" else "short").eval()
        model.load_state_dict(torch.load(path,map_location="cpu",weights_only=True),strict=True)
        outputs=[]
        for b in torch.arange(len(d.y)).split(256):
            x=data.inputs(b)
            out=model(x)
            states=out.states
            current=x[:,-1,:30]
            def risk(s,c):
                return model.classify(out.context,s,c).sigmoid()
            # Keep long forecasts and historical context unchanged within each pair.
            anchor=current[:,None,:].expand(-1,3,-1)
            base=risk(torch.cat((anchor,states[:,3:]),1),current)
            no_early=risk(torch.cat((torch.zeros_like(anchor),states[:,3:]),1),current)
            early_only=risk(states,torch.zeros_like(current))
            outputs.append(tuple(v.numpy() for v in (out.logits.sigmoid(),base,no_early,early_only,states)))
        risk,base,no_early,early_only,forecast=[np.concatenate(v,axis=0) for v in zip(*outputs)]
        with np.load(OUT/"cpu"/(m+".npz")) as z:
            np.testing.assert_allclose(risk,z["scores"],rtol=1e-5,atol=2e-6)
        if m!="fusion":
            np.testing.assert_array_equal(risk,base)
            np.testing.assert_array_equal(risk,no_early)
            np.testing.assert_array_equal(risk,early_only)
        for label,probs in [("intact",risk),("zero_residual",base),("current_only",no_early),
                            ("early_only",early_only)]:
            row=dict(model=m,intervention=label,abs_mean=float(np.abs(probs-risk).mean()))
            for j,ms in enumerate((200,500,1000)):
                mask=d.y[:,j]>=0
                row["ap"+str(ms)]=average_precision_score(d.y[mask,j],probs[mask,j])
            checks.append(row)
        truth=data.x[data.indices,:30].numpy()
        hold=data.x[data.ends,:30].numpy()
        for name,part in [("all",np.ones(len(delay),bool)),("pre100",near),("lp_down_pre100",near&lp)]:
            for j,step in enumerate(STEPS):
                valid=data.valid6[:,j].numpy()&part
                for kind,mask in [("available",valid),("strict_pre",valid&(delay>step*20))]:
                    def err(pred):
                        if not mask.any():
                            return None
                        return np.sqrt(((truth[mask,j].astype(float)-pred[mask])**2).mean())
                    metrics.append(dict(model=m,group=name,mask=kind,ms=step*20,n=int(mask.sum()),
                        tracks=len(np.unique(d.ep[mask])),normalized_rmse=err(forecast[:,j]),hold=err(hold)))
        print(utc(),m,flush=True)
    write_csv(OUT/"occlusion.csv",checks)
    write_csv(OUT/"early_errors.csv",metrics)


if __name__=="__main__":
    main()
