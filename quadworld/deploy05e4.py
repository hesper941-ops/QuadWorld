"""Timed replay at the original 50 Hz clock and fixed-threshold feature interventions."""
import argparse
from pathlib import Path
import numpy as np
import torch
from sklearn.metrics import average_precision_score
from .protocol05e4 import DEST,PLAN,NAMES,frozen,SEAL
from .alarm05 import write_csv,read_json,require,digest,verify,utc,csv_rows
from .response05e4 import event_rows,metrics,schedule,adjusted
from .timing05e4 import benchmark
from .alarm05e4 import combine
from .infer05e4 import data
from .model05e4 import Batch
from .current05e4 import make


@torch.inference_mode()
def mask_test(d,models):
    store=Batch(d,torch.device("cpu"))
    rows=[]
    for m in ("fusion","current"):
        for s in PLAN["seeds"]:
            key=f"{m}_{s}"
            info=models[key]
            net=make(m).eval()
            net.load_state_dict(torch.load(info["path"],weights_only=True,map_location="cpu"))
            output={}
            for b in torch.arange(len(d.y)).split(256):
                x=store.inputs(b)
                o=net(x)
                now=x[:,-1,:30]
                pred=o.states
                def risk(early,current):
                    return net.classify(o.context,torch.cat((early,pred[:,3:]),1),current).sigmoid()
                zero=torch.zeros_like(now)
                e=torch.zeros_like(pred[:,:3])
                interventions={"intact":o.logits.sigmoid(),"off":risk(e,zero)}
                if m=="fusion":
                    interventions.update(current_only=risk(e,now),early_only=risk(pred[:,:3],zero))
                for label,a in interventions.items():
                    output.setdefault(label,[]).append(a.numpy())
            prior=np.load(DEST/"independent"/key/"scores.npy")
            for label,batches in output.items():
                score=np.concatenate(batches)
                if label=="intact":
                    np.testing.assert_allclose(score,prior,rtol=1e-5,atol=2e-6)
                rec,_=event_rows(d,score,"one",info["alarm"]["one"]["k3"])
                val=metrics(rec)
                for j,ms in enumerate((200,500,1000)):
                    ix=d.y[:,j]>=0
                    val["ap"+str(ms)]=average_precision_score(d.y[ix,j],score[ix,j])
                rows.append(dict(model=m,seed=s,intervention=label,abs_change=np.abs(score-prior).mean(),**val))
            print(utc(),key,flush=True)
    write_csv(DEST/"occlusion.csv",rows)


def main(mode):
    torch.set_num_threads(1 if mode=="timing" else 2)
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    j=frozen()["models"]
    d=data("independent")
    done=read_json(DEST/"independent/done.json")
    require(done["seal"]==digest(SEAL),"test")
    for run in done["runs"]:
        verify(DEST/"independent"/run["key"]/"scores.npy",run["files"]["scores.npy"])
    if mode=="mask":
        mask_test(d,j)
        return
    folder=DEST/"timing"
    folder.mkdir(exist_ok=True)
    for s in PLAN["seeds"]:
        child=folder/str(s)
        child.mkdir(exist_ok=True)
        benchmark(d,{m:j[f"{m}_{s}"]["path"] for m in NAMES},torch.device("cpu"),child)
    rows=[]
    for s in PLAN["seeds"]:
        raw=csv_rows(folder/str(s)/"times.csv")
        for m in NAMES:
            key=f"{m}_{s}"
            trace=[float(t["ms"]) for t in raw if t["model"]==m]
            schedules={label:schedule(d.ep,d.tick,values,busy) for label,values,busy in
                       [("ideal",[0],False),("delay",trace,False),("busy",trace,True),("busy25",[25],True)]}
            scores=np.load(DEST/"independent"/key/"scores.npy").astype(float)
            for score,policies in j[key]["alarm"].items():
                x=combine(scores,score)
                for rule,p in policies.items():
                    for scenario,sch in schedules.items():
                        r=adjusted(d,x,p,*sch)
                        if scenario=="ideal":
                            v=metrics(event_rows(d,scores,score,p)[0])
                            for field in ("hits","false_alarms","success50","success100","success200"):
                                require(r[field]==v[field],"replay")
                        rows.append(dict(model=m,seed=s,mode=score,rule=rule,scenario=scenario,**r))
    write_csv(folder/"replay.csv",rows)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("mode",choices=["timing","mask"])
    main(parser.parse_args().mode)
