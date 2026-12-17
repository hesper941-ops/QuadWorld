"""Verify all validation decisions and checkpoint metadata before opening any test data."""
import numpy as np
from .data05e3 import ROOT,Frames,MODELS,SEEDS,require,read_json,write_csv,write_json,digest,verify,utc
from .freeze05e3 import checks
from .evaluate05e3 import validation_dir,pred,key
from .graded05e3 import replay,PLAN


def audit():
    require(not (ROOT/"holdout").exists(),"validation only")
    d=Frames("A","validation")
    ok=d.y[:,2]>=0
    ep,t,y=d.ep[ok],d.tick[ok],d.y[ok,2]
    mins=int((y==0).sum())/3000
    rows=[]
    for phase,models,arms in (("trees",["xgb"],"AB"),("formal",MODELS[1:],"AB"),("reference",MODELS,["T0"])):
        cal=checks(validation_dir(phase))
        for m in models:
            for a in arms:
                for s in SEEDS:
                    tag=key(a,m,s)
                    c=cal[tag]
                    scores,_=pred(phase,a,m,s)
                    local=scores
                    if phase=="formal":
                        with np.load(ROOT/"replay_formal"/tag/"pred.npz") as data:
                            local=data["scores"].astype(float)
                    for rule,p in zip(PLAN["policies"],c["alarm"]+[c["graded"]],strict=True):
                        def run(x):
                            js=np.asarray(replay(ep,t,x[ok,2],p["threshold"],p["k"],p.get("high")),int)
                            hits=len(np.unique(ep[js[y[js]==1]]))
                            false=int((y[js]==0).sum())
                            return hits,false,js
                        h,f,idx=run(scores)
                        u,v,j=run(local)
                        require(h==p["hits"] and f==p["false_alarms"] and f/mins<=.5,"budget")
                        rows.append(dict(arm=a,m=m,s=s,rule=rule,entry=p["threshold"],high=p.get("high"),
                            events=p["events"],hits=h,false=f,rate=f/mins,local_hits=u,local_false=v,
                            local_rate=v/mins,changed=len(np.setxor1d(idx,j)),max_abs=np.abs(scores-local).max()))
    require(len(rows)==108,"policy count")
    write_csv(ROOT/"budget_audit.csv",rows)
    info=dict(utc=utc(),policies=len(rows),max_rate=max(x["rate"] for x in rows),
              over_budget_on_cpu=sum(x["local_rate"]>.5 for x in rows),report=digest(ROOT/"budget_audit.csv"))
    write_json(ROOT/"budget_audit.json",info)
    print(info)


if __name__=="__main__":
    audit()
