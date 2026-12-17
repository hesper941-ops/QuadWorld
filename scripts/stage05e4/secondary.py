"""Exploratory paired AP checks. Reuse the exact primary draws and fixed predictions."""
import numpy as np
from threadpoolctl import threadpool_limits
from quadworld.protocol05e4 import TEST as T,SEAL,frozen,PLAN,NAMES
from quadworld.alarm05 import read_json,require,digest,write_csv
from quadworld.bootstrap05e3 import ap_replicates

frozen()
require(read_json(T/"done.json")["seal"]==digest(SEAL),"sealed")
R=T/"results"
with np.load(R/"draws.npz") as z:
    codes={g:i for i,g in enumerate(z["groups"])}
    w=np.vstack((np.ones((1,200),np.float32),z["weights"]))
rows=read_json(T/"index.json")
with np.load(T/"frames.npz") as z:
    y=z["y"]
    ep=np.searchsorted([r["start"] for r in rows],z["ends"],side="right")-1
g=np.array([codes[r["group"]] for r in rows])[ep]
result=[]
with threadpool_limits(1):
    for j,h in enumerate((200,500)):
        use=y[:,j]>=0
        a={}
        for i,m in enumerate(NAMES):
            sims=[]
            for s in PLAN["seeds"]:
                x=np.load(T/f"{m}_{s}/scores.npy")
                sims.append(ap_replicates(x[use,j],y[use,j],g[use],w))
            a[m]=np.array(sims)
            for b in NAMES[:i]:
                gap=a[m]-a[b]
                mean=gap.mean(0)
                result.append(dict(ms=h,a=m,b=b,delta=mean[0],lo=np.quantile(mean[1:],.025),
                          hi=np.quantile(mean[1:],.975),wins=int((gap[:,0]>0).sum())))
            print(h,m,flush=True)
write_csv(R/"secondary_ap.csv",result)
