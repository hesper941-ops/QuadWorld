"""Investigate CPU-vs-CUDA validation drift before the joint freeze."""
import numpy as np
import torch
from sklearn.metrics import average_precision_score
from .data05e3 import ROOT,SEEDS,Frames,verify,digest,read_json,write_json,write_csv,require,check_pack,utc
from .graded05e3 import graded,select_graded
from .alarm05e3 import fire
from .net05e3 import network,TensorStore


@torch.inference_mode()
def audit():
    check_pack()
    torch.set_num_threads(2)
    d=Frames("A","validation")
    val=TensorStore(d,torch.device("cpu"))
    use=d.y[:,2]>=0
    ep,t=d.ep[use],d.tick[use]
    rows=[]
    detail=[]
    for arm in "AB":
        for s in SEEDS:
            key=f"{arm}_classifier_{s}"
            p=ROOT/"formal"/key
            q=ROOT/"replay_formal"/key
            a=read_json(p/"record.json")
            b=read_json(q/"inference.json")
            verify(p/"best.pt",a["weights"])
            verify(p/"validation.npz",a["validation"])
            verify(q/"pred.npz",b["sha256"])
            require([a["weights"]]==b["weights"],"weights")
            with np.load(p/"validation.npz") as z,np.load(q/"pred.npz") as u:
                x,y=z["scores"].astype(float),u["scores"].astype(float)
            error=np.abs(x-y)
            bad=error>1e-4+1e-4*np.abs(x)
            top=np.argsort(error.max(1))[-128:]
            ids=np.union1d(top,np.flatnonzero(bad.any(1)))
            net=network("classifier","cpu")
            net.load_state_dict(torch.load(p/"best.pt",map_location="cpu",weights_only=True))
            net.eval()
            data=val.inputs(torch.as_tensor(ids))
            with torch.backends.mkldnn.flags(enabled=False):
                native=net(data)[0].sigmoid().numpy()
            precise=net.double()(data.double())[0].sigmoid().numpy()
            for i,j in zip(*np.nonzero(bad)):
                k=int(np.searchsorted(ids,i))
                detail.append(dict(key=key,window=int(i),h=int(j),cuda=x[i,j],cpu=y[i,j],double=precise[k,j],
                                   native=native[k,j],absolute=error[i,j]))
            row=dict(key=key,gpu=a["validation"],cpu=b["sha256"],values=x.size,original_exceptions=int(bad.sum()),
                     abs_max=error.max(),abs_mean=error.mean(),fp64_windows=len(ids),
                     gpu_fp64_max=np.abs(x[ids]-precise).max(),cpu_fp64_max=np.abs(y[ids]-precise).max(),
                     native_fp64_max=np.abs(native-precise).max())
            for h,c in enumerate(a["class_thresholds"]):
                ok=d.y[:,h]>=0
                ap=lambda v:average_precision_score(d.y[ok,h],v[ok,h])
                row[f"ap_gap{h}"]=ap(y)-ap(x)
                row[f"changed_classes{h}"]=int(((y[ok,h]>=c)!=(x[ok,h]>=c)).sum())
            for policy in a["alarm"]+[select_graded(d,x)]:
                def triggers(z):
                    if "high" in policy:
                        return graded(ep,t,z[use,2],policy["threshold"],policy["high"])
                    return fire(ep,t,z[use,2],policy["threshold"],policy["k"])
                rule="graded" if "high" in policy else "k"+str(policy["k"])
                i,j=triggers(x),triggers(y)
                row[rule+"_different"]=len(np.setxor1d(i,j))
                row[rule+"_delta_hits"]=len(np.unique(ep[j][d.y[use,2][j]==1]))-policy["hits"]
                row[rule+"_delta_false"]=int((d.y[use,2][j]==0).sum())-policy["false_alarms"]
            rows.append(row)
            print(key,row["original_exceptions"],row["gpu_fp64_max"],row["cpu_fp64_max"],
                  [row[k] for k in row if k.endswith("_different")],flush=True)
    write_csv(ROOT/"precision_outliers.csv",detail)
    write_csv(ROOT/"precision.csv",rows)
    write_json(ROOT/"precision.json",dict(utc=utc(),report=digest(ROOT/"precision.csv"),
              detail=digest(ROOT/"precision_outliers.csv"),outliers=len(detail)))


if __name__=="__main__":
    audit()
