"""Regenerate all classification metrics from compact stage 05 arrays and the frozen cuts."""
from pathlib import Path
import numpy as np

from .alarm05 import A,B,C,OUT,DATA,SEAL,H,MODELS,SEEDS,csv_rows,digest,read_json,verify,require,utc
from .evaluate05 import measures


def main():
    receipt=read_json(OUT/"evaluated.json")
    verify(SEAL,receipt["freeze"])
    for f,sha in receipt["sha256"].items():
        verify(OUT/f,sha)
    thresholds={(r["model"],r["seed"],r["horizon_index"]):r["threshold"] for r in read_json(A/"frozen.json")["main"]}
    for root in (B,C):
        for r in read_json(root/"frozen.json")["models"]:
            for j,cut in enumerate(r.get("thresholds",[])):
                thresholds[r["model"],r["seed"],j]=cut
    groups=csv_rows(OUT/"classification.csv")
    actual={(r["split"],r["model"],int(r["seed"]),float(r["horizon_s"])):r for r in groups}
    require(len(actual)==len(groups)==189 and len(thresholds)==63,"missing rows")
    with np.load(DATA/"targets.npz") as z:
        y=z["label"]
        offsets=z["episode_offsets"]
        eligible=z["history_eligible"] & z["label_valid"].any(axis=1)
    datasets=csv_rows(DATA/"splits.csv")
    for sp in ("validation","test","unknown"):
        with np.load(OUT/(sp+"_windows.npz")) as z:
            ep=z["episode_index"]
            ticks=z["control_frame"]
            loc=offsets[ep]+ticks
            indices=[i for i,r in enumerate(datasets) if r["split"]==sp]
            require(set(ep)==set(indices) and np.all(ticks>=24) and np.all(loc<offsets[ep+1]),"window ID")
            expected=np.concatenate([offsets[i]+np.flatnonzero(eligible[offsets[i]:offsets[i+1]]) for i in indices])
            np.testing.assert_array_equal(loc,expected)
            Y=z['labels']
            np.testing.assert_array_equal(Y,y[loc])
            for m in MODELS:
                for seed in SEEDS:
                    scores=z[f"{m}_{seed}"]
                    np.testing.assert_array_equal(np.isnan(scores),Y<0)
                    for j,h in enumerate(H):
                        valid=Y[:,j]>=0
                        ref=actual[sp,m,seed,h]
                        cut=thresholds[m,seed,j]
                        require(float(ref['threshold'])==cut,"classification cut")
                        metrics=measures(Y[valid,j],scores[valid,j],cut)
                        for k,v in metrics.items():
                            if v is None:
                                require(ref[k]=="",k)
                            else:
                                np.testing.assert_allclose(v,float(ref[k]),atol=1e-12,rtol=0)
        print(utc(),sp,len(loc),"windows checked",flush=True)
    print(len(groups),"metrics rows and all frozen classification thresholds checked")


if __name__=="__main__":
    main()
