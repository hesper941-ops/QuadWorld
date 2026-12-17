"""Paired uncertainty for all alert policies. Reuse the primary AP bootstrap draws."""
from collections import defaultdict
import numpy as np
from threadpoolctl import threadpool_limits
from .data05e3 import ROOT,Frames,SEEDS,MODELS,write_csv,read_json,require,csv_rows
from .bootstrap05e3 import resamples
from .evaluate05e3 import groups
from .graded05e3 import PLAN
from .freeze05e3 import check_joint


def pairs():
    check_joint()
    d=Frames("A","v2test")
    ix,w,keys=resamples(d)
    out=ROOT/"boot_joint"
    with np.load(out/"draws.npz") as z:
        np.testing.assert_array_equal(z["weights"],w[1:])
        np.testing.assert_array_equal(z["groups"],keys)
    by=groups(d)
    lookup={r["id"]:i for i,r in enumerate(d.rows)}
    grouped=defaultdict(dict)
    folder=ROOT/"results_v2test"
    for r in csv_rows(folder/"episodes.csv"):
        if r["rule"] not in PLAN["policies"] or r["arm"]=="T0":
            continue
        grouped[r["m"],r["arm"],r["rule"],int(r["s"])][lookup[r["id"]]]=r
    points={(r["m"],r["arm"],r["rule"],int(r["s"]),r["subset"]):r for r in csv_rows(folder/"warning.csv")}
    rows=[]
    for sub in ["v2","v2_LP","v2_P","v2_LP_down","v2_LP_horizontal","common_P","common_LP"]:
        if sub not in by:
            continue
        ids=by[sub]
        block=ix[ids]
        fields=["event","hit","success100","success200","false_alarms","negative_steps"]
        metrics=["event_recall","success100","success200","fa_per_min"]
        for m in MODELS:
            values={}
            for arm in "AB":
                for rule in PLAN["policies"]:
                    stack=[]
                    for seed in SEEDS:
                        k=m,arm,rule,seed
                        require(len(grouped[k])==200,"complete blocks")
                        tab=np.zeros((50,len(fields)))
                        np.add.at(tab,block,[[int(grouped[k][i][field]) for field in fields] for i in ids])
                        n=w@tab
                        den=n[:,[0,0,0,5]]
                        with np.errstate(divide="ignore",invalid="ignore"):
                            ratios=n[:,1:5]*[1,1,1,3000]/den
                        for j,f in enumerate(metrics):
                            expected=points[k+(sub,)][f]
                            require((not expected and not np.isfinite(ratios[0,j])) or
                                    (expected and abs(float(expected)-ratios[0,j])<1e-10),"point estimate")
                        stack.append(ratios)
                    values[arm,rule]=np.stack(stack)
            def compare(lhs,rhs):
                delta=values[lhs]-values[rhs]
                for seed,v in list(zip(SEEDS,delta))+[("mean",delta.mean(0))]:
                    for j,f in enumerate(metrics):
                        a=v[1:,j]
                        ok=a[np.isfinite(a)]
                        ci=np.quantile(ok,[.025,.975]) if len(ok) else [None,None]
                        rows.append(dict(subset=sub,m=m,s=seed,metric=f,left="_".join(lhs),right="_".join(rhs),
                            delta=v[0,j] if np.isfinite(v[0,j]) else None,low=ci[0],high=ci[1],valid=len(ok),draws=5000))
            for rule in PLAN["policies"]:
                compare(("B",rule),("A",rule))
                if rule!="k3":
                    for arm in "AB":
                        compare((arm,rule),(arm,"k3"))
    write_csv(out/"policy_differences.csv",rows)
    print(len(rows),"contrasts, 5000 paired draws")


if __name__=="__main__":
    with threadpool_limits(limits=1,user_api="blas"):
        pairs()
