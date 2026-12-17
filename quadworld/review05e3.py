"""Pair P and LP on joint failures. Separate pure post-impact alarms from mixed runs."""
import argparse
from collections import defaultdict, Counter
import numpy as np
from .data05e3 import (ROOT,V2,C,SEEDS,MODELS,Frames,read_json,write_json,write_csv,
                       digest,utc,require,verify,check_pack,sources,csv_rows)
from .freeze05e3 import checks,check_joint,verify_run
from .evaluate05e3 import pred,groups,key,validation_dir
from .infer05e3 import model_files


def summarize(phase):
    split="v2test" if phase=="joint" else "validation"
    if phase=="joint":
        check_joint()
    folder=ROOT/"results_v2test" if phase=="joint" else validation_dir(phase)
    dest=ROOT/("timing_"+phase)
    dest.mkdir(exist_ok=True)
    d=Frames("A",split)
    by=groups(d)
    sets={n:{d.rows[i]["id"] for i in ii} for n,ii in by.items()
          if n.startswith(("v2","common","v1_push"))}
    pairs=defaultdict(dict)
    for row in csv_rows(folder/"episodes.csv"):
        if int(row["impact_ms"])<0:
            continue
        idx=tuple(row[k] for k in ("arm","m","s","rule"))
        pairs[idx][row["id"]]=row
    alarms=defaultdict(Counter)
    for row in csv_rows(folder/"alerts.csv"):
        idx=tuple(row[k] for k in ("arm","m","s","rule"))
        if row["status"]=="false":
            alarms[idx,row["id"]][row["phase"]]+=1
    summary,matched,detail=[],[],[]
    for idx,records in pairs.items():
        a,m,s,rule=idx
        tag=dict(arm=a,m=m,s=s,rule=rule)
        for name,ids in sets.items():
            part=[records[i] for i in sorted(ids) if i in records]
            if not part:
                continue
            events=[r for r in part if int(r["event"])]
            hits=Counter(r["hit_phase"] for r in events)
            fp=sum((alarms[idx,r["id"]] for r in part),Counter())
            row=dict(**tag,subset=name,impacts=len(part),events=len(events),miss=hits[""])
            if events:
                row["median_response_ms"]=np.median([int(r["response_ms"]) for r in events])
                for field in ("feasible","feasible100","feasible200"):
                    row[field]=sum(int(r[field]) for r in events)
            for t in ("pre","mixed","post"):
                row[t+"_hits"]=hits[t]
                row[t+"_false"]=fp[t]
                for lead in (100,200):
                    row[t+"_early"+str(lead)]=sum(int(r["success"+str(lead)]) for r in events if r["hit_phase"]==t)
            require(sum(fp.values())==sum(int(r["false_alarms"]) for r in part),"phase")
            for r in events:
                if r["hit_phase"]=="post":
                    require(int(r["alarm_ms"])>=int(r["earliest_confirm_ms"]),"early")
            summary.append(row)
        both=defaultdict(dict)
        for i in sets.get("common_LP",set())|sets.get("common_P",set()):
            r=records[i]
            both[r["group"]][r["condition"]]=r
        for g in sorted(both):
            p,l=both[g]["P"],both[g]["LP"]
            require(p["impact_ms"]==l["impact_ms"] and p["direction"]==l["direction"],"match")
            item=dict(**tag,group=g,direction=l["direction"],LP_period=l["period"])
            for sub,r in (("P",p),("LP",l)):
                for field in ("response_ms","hit","hit_phase","success100","success200","lead_ms","false_alarms"):
                    item[sub+"_"+field]=r[field]
            detail.append(item)
        for direction in ["all","down","horizontal"]:
            for period in ["all","low","restored"]:
                sub=[pair for pair in both.values() if (direction=="all" or pair["LP"]["direction"]==direction)
                     and (period=="all" or pair["LP"]["period"]==period)]
                if not sub:
                    continue
                row=dict(**tag,direction=direction,LP_period=period,groups=len(sub))
                for condition in ("P","LP"):
                    for field in ("hit","success100","success200"):
                        row[condition+"_"+field]=np.mean([int(r[condition][field]) for r in sub])
                for i,j in ((1,1),(1,0),(0,1),(0,0)):
                    row[f"P{i}_LP{j}"]=sum((int(r["P"]["hit"]),int(r["LP"]["hit"]))==(i,j) for r in sub)
                matched.append(row)
    for fn,rows in (("timing",summary),("common",matched),("pairs",detail)):
        write_csv(dest/(fn+".csv"),rows)
    print(utc(),phase,len(summary),len(matched),len(detail))


def local_audit():
    sources()
    pack=check_pack()
    require(not (ROOT/"holdout").exists(),"holdout")
    try:
        check_joint()
    except ValueError as e:
        require(str(e)=="test locked until joint freeze","wrong gate")
    else:
        raise ValueError("expected a closed gate")
    for n in ("smoke","trees","reference"):
        checks(ROOT/("analysis_"+n))
    ref=V2.parent/"baseline"
    verify(ref/"validation/metrics.csv",read_json(ref/"results.json")["files"]["validation"]["metrics.csv"])
    old=csv_rows(ref/"validation/metrics.csv")
    x=csv_rows(ROOT/"analysis_reference/classification.csv")
    warn=csv_rows(ROOT/"analysis_reference/warning.csv")
    replay=[]
    for r in old:
        m,s,h=r["model"],r["seed"],r["horizon"]
        if r["subset"]!="all" or m not in MODELS:
            continue
        row=next(t for t in x if (t["m"],t["s"],t["horizon"],t["subset"])==(m,s,h,"v2"))
        error=abs(float(row["ap"])-float(r["ap"]))
        require(error<1e-5 and row["n"]==r["windows"],"T0 validation")
        test=dict(model=m,seed=s,horizon=h,v2_ap_old=r["ap"],v2_ap=row["ap"],difference=error)
        if h=="1.0":
            w=next(t for t in warn if (t["m"],t["s"],t["subset"],t["rule"])==(m,s,"v2","V1_k3"))
            for k in ["hits","events","false_alarms","success100","success200"]:
                require(w[k]==r[k],"legacy "+k)
                test[k]=r[k]
        replay.append(test)
    require(len(replay)==27,"T0 count")
    folder=ROOT/"review_trees"
    write_csv(folder/"T0_validation.csv",replay)
    trees=read_json(ROOT/"trees/complete.json")
    verify(ROOT/"trees/runs.csv",trees["records"])
    require(trees["runs"]==18 and trees["protocol"]["omp_threads"]==6,"threads")
    for arm in ("A","B"):
        for s in SEEDS:
            name=key(arm,"xgb",s)
            record=read_json(ROOT/"trees"/name/"record.json")
            verify_run("trees",name,record,trees,pack)
            for i,(f,h) in enumerate(model_files("xgb",s,arm)):
                verify(f,h)
                if arm=="A":
                    require(h==model_files("xgb",s,"T0")[i][1],"historical weights")
            if arm=="A":
                np.testing.assert_array_equal(pred("trees","A","xgb",s)[0],pred("reference","T0","xgb",s)[0])
    boot=ROOT/"boot_trees"
    proof=read_json(boot/"checks.json")
    verify(boot/"paired.csv",proof["deltas"])
    verify(boot/"draws.npz",proof["draws"])
    tab={}
    for f in ("classification","warning"):
        for r in csv_rows(ROOT/("analysis_trees/"+f+".csv")):
            if r.get("rule","k3")=="k3" and r.get("horizon","1.0")=="1.0":
                tab.setdefault((r["arm"],r["s"],r["subset"]),{}).update(r)
    count=0
    for row in csv_rows(boot/"paired.csv"):
        for arm in ("A","B"):
            if row["s"]!="mean" and row[arm]:
                require(abs(float(tab[arm,row["s"],row["subset"]][row["metric"]])-float(row[arm]))<1e-10,"paired")
                count+=1
    require(count>0 and proof["repeats"]==5000,"draws")
    data=Frames("A","validation")
    signs=Counter(r["direction"] for r in data.rows if r["version"]=="v2" and r["arm"]=="LP")
    info=dict(utc=utc(),holdout_locked=True,pack=pack,matched_A_weights=9,trees=18,
        identical_A_T0_scores=3*data.y.size,T0_AP_max_error=max(t["difference"] for t in replay),
        validation_V2_groups=signs,bootstrap_scalars=count)
    write_json(folder/"audit.json",info)
    print(info)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("phase",choices=["local","formal","joint","trees","reference"])
    phase=p.parse_args().phase
    if phase=="local":
        summarize("reference")
        summarize("trees")
        local_audit()
    else:
        summarize(phase)
