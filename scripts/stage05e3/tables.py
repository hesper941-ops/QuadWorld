"""Assemble tables and figures from frozen results only. Run with python -m scripts.stage05e3.tables."""
import csv
from collections import defaultdict
from pathlib import Path
import numpy as np
from quadworld.data05e3 import ROOT,SEEDS,MODELS,csv_rows,write_csv,read_json,digest,verify,require,utc,write_json
from quadworld.freeze05e3 import check_joint
from quadworld.graded05e3 import PLAN
from quadworld.summary05 import stats

D=ROOT/"delivery"
D.mkdir(exist_ok=True)
SPLITS=("test","unknown","v2test")
RULES=PLAN["policies"]
METRICS=["ap","precision","recall","f1","event_recall","success100","success200",
         "fa_per_min","median_ms","post_delay_ms","first_after_ms","post_n","after_n","pre_hits","mixed_hits",
         "single_hits","post_hits","hits","false_alarms"]
MODELN={"xgb":"XGBoost","classifier":"LSTM","full":"RSSM","hold":"保持当前状态"}
NAMES={"k1":"单帧","k2":"两帧","k3":"三帧","graded":"分级","V1_k3":"原阈值"}
SPLITN={"test":"V1 常规","unknown":"V1 历史组合","v2test":"V2 匹配组","validation":"合并验证"}


def numeric(r):
    result={}
    for k,v in r.items():
        if v in ("",None):
            result[k]=None
        else:
            try:
                result[k]=float(v)
            except ValueError:
                result[k]=v
    return result


def train():
    runs=[]
    hist=[]
    for phase in ("pilot","formal"):
        for rec in read_json(ROOT/phase/"complete.json")["records"]:
            tag={k:rec[k] for k in ("arm","model","seed","episodes","windows","epochs","updates",
                                    "best_epoch","best_updates","best_ap","weights")}
            p=ROOT/phase/"{arm}_{model}_{seed}".format(**tag)
            verify(p/"best.pt",rec["weights"])
            verify(p/"epochs.csv",rec["epochs_hash"])
            rows=[numeric(t) for t in csv_rows(p/"epochs.csv")]
            total=lambda k:sum(t[k] for t in rows)
            peak=lambda k:max(t[k] for t in rows)/2**20
            runs.append(dict(phase=phase,**tag,train_s=total("train_s"),validation_s=total("validation_s"),
                        train_windows_s=total("windows")/total("train_s"),peak_alloc_mib=peak("cuda_peak_allocated_bytes"),
                        peak_reserved_mib=peak("cuda_peak_reserved_bytes"),host_peak_mib=peak("process_peak_rss_bytes"),
                        first_loss=rows[0]["loss"],last_loss=rows[-1]["loss"]))
            hist.extend(dict(phase=phase,**r) for r in rows)
    write_csv(D/"resources.csv",runs)
    write_csv(D/"epochs.csv",hist)
    latency=[]
    with np.load(ROOT/"latency/ms.npz") as z:
        for m in MODELS:
            a=np.concatenate([v for k,v in z.items() if "_"+m+"_" in k])
            latency.append(dict(m=m,n=len(a),median_ms=np.median(a),p95_ms=np.quantile(a,.95),
                max_ms=a.max(),over_20ms=int((a>20).sum())))
    write_csv(D/"latency.csv",latency)
    return hist


def gather(f,split,rows):
    proof=read_json(f/"verified.json")
    for name,h in proof["hashes"].items():
        verify(f/name,h)
    classes={(r["arm"],r["m"],r["s"],r["subset"]):numeric(r) for r in csv_rows(f/"classification.csv")
             if r["horizon"]=="1.0"}
    for r in csv_rows(f/"warning.csv"):
        c=classes[r["arm"],r["m"],r["s"],r["subset"]]
        row=dict(split=split,**numeric(r))
        row.update({k:c[k] for k in ["n","positives","ap","precision","recall","f1"]})
        row["primary"]=int(r["rule"]==("V1_k3" if r["arm"]=="T0" else "k3"))
        rows.append(row)


def build():
    check_joint()
    hist=train()
    rows=[]
    for phase in ("reference","trees","formal"):
        gather(ROOT/("validation_"+phase),"validation",rows)
    states=[]
    shared=[]
    times=[]
    for split in SPLITS:
        f=ROOT/("results_"+split)
        gather(f,split,rows)
        states.extend(dict(split=split,**numeric(r)) for r in csv_rows(f/"states.csv"))
        shared.extend(dict(split=split,**numeric(r)) for r in csv_rows(f/"common_leads.csv"))
        times.extend(dict(split=split,**numeric(r)) for r in csv_rows(f/"feasibility.csv"))
    write_csv(D/"per_seed.csv",rows)
    summary=stats(rows,["split","arm","m","rule","primary","subset","events"],METRICS)
    write_csv(D/"summary.csv",summary)
    primary=[t for t in summary if t["primary"] and t["subset"] in ("all","v2_LP","v2_P","common_P","common_LP")]
    write_csv(D/"primary.csv",primary)
    write_csv(D/"states.csv",stats(states,["split","arm","m","subset","horizon","field","unit","n"],["coverage","rmse","mae"]))
    write_csv(D/"leads_matched.csv",stats(shared,["split","m","s","condition","direction","rule"],["A","B","delta"]))
    write_csv(D/"timing.csv",stats(times,["split","condition","direction","k"],
              ["response_ms","observations","feasible","feasible100","feasible200"]))
    comparisons=[]
    ref={(t["split"],t["m"],t["s"],t["rule"],t["subset"]):t for t in rows if t["arm"]=="A"}
    for b in rows:
        if b["arm"]!="B":
            continue
        tag={k:b[k] for k in ("split","m","s","rule","subset")}
        a=ref[tuple(tag.values())]
        comparisons.append(dict(**tag,**{k:b[k]-a[k] if a[k]!=None and b[k]!=None else None for k in METRICS}))
    write_csv(D/"changes.csv",comparisons)
    write_csv(D/"mean_changes.csv",stats(comparisons,["split","m","rule","subset"],METRICS))
    return summary,hist

def audit():
    check_joint()
    manifest=read_json(ROOT/"joint.json")
    cal=manifest["calibration"]
    verified=[]
    for split,n in zip(SPLITS,[675,500,200]):
        folder=ROOT/("results_"+split)
        require(len(list((ROOT/"final"/split).glob("*/inference.json")))==27,"model count")
        v=read_json(folder/"verified.json")
        require(v["records"]==n*27*5,"episodes")
        require(v["utc"]>manifest["utc"],"seal timestamp")
        for f in (ROOT/"final"/split).glob("*/inference.json"):
            item=read_json(f)
            verify(f.parent/"pred.npz",item["sha256"])
            require(item["utc"]>manifest["utc"] and item["split"]==split,"inference timestamp")
        for r in csv_rows(folder/"classification.csv"):
            name="{arm}_{m}_{s}".format(**r)
            idx=[.2,.5,1.].index(float(r["horizon"]))
            require(float(r["threshold"])==cal[name]["class_thresholds"][idx],"class cut")
            require(sum(int(r[f]) for f in ["tp","tn","fp","fn"])==int(r["n"]),"confusion")
        check=0
        for r in csv_rows(folder/"warning.csv"):
            c=cal["{arm}_{m}_{s}".format(**r)]
            p=dict(zip(RULES,c["alarm"]+[c["graded"]]))
            p["V1_k3"]={"threshold":c["legacy"]}
            for field in ("threshold","high"):
                require((float(r[field]) if r[field] else None)==p[r["rule"]].get(field),"frozen cut")
            require(int(r["hits"])<=int(r["events"]),"event deduplication")
            check+=1
        verified.append(dict(split=split,trajectories=n,checks=check,models=27,sealed=True,
                             records=v["records"],evaluation_end=v["utc"]))
    write_csv(D/"verification.csv",verified)
    old=Path("outputs/stage05e2/baseline/sealed_test/metrics.csv")
    targets=csv_rows(old)
    folder=ROOT/"results_v2test"
    new=csv_rows(folder/"classification.csv")
    alarm=csv_rows(folder/"warning.csv")
    check=[]
    for t in targets:
        if t["subset"]!="all" or t["model"] not in MODELS:
            continue
        test=lambda r:r["arm"]=="T0" and r["s"]==t["seed"] and r["m"]==t["model"] and r["subset"]=="all"
        r=next(x for x in new if test(x) and x["horizon"]==t["horizon"])
        row=dict(model=t["model"],seed=t["seed"],horizon=t["horizon"],AP_old=t["ap"],AP=r["ap"],
                 difference=float(r["ap"])-float(t["ap"]))
        if float(t["horizon"])==1:
            v=next(x for x in alarm if test(x) and x["rule"]=="V1_k3")
            for metric in ["hits","false_alarms","events","success100","success200"]:
                row[metric+"_delta"]=float(v[metric])-float(t[metric])
        check.append(row)
    require(len(check)==27,"reference")
    write_csv(D/"T0_sealed_recheck.csv",check)
    print(utc(),verified,"max T0 AP drift",max(abs(r["difference"]) for r in check))


if __name__=="__main__":
    build()
    audit()
