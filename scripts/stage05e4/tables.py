"""Compact evidence tables, in the units used in the accompanying report."""
from pathlib import Path
import numpy as np
from quadworld.alarm05 import read_json,csv_rows,write_csv,require
from quadworld.protocol05e4 import PLAN,NAMES,DEST as D,TEST as T

R=T/"results"
L=D/"regression/results"
models=["M0 LSTM","M1 原始","M2 短时","M3 推演融合","M4 当前直连"]
modes=[("one","k3"),("blend","k3"),("one","graded"),("blend","graded")]
labs=["1 秒三帧","等权三帧","1 秒分级","等权分级"]
def f(x,n=3):
    return "—" if x in (None,"") else f"{float(x):.{n}f}"


def pct(x):
    return "—" if x in (None,"") else f"{float(x)*100:.1f}%"


def find(rows,**k):
    return [r for r in rows if all(r[a]==str(b) for a,b in k.items())]


def pick(rows,**k):
    a=find(rows,**k)
    require(len(a)==1,k)
    return a[0]


def md(columns,rows):
    line=lambda fields:"|"+"|".join(map(str,fields))+"|"
    cols=columns.split()
    return "\n".join([line(cols),line(["---"]+["---:"]*(len(cols)-1)),*[line(r) for r in rows]])


def main():
    cat=csv_rows(R/"classification_summary.csv")
    events=csv_rows(R/"alarms_summary.csv")
    state=csv_rows(R/"states_summary.csv")
    val=csv_rows(D/"validation_summary.csv")
    previous=csv_rows(L/"classification_summary.csv")
    history=csv_rows(L/"alarms_summary.csv")
    ci=csv_rows(R/"paired_ci.csv")
    occ=csv_rows(D/"occlusion_summary.csv")
    replay=csv_rows(D/"timing/summary.csv")
    scores=csv_rows(R/"classification.csv")
    fea=csv_rows(R/"feasibility.csv")
    items={}
    def event_line(x):
        return [pct(x[k+"_mean"]) for k in ["event_recall","success50","success100","success200"]]+[
          f(x["fa_per_min_mean"]),f(x["median_ms_mean"],1),f(x["post_delay_ms_mean"],1)]
    def e(m,sub="all",mode="one",rule="k3"):
        return pick(events,model=m,subset=sub,mode=mode,rule=rule)
    group=[]
    cls=[]
    paired=[]
    ev=[]
    pol=[]
    seeds=[]
    reg=[]
    timing=[]
    for i,m in enumerate(NAMES):
        x=pick(cat,subset="all",model=m,ms=1000)
        label=models[i]
        tag=dict(model=m,subset="all")
        a=[f(pick(cat,**tag,ms=h)["ap_mean"],4) for h in (200,500)]
        cls.append([label,f(pick(val,model=m)["ap1_mean"],4),*a,f(x["ap_mean"],4)+" ± "+f(x["ap_sd"],4),
                    *[f(x[k+"_mean"]) for k in ("precision","recall","f1")]])
        ev.append([label,*event_line(e(m))])
        for mode,lab in zip(modes,labs):
            pol.append(["M"+str(i)+" "+lab,*event_line(e(m,"all",*mode))])
        for s in ("v2_P_down","v2_LP_down","v2_P_horizontal","v2_LP_horizontal","fast200","no_impact"):
            row=e(m,s)
            group.append(dict(model=m,subset=s,ap=pick(cat,subset=s,model=m,ms=1000)["ap_mean"],
                               recall=row["event_recall_mean"],success50=row["success50_mean"],
                               success100=row["success100_mean"],fa=row["fa_per_min_mean"],delay=row["post_delay_ms_mean"]))
        seedrows=[pick(scores,**tag,seed=s,ms=1000) for s in PLAN["seeds"]]
        seeds.append([label,*[f(r["ap"],5) for r in seedrows]])
        rr=[label]
        for sub in ("regular","unknown","old_matched"):
            c=pick(previous,model=m,subset=sub,ms=1000)
            y=pick(history,model=m,subset=sub,mode="one",rule="k3")
            rr.extend([f(c["ap_mean"],4),pct(y["event_recall_mean"]),f(y["fa_per_min_mean"],2)])
        reg.append(rr)
        ts=[float(t["ms"]) for s in PLAN["seeds"] for t in csv_rows(D/"timing"/str(s)/"times.csv") if t["model"]==m]
        late=[pick(replay,model=m,mode="one",rule="k3",scenario=k) for k in ("ideal","delay","busy")]
        timing.append([label,*[f(np.quantile(ts,q),2) for q in (.5,.95,.99)],str(sum(t>20 for t in ts))+"/960",
                        *[pct(y["event_recall_mean"]) for y in late],f(late[-1]["dropped_mean"],0)])
    items["classification"]=md("模型 验证AP1 AP0.2 AP0.5 AP1（均值±标准差） Precision Recall F1",cls)
    items["seeds"]=md("测试AP1 2027 2028 2029",seeds)
    head="方案 召回 ≥50ms ≥100ms ≥200ms 误报/负分钟 提前ms 响应ms"
    items["alarm"]=md(head,ev)
    items["policies"]=md(head,pol)
    items["regression"]=md("模型 常规AP 召回 误报 未知AP 召回 误报 旧匹配AP 召回 误报",reg)
    items["timing"]=md("模型 中位ms P95 P99 超20ms 理想召回 扣延迟 忙时丢帧 丢帧数",timing)
    write_csv(D/"subgroup.csv",group)
    for a in range(1,5):
        for b in range(a):
            cells=[f"M{a}−M{b}"]
            for field in ("ap","success100","event_recall","fa_per_min"):
                t=pick(ci,comparison="model",a=NAMES[a],b=NAMES[b],metric=field,mode="one",rule="k3")
                num=lambda k:f(float(t[k])*(100 if field in ("success100","event_recall") else 1),4 if field=="ap" else (3 if field=="fa_per_min" else 1))
                cells.append(f"{num('delta')} [{num('lo')}, {num('hi')}]")
            paired.append(cells)
    items["contrast"]=md("前者减后者 AP1 ≥100ms（百分点） 召回（百分点） 误报/负分钟",paired)
    ss=[]
    for sub,lab,steps in [("all","全体",[20,60,100,200,500,1000]),("strict_last100","临界且严格早于起点",[20,60])]:
        for h in steps:
            rows=[pick(state,model=m,subset=sub,ms=h,field="norm") for m in ["hold",*NAMES[1:]]]
            n=pick(csv_rows(R/"states.csv"),model="hold",subset=sub,ms=h,field="norm")["n"]
            ss.append([lab+" "+str(h),n,*[f(x["rmse_mean"],4) for x in rows]])
    items["states"]=md("目标ms 有效窗口 持续值 M1 M2 M3 M4",ss)
    items["occlusion"]=md("支路处理 评分绝对变化 AP0.2 AP0.5 AP1 召回 ≥100ms 误报/负分钟",
       [[("M3" if t["model"]=="fusion" else "M4")+" "+dict(intact="完整",off="关闭",current_only="仅当前项",early_only="仅预测项")[t["intervention"]],
         *[f(t[k+"_mean"],4) for k in ("abs_change","ap200","ap500","ap1000")],pct(t["event_recall_mean"]),pct(t["success100_mean"]),f(t["fa_per_min_mean"])] for t in occ])
    parts=[]
    for arm,dr in [("P","down"),("LP","down"),("P","horizontal"),("LP","horizontal")]:
        data=find(fea,condition=arm,direction=dr,k=3)
        parts.append([arm+(" 向下" if dr=="down" else " 水平"),len(data),np.median([int(t["response_ms"]) for t in data]),
                      *[sum(int(t["feasible"+str(k)]) for t in data) for k in (50,100,200)]])
    items["feasible"]=md("冲击条件 事件数 演化时间中位ms 可提前50ms 可提前100ms 可提前200ms",parts)
    parts=[]
    for sub,lab in [("v2_P_down","P 向下"),("v2_LP_down","LP 向下"),("v2_P_horizontal","P 水平"),("v2_LP_horizontal","LP 水平"),("fast200","快速失稳")]:
        for field,name in [("recall","召回"),("success50","≥50ms"),("success100","≥100ms")]:
            parts.append([lab+" "+name,*[pct(pick(group,subset=sub,model=m)[field]) for m in NAMES]])
    items["groups"]=md("分组 M0 M1 M2 M3 M4",parts)
    import json
    (D/"tables.json").write_text(json.dumps(items,ensure_ascii=False,indent=2),encoding="utf-8")


if __name__=="__main__":
    main()
