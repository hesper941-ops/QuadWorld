"""Render local figures and export the exact series behind each case."""
from pathlib import Path
import json
import numpy as np
import matplotlib
matplotlib.use("Agg")
from matplotlib import pyplot as plt, font_manager
from matplotlib.lines import Line2D
from matplotlib.ticker import PercentFormatter
from .alarm05 import OUT, DATA, MODELS, SPEC, read_json, write_json, write_csv, csv_rows, verify, digest, require

FIG=OUT/"figures"
NAMES=["RF","XGBoost","LSTM","辅助 LSTM","完整 RSSM","仅历史","去未来损失"]
SHORT=dict(zip(MODELS,NAMES))
SHORT.update(forecast="预测 LSTM",hold="状态保持")
NAVY="#152F46"
BLUE="#2763A4"
TEAL="#087C72"
ORANGE="#BD4E24"
MUTED="#62768B"
SPLITS={"test":"常规测试","unknown":"未知组合","validation":"验证"}
colors=[MUTED,MUTED,BLUE,BLUE,TEAL,"#706198","#706198"]


def setup():
    FIG.mkdir(exist_ok=True)
    font=next((f for f in ("Microsoft YaHei","SimHei","Noto Sans CJK SC","Source Han Sans CN")
               if f in {x.name for x in font_manager.fontManager.ttflist}),None)
    require(font,"Install a Chinese font")
    plt.rcParams.update({"font.family":font,"font.size":10,"axes.unicode_minus":False,
        "axes.spines.top":False,"axes.spines.right":False,"axes.spines.left":False,
        "axes.edgecolor":"#CBDAE3","axes.labelcolor":NAVY,"text.color":NAVY,
        "xtick.color":MUTED,"ytick.color":NAVY,"ytick.major.size":0,"xtick.major.size":3,
        "figure.facecolor":"white","axes.axisbelow":True})


def write(fig,name):
    fig.savefig(FIG/(name+".png"),dpi=155,bbox_inches="tight",pad_inches=.2)
    plt.close(fig)


def read(name):
    return csv_rows(OUT/(name+".csv"))


def find(rows,**kw):
    match=[r for r in rows if all(r[k]==str(v) for k,v in kw.items())]
    require(len(match)==1,kw)
    return match[0]


def overview():
    cls=read("classification")
    warn=read("warning")
    fig,axes=plt.subplots(2,2,figsize=(11.6,7.1),sharey=True)
    fig.subplots_adjust(wspace=.16,hspace=.38,left=.14,top=.84,bottom=.11)
    fig.text(.035,.953,"1 秒风险排序与事件预警",weight="bold",fontsize=16)
    fig.text(.035,.9,"圆点为三种子均值，细线为最小值至最大值。每个面板的横轴范围不同。",color=MUTED)
    for row,sp in enumerate(("test","unknown")):
        for col,key in enumerate(("ap","event_recall")):
            ax=axes[row,col]
            label="平均精度 AP" if col==0 else "事件召回率"
            ax.set_title(SPLITS[sp]+"   /   "+label,loc="left",weight="bold",fontsize=11)
            ax.set_yticks(range(7),NAMES[::-1])
            lim=[(.50,.66),(.3,1),(.2,.37),(0,.09)][2*row+col]
            ax.set_xlim(*lim)
            ax.grid(axis="x",color="#E1EAF0")
            ax.set_ylim(-.5,6.5)
            if col:ax.xaxis.set_major_formatter(PercentFormatter(1,decimals=0))
            for j,m in enumerate(MODELS):
                vals=[float(r[key]) for r in (warn if col else cls) if r['model']==m and r["split"]==sp
                      and (col or float(r['horizon_s'])==1)]
                require(len(vals)==3,"seed count")
                y=6-j
                ax.plot([min(vals),max(vals)],[y,y],lw=2,color=colors[j])
                ax.scatter(np.mean(vals),y,s=42,color=colors[j],zorder=3,clip_on=False)
                ax.text(max(vals)+.022*(lim[1]-lim[0]),y,format(np.mean(vals),'.2%' if col else '.4f'),va="center",fontsize=9)
    fig.text(.035,.01,"阈值按验证集每分钟 0.5 次误报预算选择。常规测试 199 个事件，未知组合 298 个事件。",color=MUTED)
    write(fig,"01_comparison")


def state():
    states=read("states_summary")
    models=["forecast","auxiliary","full","history_only","no_future_loss"]
    cols=["gravity","angular_velocity","joint_position","joint_velocity"]
    fig,axes=plt.subplots(1,2,figsize=(11.5,4.1))
    fig.subplots_adjust(wspace=.18,top=.75,bottom=.19)
    fig.text(.03,.94,"1 秒状态预测   /   相比保持当前状态的 MAE 降幅",fontsize=15,weight="bold")
    for ax,sp in zip(axes,SPLITS):
        mat=[]
        for m in models:
            def get(model,g):
                return float(find(states,split=sp,horizon_s="1.0",model=model,group=g)["mae_mean"])
            mat.append([1-get(m,g)/get("hold",g) for g in cols])
        ax.imshow(mat,cmap="BrBG",vmin=-.6,vmax=.6,aspect="auto")
        ax.set_title(SPLITS[sp],loc='left',fontsize=11,weight="bold")
        ax.set_xticks(range(4),["投影重力","机体角速度","关节位置","关节速度"])
        ax.set_yticks(range(5),[SHORT[m] for m in models] if sp=="test" else [])
        for i,v in enumerate(mat):
            for j,x in enumerate(v):
                ax.text(j,i,f'{x:.1%}',ha='center',va='center',color="white" if abs(x)>.32 else NAVY)
    fig.text(.03,.015,"只统计有状态真值的窗口。正值表示误差降低。颜色范围为 ±60%，数值显示完整降幅。",color=MUTED)
    write(fig,"02_state")


def risk():
    r=read("risk")
    fig,axes=plt.subplots(1,2,figsize=(11.5,4.7),sharey=True)
    fig.subplots_adjust(top=.77,wspace=.14,bottom=.2,left=.12)
    fig.text(.03,.94,"完整 RSSM   /   1 秒风险评分与报警阈值",fontsize=15,weight='bold')
    fig.text(.03,.858,"横线为第 5 到第 95 百分位，粗线为四分位距，圆点为中位数，红色短线为对应种子的事件阈值。",color=MUTED)
    for ax,split in zip(axes,SPLITS):
        ax.set_title(SPLITS[split],loc="left",fontsize=11,weight='bold')
        ax.set_xlim(-.025,1.025)
        ax.grid(axis='x',color='#E1EAF0')
        ax.set_yticks([5,4,3,2,1,0],[str(s)+v for s in SPEC['seeds'] for v in ["  负例","  正例"]])
        for i,seed in enumerate(SPEC['seeds']):
            for label in (0,1):
                row=find(r,split=split,model='full',horizon_s="1.0",group="all",seed=seed,label=label)
                lo,q1,mid,q3,hi=[float(row[k]) for k in ("p05","p25","p50","p75","p95")]
                y=5-2*i-label
                c=(MUTED,TEAL)[label]
                ax.plot([lo,hi],[y,y],color=c,lw=1.3)
                ax.plot([q1,q3],[y,y],color=c,lw=7,solid_capstyle='butt')
                ax.scatter(mid,y,color=c,edgecolor='white',s=46,zorder=4)
                cut=float(find(read("thresholds"),model="full",seed=seed)["threshold"])
                ax.plot([cut,cut],[y-.33,y+.33],color=ORANGE,lw=2)
    fig.text(.03,.03,"评分未经概率校准。连续 3 个有效控制步达到阈值才会报警。",color=MUTED)
    write(fig,"03_risk")


def diagnostic():
    matched=read("matched_scores")
    coverage=read("dense_coverage")
    fig,axes=plt.subplots(1,2,figsize=(11.5,4.6))
    fig.subplots_adjust(wspace=.25,top=.75,bottom=.2,left=.09,right=.98)
    fig.text(.025,.94,"未知组合的向下冲击与未来监督缺口",fontsize=15,weight="bold")
    ax=axes[0]
    for model,col in zip(["rf","xgb","classifier","full","no_future_loss"],[MUTED,"#AB7452",BLUE,TEAL,"#705197"]):
        a=[r for r in matched if r['model']==model]
        med=np.array([[np.median([float(r[k]) for r in a if r["seed"]==str(seed)]) for k in
                     ["pre_friction","pre_push","post_push_20ms"]] for seed in SPEC['seeds']])
        ax.plot(range(3),med.mean(axis=0),marker="o",lw=1.9,color=col,label=SHORT[model])
    ax.set_yscale("log")
    ax.set_ylim(1e-5,1.4)
    ax.set_xticks(range(3),["低摩擦前 20 ms","冲击前 20 ms","冲击后 20 ms"])
    ax.set_title("相同的 289 次失稳   /   1 秒评分中位数",loc="left",weight="bold",fontsize=11)
    ax.legend(fontsize=8,frameon=False,ncol=2,loc="lower left",bbox_to_anchor=(-.02,.0),columnspacing=.8)
    ax.grid(axis='y',color='#E1EAF0')
    ax=axes[1]
    for split,desc,col,ls in [("train","训练集",BLUE,"-"),("test","常规测试",TEAL,"--"),("unknown","未知组合",ORANGE,"-")]:
        a=[r for r in coverage if r['split']==split]
        ax.plot([int(r['step']) for r in a],[float(r['positive_rate']) for r in a],label=desc,color=col,ls=ls,lw=2)
    ax.set_title("1 秒正例窗口   /   有状态真值的比例",loc="left",weight="bold",fontsize=11)
    ax.yaxis.set_major_formatter(PercentFormatter(1,decimals=0))
    ax.set_xticks([1,5,10,15,20,25,30,35,40,45,50])
    ax.legend(frameon=False,fontsize=9)
    ax.set_xlabel("未来控制步")
    ax.grid(axis='y',color='#E1EAF0')
    fig.text(.025,.015,"左图用对数刻度，对三个种子的中位数取均值。右图固定 1 秒正例分母，训练按阶段 04 实际窗口抽样。",color=MUTED)
    write(fig,"04_diagnostic")


def cases():
    seed=SPEC["case_seed"]
    model=SPEC["case_model"]
    key=model+"_"+str(seed)
    def keep(r):
        return int(r['seed'])==seed and r['model']==model
    events=list(filter(keep,read("events")))
    alarms=list(filter(keep,read("alarms")))
    held={int(r["episode"]) for r in alarms}
    meta=[json.loads(l) for l in (DATA/"run.jsonl").read_text(encoding="utf8").splitlines()]
    parts=csv_rows(DATA/"splits.csv")
    successes=[r for r in events if r["split"]=="test" and r["hit"]=="1" and r["direction"]=="horizontal"]
    misses=[r for r in events if r["split"]=="unknown" and r["hit"]=="0" and r["direction"]=="down"]
    false=[r for r in alarms if r["split"]=="test" and r["status"]=="false" and r["outcome"]=="disturbed_stable"]
    recovered=[i for i,r in enumerate(meta) if i not in held and parts[i]["split"]=="test"
               and r["outcome"]=="disturbed_stable" and r["max_tilt_deg"]>45]
    def typical(pool,field):
        a=np.array([float(r[field]) for r in pool])
        return int(pool[np.argmin(np.abs(a-np.median(a)))]["episode"])
    chosen=[("hit","成功预警",typical(successes,"lead_s")),("miss","漏报",typical(misses,"evolution_s")),
            ("false","误报",typical(false,"score")),("recovery","受扰恢复",max(recovered,key=lambda i:meta[i]["max_tilt_deg"]))]
    specs=read_json(DATA/"config.json")["frozen"]
    limit=specs["reference_height_m"]*specs["boundary"]["height_fraction"]
    cut=float(find(read("thresholds"),model=model,seed=seed)["threshold"])
    results=[]
    for case,title,i in chosen:
        row=parts[i]
        split=row["split"]
        f=DATA/row["file"]
        verify(f,row["sha256"])
        r=meta[i]
        with np.load(f) as z:
            t=z["sim_end_s"]
            height=z["sim_height_m"]
            tilt=np.abs(z["sim_roll_pitch_deg"]).max(axis=1)
        with np.load(OUT/(split+"_windows.npz")) as z:
            mask=(z["episode_index"]==i)&(z["labels"][:,2]>=0)
            clock=z["control_frame"][mask]/50
            score=z[key][mask,2]
            labels=z["labels"][mask,2]
        sub=[a for a in alarms if int(a["episode"])==i]
        T=r['event_onset_s']
        h=[round(float(a['alarm_s']),8) for a in sub]
        hits=[a for a in sub if a['status']=='hit']
        name="case_"+case
        write_csv(FIG/(name+"_motion.csv"),[dict(time_s=x,height_m=y,tilt_deg=u) for x,y,u in zip(t,height,tilt)])
        write_csv(FIG/(name+"_risk.csv"),[dict(time_s=x,score=y,label=u,alarm=int(x in h)) for x,y,u in zip(clock,score,labels)])
        results.append(dict(case=case,id=row['trajectory_id'],episode=i,split=split,kind=row['kind'],seed=seed,
                            model=model,threshold=cut,effects=json.dumps(r['effects']),onset_s=T,
                            min_height_m=height.min(),max_tilt_deg=tilt.max(),peak_score=score.max(),alarms_s=str(h),
                            lead_s=hits[0]['lead_s'] if hits else None))
        fig,axes=plt.subplots(3,1,figsize=(10.8,5.4),sharex=True)
        fig.subplots_adjust(left=.1,right=.97,top=.81,bottom=.13,hspace=.2)
        fig.text(.035,.937,f"{title}    /    {row['trajectory_id']}     ·     {SPLITS[split]}",fontsize=15,weight="bold")
        desc={"push":"冲击","low_friction":"低摩擦","torque_bias":"执行器偏差"}
        details="   ".join(f"{desc[a['kind']]} {a['start_s']:.2f} s" for a in r['effects'])
        if T: details+=f"    失稳起点 {T:.3f} s"
        if hits: details+=f"    提前 {float(hits[0]['lead_s'])*1000:.0f} ms"
        details+="    报警 "+("、".join(f"{v:.2f} s" for v in h) if h else "无")
        fig.text(.035,.872,details,fontsize=10,color=MUTED)
        axes[0].plot(t,height,color=BLUE,lw=1.6)
        axes[1].plot(t,tilt,color=TEAL,lw=1.6)
        axes[2].plot(clock,score,color=NAVY,lw=1.6)
        axes[2].set_ylim(-.04,1.07)
        for ax,yl,ref in zip(axes,["机身高度 (m)","最大倾角 (°)","1 秒评分"],[limit,45,cut]):
            ax.axhline(ref,color=MUTED,ls="--",lw=1)
            ax.set_ylabel(yl)
            ax.grid(axis='y',color="#E4EAF0",lw=.7)
            for effect in r['effects']:
                x=effect['start_s']
                ax.axvspan(x,min(x+effect["duration_s"],t[-1]),color="#F5C478" if effect['kind']!="low_friction" else "#91D5D2",alpha=.29)
            if T:ax.axvline(T,color=ORANGE,lw=1.7)
            for x in h:ax.axvline(x,color="#8A459D",lw=1.5,ls=":")
        axes[2].set_xlim(0,t[-1]+.025)
        axes[2].set_xlabel("轨迹时间 (s)")
        fig.text(.035,.005,"阴影为扰动时段，青色为低摩擦。红线标记失稳，紫色点线标记报警。灰色虚线为各自阈值。",fontsize=9,color=MUTED)
        write(fig,name)
    write_csv(OUT/"cases.csv",results)
    print(results)


if __name__=="__main__":
    setup()
    overview()
    state()
    risk()
    diagnostic()
    cases()
