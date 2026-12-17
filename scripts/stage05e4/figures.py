"""Figures use only recorded scores and paired summaries."""
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
from matplotlib import pyplot as plt
from matplotlib.ticker import PercentFormatter
import numpy as np
from quadworld.protocol05e4 import DEST as D,NAMES,PLAN
from quadworld.alarm05 import csv_rows,read_json

R=D/"independent/results"
F=D/"figures"
F.mkdir(exist_ok=True)
labels=["M0   LSTM","M1   原始 RSSM","M2   短时监督","M3   推演融合","M4   当前直连"]
colors=["#6B768A","#214C77","#197568","#A45316","#754B88"]
ink="#193044"
plt.rcParams.update({"font.family":"Microsoft YaHei","axes.spines.top":False,"axes.spines.right":False,
                     "axes.spines.left":False,"axes.spines.bottom":False,"axes.labelcolor":ink,
                     "xtick.color":ink,"ytick.color":ink,"axes.titlecolor":ink,"font.size":10,
                     "axes.unicode_minus":False,"axes.axisbelow":True})


def page(title,note,w=12,h=6,cols=3):
    fig,ax=plt.subplots(1,cols,figsize=(w,h))
    fig.subplots_adjust(left=.085,right=.975,bottom=.17,top=.73,wspace=.30)
    fig.text(.035,.878,title,fontsize=18,color=ink,weight="bold")
    fig.text(.035,.797,note,fontsize=10.5,color="#50677A")
    return fig,ax


def save(fig,name):
    fig.savefig(F/(name+".png"),dpi=158,facecolor="white")
    plt.close(fig)


def select(rows,**keys):
    return [r for r in rows if all(r[k]==str(v) for k,v in keys.items())]


def learning():
    rows=csv_rows(D/"training.csv")
    fig,axes=page("训练过程与检查点选择","三条细线分别对应 2027、2028、2029，粗线为三种子均值。圆点标出各次验证 1 秒 AP 的最高轮次。")
    for i,ax in enumerate(axes):
        model=NAMES[i+2]
        lines=[]
        for s in PLAN["seeds"]:
            a=[float(t["ap1"]) for t in select(rows,model=model,seed=s)]
            lines.append(a)
            ax.plot(range(1,21),a,color=colors[i+2],alpha=.36,lw=1.1)
            ax.scatter(np.argmax(a)+1,max(a),color=colors[i+2],s=24)
        ax.plot(range(1,21),np.mean(lines,0),color=colors[i+2],lw=2.5)
        ax.grid(axis="y",alpha=.25)
        ax.set(ylim=(.40,.58),xticks=[1,5,10,15,20],xlabel="轮次",title=labels[i+2])
    axes[0].set_ylabel("验证集 AP")
    save(fig,"learning")


def intervals():
    rows=select(csv_rows(R/"paired_ci.csv"),comparison="model",mode="one",rule="k3")
    pairs=[(1,0),(2,1),(3,2),(4,2),(4,3),(2,0),(3,0),(4,0),(3,1),(4,1)]
    fig,axes=page("独立留出集上的配对差值","点为三个种子的平均差，横线为按方向分层、按匹配组重采样 5,000 次的 95% 区间。正值表示前者较高。",h=6.5)
    fig.subplots_adjust(left=.14,wspace=.24)
    for i,(ax,k,title) in enumerate(zip(axes,["ap","success100","fa_per_min"],["1 秒 AP","提前 ≥100 ms 成功率","误报次数 / 负分钟（低为优）"])):
        ax.axvline(0,color="#7c8b9b",ls="--",lw=1.1)
        for y,(a,b) in enumerate(pairs):
            item=select(rows,a=NAMES[a],b=NAMES[b],metric=k)[0]
            lo,hi,v=[float(item[t]) for t in ("lo","hi","delta")]
            ax.plot([lo,hi],[y,y],color=colors[a],lw=2)
            ax.scatter(v,y,s=38,c=colors[a],zorder=4)
        ax.set(yticks=range(len(pairs)),yticklabels=[f"M{a} − M{b}" if i==0 else "" for a,b in pairs],ylim=(len(pairs)-.4,-.6),title=title)
        if i==1:
            ax.xaxis.set_major_formatter(PercentFormatter(1,decimals=0))
        ax.locator_params(axis="x",nbins=4)
        ax.grid(axis="y",alpha=.12)
        ax.tick_params(length=0,pad=6)
    fig.text(.04,.04,"M0   LSTM           M1   原始 RSSM           M2   短时监督           M3   推演融合           M4   当前直连",color=ink)
    save(fig,"intervals")


def states():
    rows=select(csv_rows(R/"states_summary.csv"),field="norm")
    fig,axes=page("短时推演与保持当前状态的误差","30 维标准化 RMSE，越低越好。目标严格早于失稳起点时，最后 100 ms 内只有 20、60 ms 两个可比较时距。",w=12,h=6)
    for ax,subset,title in zip(axes,["all","last100","strict_last100"],["全量有效目标","起点前最后 100 ms","同一时段，目标严格早于起点"]):
        steps=[20,60] if subset=="strict_last100" else [20,60,100]
        for i,m in enumerate(["hold",*NAMES[1:]]):
            vals=[float(select(rows,subset=subset,model=m,ms=ms)[0]["rmse_mean"]) for ms in steps]
            ax.bar(np.arange(len(steps))+(i-2)*.165,vals,.15,color=colors[i],label=labels[i] if i else "保持当前状态")
        ax.set(xticks=np.arange(len(steps)),xticklabels=steps,title=title,xlabel="时距（ms）")
        ax.grid(axis="y",alpha=.2)
    fig.subplots_adjust(bottom=.23)
    fig.legend(*axes[0].get_legend_handles_labels(),loc="lower center",ncol=5,frameon=False)
    save(fig,"states")

def alarms():
    rows=select(csv_rows(R/"alarms_summary.csv"),subset="all")
    fig,axes=page("报警规则的取舍","同一检查点使用独立验证阈值。比例均以全部失稳事件为分母，虚线为验证预算参考，测试时不重新定阈值。",w=13,h=6,cols=4)
    fig.subplots_adjust(left=.06,wspace=.35,bottom=.255)
    for ax,(key,title) in zip(axes,[("event_recall","事件召回"),("success50","提前 ≥50 ms"),("success100","提前 ≥100 ms"),("fa_per_min","误报 / 负分钟")]):
        for i,(mode,rule,lab) in enumerate([("one","k3","1 秒三帧"),("blend","k3","等权三帧"),("one","graded","1 秒分级"),("blend","graded","等权分级")]):
            vals=[float(select(rows,model=m,mode=mode,rule=rule)[0][key+"_mean"]) for m in NAMES]
            ax.bar(np.arange(5)+(i-1.5)*.2,vals,.18,color=colors[i+1],label=lab)
        ax.set(xticks=range(5),xticklabels=["M"+str(i) for i in range(5)],title=title)
        if key=="fa_per_min":
            ax.axhline(.5,ls="--",color=ink)
        else:
            ax.yaxis.set_major_formatter(PercentFormatter(1,decimals=0))
        ax.grid(axis="y",alpha=.2)
    fig.legend(*axes[0].get_legend_handles_labels(),loc="lower center",bbox_to_anchor=(.5,.04),ncol=4,frameon=False)
    save(fig,"alarms")


def pr():
    fig,axes=page("独立留出集上的精确率与召回率","曲线按共同召回率网格显示三种子均值，AP 由各自原始排序计算。水平虚线为相应时距的正例率。",h=6.2)
    fig.subplots_adjust(bottom=.235)
    rows=select(csv_rows(R/"classification.csv"),subset="all")
    for ax,ms in zip(axes,[200,500,1000]):
        grid=np.linspace(0,1,501)
        for i,m in enumerate(NAMES):
            curves=[]
            for s in PLAN["seeds"]:
                with np.load(R/f"{m}_{s}_pr.npz") as f:
                    a=f[f"all_{ms}"]
                    curves.append(np.interp(grid,a[1,::-1],a[0,::-1]))
            ax.plot(grid,np.mean(curves,0),lw=1.6,color=colors[i],alpha=.88,label=labels[i])
        ax.axhline(float(select(rows,ms=ms)[0]["prevalence"]),color=ink,ls="--",lw=1)
        ax.set(xlim=(0,1),ylim=(0,1.02),xlabel="召回率",title=f"{ms} ms")
        ax.grid(alpha=.17)
    axes[0].set_ylabel("精确率")
    fig.legend(*axes[0].get_legend_handles_labels(),loc="lower center",ncol=5,frameon=False)
    save(fig,"pr")


if __name__=="__main__":
    learning()
    if (R/"paired_ci.csv").exists():
        pr()
        intervals()
        alarms()
        states()
