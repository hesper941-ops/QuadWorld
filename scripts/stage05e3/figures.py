"""Render Chinese figures from audited numeric tables. Run from the project root."""
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.ticker import PercentFormatter
from .tables import ROOT,D,MODELS,MODELN,SEEDS,SPLITN,RULES,NAMES,csv_rows,numeric,train

folder=D/"figures"
folder.mkdir(exist_ok=True)
ink="#152d45"
palette=["#4F7198","#048572"]
slate="#4e6073"
orange="#ce6838"
if any(x.name=="Microsoft YaHei" for x in font_manager.fontManager.ttflist):
    plt.rcParams["font.family"]="Microsoft YaHei"
plt.rcParams.update({"font.size":10,"text.color":ink,"axes.labelcolor":slate,"axes.titlecolor":ink,
                     "xtick.color":slate,"ytick.color":slate,"axes.unicode_minus":False,
                     "axes.spines.top":False,"axes.spines.bottom":False,"axes.spines.left":False,
                     "axes.spines.right":False,"xtick.major.size":0,"ytick.major.size":0})


def chart(title,note,file):
    fig=plt.gcf()
    fig.text(.042,.93,title,fontsize=16,weight="bold",va="top")
    fig.text(.042,.034,note,fontsize=9,color=slate,va="bottom")
    fig.savefig(folder/(file+".png"),dpi=170)
    plt.close(fig)


def legend(fig,colors=palette,labels=("A   仅 V1","B   V1 + V2")):
    for j,(label,c) in enumerate(zip(labels,colors)):
        fig.text(.71+j*.126,.903,label,color=c,weight="bold")


def learning(hist):
    fig,axes=plt.subplots(2,2,figsize=(10,6.4))
    fig.subplots_adjust(top=.79,bottom=.16,hspace=.47,wspace=.16,left=.09,right=.97)
    for i,m in enumerate(("classifier","full")):
        for j,k in enumerate(("loss","ap1")):
            ax=axes[i,j]
            ax.set_title(MODELN[m]+("    训练损失" if j==0 else "    合并验证集 1 秒 AP"),loc="left",fontsize=11)
            for arm,c in zip("AB",palette):
                y=np.array([[r[k] for r in hist if r["phase"]=="formal" and r["model"]==m and
                             r["arm"]==arm and int(r["seed"])==seed] for seed in SEEDS])
                x=np.arange(1,21)
                ax.fill_between(x,y.min(0),y.max(0),color=c,alpha=.13)
                ax.plot(x,y.mean(0),color=c,lw=2)
            ax.grid(axis="y",color="#e4e9ef")
            ax.set_xticks([1,5,10,15,20])
    legend(fig)
    chart("01   训练与选模","横轴为训练轮次。实线为三种子均值，阴影为最小至最大值。每个模型按本种子的验证 AP 选模。","01_learning")


def delta():
    rows=[numeric(r) for r in csv_rows(ROOT/"boot_joint/paired.csv") if r["s"]=="mean"]
    fig,axes=plt.subplots(1,3,figsize=(11,5.3))
    fig.subplots_adjust(left=.147,right=.97,bottom=.20,top=.755,wspace=.15)
    for col,(metric,title) in enumerate([("ap","1 秒 AP"),("event_recall","事件召回率"),("success100","提前至少 100 ms")]):
        ax=axes[col]
        labels=[]
        for i,sub in enumerate(("v2","v2_LP")):
            for j,m in enumerate(MODELS):
                row=next(t for t in rows if (t["m"],t["subset"],t["metric"])==(m,sub,metric))
                v,l,h=[row[k] for k in ("delta","low","high")]
                y=i*4+j
                color=[palette[0],palette[1]][i]
                ax.hlines(y,l,h,color=color,lw=2.6)
                ax.scatter(v,y,s=31,c=color)
                ax.text(v,y-.23,f"{v:+.3f}",ha="center",va="bottom",color=color,fontsize=8)
                labels.append(("V2    " if i==0 else "LP    ")+MODELN[m])
        ax.axvline(0,ls="--",color="#9aaab7",lw=1,zorder=-1)
        ax.set_title(title,fontsize=11)
        ax.set_yticks([0,1,2,4,5,6],labels if col==0 else [""]*6)
        ax.set_ylim(6.65,-.92)
        ax.margins(x=.19)
        ax.grid(axis="y",color="#edf2f6")
        ax.set_axisbelow(True)
    chart("02   增补数据后，哪些指标发生了变化","B 减 A，三帧报警。点为三种子均值差，线为 5,000 次分层配对 Bootstrap 的 95% 区间。LP 为低摩擦加冲击。","02_effect")


def policies():
    data=[numeric(r) for r in csv_rows(D/"summary.csv") if r["split"]=="v2test" and r["arm"]=="B" and r["subset"]=="all"]
    fig,axes=plt.subplots(1,3,figsize=(11,4.75))
    fig.subplots_adjust(left=.074,right=.976,bottom=.21,top=.733,wspace=.23)
    x=np.arange(4)
    for j,m in enumerate(MODELS):
        ax=axes[j]
        sub=[next(r for r in data if r["m"]==m and r["rule"]==rule) for rule in RULES]
        for k,offset,color in [("event_recall_mean",-.17,palette[0]),("success100_mean",.17,palette[1])]:
            y=[t[k] for t in sub]
            ax.bar(x+offset,y,width=.32,color=color)
            for i,v in enumerate(y):
                ax.text(i+offset,v+.025,f"{100*v:.0f}",ha="center",fontsize=8)
        ax.set_xticks(x,[NAMES[r]+"\n"+format(t["fa_per_min_mean"],".2f") for r,t in zip(RULES,sub)])
        ax.set_ylim(0,1.07)
        ax.yaxis.set_major_formatter(PercentFormatter(1))
        ax.set_title(MODELN[m],fontsize=11)
        ax.grid(axis="y",color="#e6ecf2")
        ax.set_axisbelow(True)
    legend(fig,labels=("事件召回","提前 ≥100 ms"))
    chart("03   不同报警规则下的有效预警","V2 独立测试，B 组。柱上为百分数，横轴第二行是每负分钟误报次数。各规则单独按相同验证预算校准。","03_alarm")


def motion():
    rows=[numeric(t) for t in csv_rows(D/"states.csv") if t["split"]=="v2test" and t["subset"]=="v2_LP"]
    fig,axes=plt.subplots(2,2,figsize=(10,6.1))
    fig.subplots_adjust(top=.78,bottom=.16,left=.1,right=.97,wspace=.22,hspace=.54)
    for ax,(k,label) in zip(axes.flat,[("gravity","重力投影"),("angular_velocity","角速度（rad/s）"),
                                      ("joint_position","关节角（rad）"),("joint_velocity","关节速度（rad/s）")]):
        ax.set_title(label,loc="left",fontsize=10)
        for arm,c in zip(("hold","A","B"),["#98a7b5"]+palette):
            sub=sorted([t for t in rows if t["field"]==k and t["arm"]==arm],key=lambda v:v["horizon"])
            ax.plot([r["horizon"] for r in sub],[r["rmse_mean"] for r in sub],color=c,marker="o",lw=2)
        ax.set_xticks([.2,.5,1],["0.2 s","0.5 s","1 s"])
        ax.set_ylim(bottom=0)
        ax.grid(axis="y",color="#e6ecf2")
    legend(fig)
    fig.text(.57,.903,"保持当前状态",color="#738699",weight="bold")
    chart("04   LP 留出组合的状态预测误差","纵轴为原物理尺度 RMSE，越低越好。各时距仅计入有未来状态监督的窗口。","04_state")


if __name__=="__main__":
    learning(train())
    delta()
    policies()
    motion()
