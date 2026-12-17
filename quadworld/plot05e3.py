"""Validation-only comparison. Use three-seed mean estimates, not pooled seeds."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
import numpy as np
from .data05e3 import ROOT,csv_rows


def plot():
    chinese=any(x.name=="Microsoft YaHei" for x in font_manager.fontManager.ttflist)
    if chinese:
        plt.rcParams["font.family"]="Microsoft YaHei"
    def label(zh,en):
        return zh if chinese else en
    data=csv_rows(ROOT/"boot_trees/paired.csv")
    fig,axes=plt.subplots(1,2,figsize=(10,4.6))
    fig.subplots_adjust(left=.15,right=.953,top=.75,bottom=.20,wspace=.25)
    fig.text(.04,.89,label("XGBoost  ·  V2 验证集","XGBoost  ·  V2 validation"),weight="bold",fontsize=16,color="#152940")
    colors=["#466A99","#008575"]
    legend=[label("A   仅 V1","A   V1 only"),label("B   V1 + V2","B   V1 + V2")]
    for i,c in enumerate(colors):
        fig.text(.61+i*.185,.9,legend[i],color=c,fontsize=11,weight="bold")
    for j,sub in enumerate(["v2","v2_LP"]):
        ax=axes[j]
        rows={r["metric"]:r for r in data if r["subset"]==sub and r["s"]=="mean"}
        for i,a in enumerate("AB"):
            values=[float(rows[k][a]) for k in ("ap","event_recall","success100","success200")]
            y=np.arange(4)+(i-.5)*.35
            ax.barh(y,values,color=colors[i],height=.29)
            for yy,v in zip(y,values):
                ax.text(v+.008,yy,f"{v:.3f}",va="center",color=colors[i],fontsize=9)
        ax.set(yticks=range(4),yticklabels=(label(["1 秒 AP","事件召回","提前 ≥100 ms","提前 ≥200 ms"],["1 s AP","Recall","Lead ≥100 ms","Lead ≥200 ms"]) if j==0 else [""]*4),
               xlim=(0,.405),xticks=np.arange(0,.41,.1),ylim=(3.6,-.6))
        ax.set_title([label("全体  ·  51 次失稳","All  ·  51 events"),label("低摩擦加冲击  ·  27 次失稳","Low friction + impact  ·  27 events")][j],loc="left",fontsize=11)
        ax.spines[:].set_visible(False)
        ax.tick_params(length=0,labelsize=9,pad=6)
        ax.set_axisbelow(True)
        ax.grid(axis="x",color="#e0e6ec")
    fig.text(.04,.045,label("三个种子取均值。三帧报警阈值按合并验证集校准，提前成功率以全部失稳事件为分母。",
        "Means over three seeds. Three-frame rule calibrated on merged validation. Lead rates use all events."),fontsize=9,color="#485c72")
    fig.savefig(ROOT/"review_trees/validation.png",dpi=160)
    plt.close(fig)


if __name__=="__main__":
    plot()
