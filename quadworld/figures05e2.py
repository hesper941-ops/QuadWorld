"""05E.2 design, physical outcomes and validation-only model diagnostics."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap
from matplotlib.patches import Patch
import numpy as np
from .design05e2 import ROOT, SPEC
from .alarm05 import csv_rows, MODELS, utc, write_csv

PIC=ROOT/"figures"
BLUE,ORANGE,TEAL,INK="#255497","#C24D22","#128577","#17344a"
DIRECTIONS=("down","horizontal")
NAMES=["RF","XGBoost","直接 LSTM","辅助 LSTM","完整 RSSM","仅历史头","去预测损失"]


def read(name):
    return csv_rows(ROOT/(name+".csv"))


def pick(rows,**keys):
    return [r for r in rows if all(r[k]==str(v) for k,v in keys.items())]


def save(fig,name):
    fig.savefig(PIC/(name+".png"),dpi=150,bbox_inches="tight",pad_inches=.15)
    plt.close(fig)


def design():
    cells=read("cells")
    colors=["#f0f2f4","#22675f","#c7582c"]
    fig,axes=plt.subplots(1,2,figsize=(10,4.55))
    fig.subplots_adjust(top=.81,bottom=.18,left=.16,right=.98,wspace=.52)
    edges=SPEC["mu_edges"]
    for ax,d,title in zip(axes,DIRECTIONS,["向下","水平"]):
        grid=np.zeros((5,5))
        rows=pick(cells,direction=d)
        dur=sorted({int(x["duration_ms"]) for x in rows})
        for r in rows:
            i,j=int(r["mu_bin"]),dur.index(int(r["duration_ms"]))
            grid[i,j]=2 if int(r["test"]) else int(int(r["train"])>0)
            text="/".join(r[k] for k in ("train","validation","test")) if grid[i,j] else "—"
            ax.text(j,i,text,ha="center",va="center",color="white" if grid[i,j] else INK)
        ax.imshow(grid,cmap=ListedColormap(colors),vmin=0,vmax=2,aspect="auto")
        ax.set(xticks=range(5),xticklabels=dur,yticks=range(5),
            yticklabels=[f"{lo:g} – {hi:g}" for lo,hi in zip(edges,edges[1:])],xlabel="计划冲击时长（ms）")
        ax.set_title(title+"冲击  ·  125 组",loc="left",pad=10)
        ax.set_xticks(np.arange(.5,4.6),minor=True)
        ax.set_yticks(np.arange(.5,4.6),minor=True)
        ax.grid(which="minor",color="white",linewidth=2)
        ax.tick_params(which="both",length=0,pad=6)
    fig.legend(handles=[Patch(color=c,label=t) for c,t in zip(colors,["未采集","训练与验证","独立测试"])],
               loc="upper center",ncol=4,frameon=False)
    save(fig,"allocation")


def outcomes():
    fig,axes=plt.subplots(1,2,figsize=(10.6,4.2),layout="constrained")
    for ax,d,title in zip(axes,DIRECTIONS,["向下冲击","水平冲击"]):
        rows=pick(read("outcomes"),by="direction+band+arm",direction=d)
        edges=SPEC["force_edges"][d]
        for k,(arm,color) in enumerate(zip(("P","LP"),(BLUE,ORANGE))):
            v=[int(pick(rows,arm=arm,band=i)[0]["events"]) for i in range(1,6)]
            bars=ax.bar(np.arange(5)+(k-.5)*.38,np.array(v)*4,.37,label=arm,color=color)
            ax.bar_label(bars,labels=[f"{n}/25" for n in v],padding=3,fontsize=9)
        ax.set(xticks=range(5),xticklabels=[f"{a}–{b}" for a,b in zip(edges,edges[1:])],
               ylim=(0,114),yticks=range(0,101,20),xlabel="计划力幅值（N）")
        ax.tick_params(axis="x",labelsize=9)
        ax.grid(axis="y")
        ax.set_title(title,loc="left",pad=12)
        ax.legend(frameon=False,ncol=2,loc="upper left",bbox_to_anchor=(.56,1.14))
    axes[0].set_ylabel("失稳率（%）")
    save(fig,"force")


def timing():
    fig,(a,b)=plt.subplots(1,2,figsize=(10.6,4.3),layout="constrained")
    data=read("event_timing")
    for d,arm,color,style,name in [
        ("down","P",BLUE,"-","向下 P"),("down","LP",ORANGE,"-","向下 LP"),
        ("horizontal","P",BLUE,"--","水平 P"),("horizontal","LP",ORANGE,"--","水平 LP")]:
        rows=pick(data,arm=arm,direction=d)
        x=sorted(int(r["from_impact_ms"]) for r in rows)
        a.step([50]+x+[3200],np.r_[0,np.arange(1,len(x)+1)/len(x)*100,100],
               where="post",color=color,ls=style,lw=2,label=f"{name}  ({len(x)})")
    a.set_xscale("log")
    ticks=[50,100,200,500,1000,2000,3000]
    a.set(xticks=ticks,xticklabels=ticks,xlim=(50,3200),ylim=(-3,104),xlabel="距冲击开始（ms，对数刻度）",ylabel="已出现失稳起点的事件比例（%）")
    a.tick_params(axis="x",labelsize=8.5)
    a.grid(axis="y")
    a.legend(loc="center right",bbox_to_anchor=(.87,.55),fontsize=9,frameon=False)
    a.set_title("已失稳轨迹的时间分布",loc="left",pad=12)
    t=sorted(int(r["from_low_end_ms"]) for r in pick(data,arm="LP",direction="horizontal"))
    b.axvline(0,color=INK,lw=1.2,ls="--")
    b.hlines(np.arange(1,23),0,t,color=[TEAL if x<0 else ORANGE for x in t],lw=1.7)
    b.scatter(t,np.arange(1,23),c=[TEAL if x<0 else ORANGE for x in t],s=20)
    b.text(-1620,18,"恢复之前  4 次",color=TEAL)
    b.text(65,2,"恢复之后  18 次",color=ORANGE)
    b.set(ylim=(0,23),yticks=[],xlabel="相对摩擦恢复时刻（ms）",xlim=(-1770,1180))
    b.set_title("水平 LP 的 22 次失稳",loc="left",pad=12)
    save(fig,"timing")


def transfer():
    info=pick(read("baseline/validation/summary"),horizon="1.0")
    fig,(ax,b)=plt.subplots(1,2,figsize=(10.8,4.9),layout="constrained")
    for i,m in enumerate(MODELS):
        vals=[float(pick(info,model=m,subset=k)[0]["event_recall_mean"])*100 for k in ("P","LP")]
        ax.plot(vals,[i,i],color="#b6c9d5",lw=2)
        ax.scatter(vals,[i,i],s=48,c=[BLUE,ORANGE],zorder=4)
        ax.text(vals[0]+3,i,f"{vals[0]:.1f}",va="center",color=BLUE,fontsize=9)
        ax.text(vals[1]-3,i,f"{vals[1]:.1f}",va="center",ha="right",color=ORANGE,fontsize=9)
    ax.set(yticks=range(7),yticklabels=NAMES,xticks=range(0,101,20),xlim=(-13,101),ylim=(6.55,-.6),xlabel="事件召回率（%）")
    ax.legend(handles=[Patch(color=BLUE,label="P"),Patch(color=ORANGE,label="LP")],loc="upper right",ncol=2,frameon=False)
    ax.grid(axis="x")
    ax.set_title("V2 验证集  ·  原报警阈值",loc="left",pad=12)
    data=pick(read("coverage"),mode="protocol",split="train",arm="all")
    for j,(key,color,name) in enumerate([("state_rate",TEAL,"全部训练窗口"),("state_positive_rate",ORANGE,"1 秒正窗口")]):
        v=[float(pick(data,step=k)[0][key])*100 for k in (10,25,50)]
        bars=b.bar(np.arange(3)+.37*(j-.5),v,.36,color=color,label=name)
        b.bar_label(bars,fmt="%.1f%%",padding=2)
    b.set(xticks=range(3),xticklabels=["0.2 秒","0.5 秒","1.0 秒"],ylim=(0,127),yticks=range(0,101,20),xlabel="未来状态监督时距")
    b.set_title("V2 训练集  ·  采样后可用监督",loc="left",pad=12)
    b.grid(axis="y")
    b.legend(loc="upper center",frameon=False,ncol=2,fontsize=9)
    save(fig,"transfer")


def motion():
    table=read("motion")
    fig,axes=plt.subplots(1,3,figsize=(10.5,3.5),layout="constrained")
    rows=[]
    for ax,(field,scale,name) in zip(axes,[("pre_height_m",100,"躯干高度（cm）"),
            ("pre_omega",1,"角速度模（rad/s）"),("speed_mps",1,"水平速度模（m/s）")]):
        for k,(arm,c) in enumerate(zip(("N","L"),(BLUE,TEAL))):
            values=np.array([float(x[field])*scale for x in table if x["arm"]==arm])
            ax.step(sorted(values),np.arange(1,251)/250*100,where="post",label=arm,color=c,lw=2)
            q=np.percentile(values,[25,50,75])
            rows.append(dict(feature=field,arm=arm,scale=scale,q25=q[0],median=q[1],q75=q[2]))
        ax.set(xlabel=name,ylim=(-3,103))
        ax.grid(axis="y")
    axes[0].set_ylabel("累计比例（%）")
    axes[0].legend(frameon=False)
    write_csv(ROOT/"pre_motion.csv",rows)
    save(fig,"motion")


if __name__=="__main__":
    PIC.mkdir(exist_ok=True)
    plt.rcParams.update({"font.sans-serif":["Microsoft YaHei","Noto Sans CJK SC","SimHei","DejaVu Sans"],
        "axes.unicode_minus":False,"axes.spines.top":False,"axes.spines.right":False,
        "axes.edgecolor":"#b5c3cf","axes.axisbelow":True,"grid.color":"#e1e7ef","text.color":INK,
        "axes.labelcolor":INK,"axes.titleweight":"bold","font.size":10})
    design()
    outcomes()
    motion()
    timing()
    transfer()
    print(utc(),"five figures ready")
