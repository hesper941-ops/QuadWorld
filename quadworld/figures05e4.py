"""Render the implemented architecture and mask coverage from the audited data."""
from pathlib import Path
import csv
import matplotlib
matplotlib.use("Agg")
from matplotlib import pyplot as plt
from matplotlib.patches import FancyBboxPatch,FancyArrowPatch
import numpy as np
R=Path("outputs/stage05e4")
plt.rcParams.update({"font.family":"Microsoft YaHei","axes.unicode_minus":False,"svg.fonttype":"none"})
ink="#173148"
blue="#275889"
teal="#007C73"
ochre="#A4571B"
gray="#52677B"
def save(name):
    plt.savefig(R/(name+".png"),dpi=155,facecolor="white")
    plt.savefig(R/(name+".svg"),facecolor="white")
    plt.close()


def architecture():
    fig,ax=plt.subplots(figsize=(14.4,8.2))
    fig.subplots_adjust(0,0,1,1)
    ax.set(xlim=(0,144),ylim=(0,82))
    ax.axis("off")
    def txt(x,y,s,c=ink,size=11,b=False):
        ax.text(x,y,s,ha="left",va="center",weight="bold" if b else "normal",fontsize=size,color=c)
    def node(x,y,w,h,title,sub,c=blue):
        ax.add_patch(FancyBboxPatch((x,y),w,h,boxstyle="round,pad=.1,rounding_size=1.2",
                       facecolor=c+"0B",edgecolor=c,lw=1.25))
        ax.text(x+w/2,y+h*.67,title,color=c,weight="bold",fontsize=11.6,ha="center",va="center")
        ax.text(x+w/2,y+h*.29,sub,color=ink,fontsize=9.8,ha="center",va="center")
    def arrow(*pts,c=blue,dash=False):
        for k,(a,b) in enumerate(zip(pts,pts[1:])):
            ax.add_patch(FancyArrowPatch(a,b,arrowstyle="-|>" if k==len(pts)-2 else "-",color=c,
                    lw=1.45,mutation_scale=12,shrinkA=0,shrinkB=0,linestyle="--" if dash else "-"))
    txt(4,77,"05E.4    早期推演如何进入失稳风险分类",size=19,b=True)
    txt(4,72,"历史输入与未来真值分离。蓝色为原有路径，绿色为新增短时路径，虚线仅表示损失监督。",gray,11)
    node(4,56,22,10,"历史运动窗口","25 帧 × 45 维")
    node(32,56,28,10,"后验历史编码","GRU 96 维 + 随机态 16 维")
    node(66,56,35,10,"先验闭环推演","固定末帧指令，连续推演 50 步")
    node(108,56,31,10,"共享状态解码器","每个选中时点输出 30 维")
    arrow((26,61),(32,61));arrow((60,61),(66,61));arrow((101,61),(108,61))
    node(108,38,31,10,"长时预测","第 10、25、50 步 · 共 90 维")
    node(66,38,35,10,"短时预测","第 1、3、5 步 · 每步 30 维",teal)
    arrow((124,56),(124,48));arrow((114,56),(114,52),(83.5,52),(83.5,48),c=teal)
    node(32,38,28,10,"原始风险隐层","历史 112 + 长时 90 → 96")
    arrow((46,56),(46,48))
    arrow((132,38),(132,34),(56,34),(56,38))
    node(66,17,35,11,"短时残差 · 仅融合组","预测减当前，三路加权后投影至 96",teal)
    arrow((83.5,38),(83.5,28),c=teal)
    arrow((15,56),(15,31),(71,31),(71,28),c=teal)
    arrow((59,56),(63,53),(63,25),(66,25),c=teal)
    txt(18,32.9,"末帧状态",teal,9)
    txt(64.5,50.6,"历史上下文生成权重",teal,9)
    node(32,17,28,11,"隐层相加后分类","SiLU → 3 个风险分数")
    arrow((46,38),(46,28));arrow((66,22),(60,22),c=teal)
    node(4,17,22,11,"独立报警回放","单时距或三时距")
    arrow((32,22),(26,22))
    node(108,17,31,11,"分组掩码损失","长时 MSE + 0.25 × 短时 MSE",ochre)
    arrow((124,38),(124,28),c=ochre,dash=True)
    arrow((98,38),(104,30),(104,23),(108,23),c=ochre,dash=True)
    txt(4,10,"短时监督组只增加解码时点和损失。融合组再增加门控和零初始化投影，共增加 3,219 个参数。",ink,11,True)
    txt(4,5.6,"训练同时保留三时距分类、历史重建和 KL 项。未来状态、掩码、扰动及事件信息均不进入前向计算。",gray,10.5)
    save("architecture")


def coverage():
    rows=list(csv.DictReader((R/"coverage.csv").open(encoding="utf8")))
    fig,axes=plt.subplots(1,2,figsize=(11.5,4.8))
    fig.subplots_adjust(top=.72,left=.07,right=.97,bottom=.20,wspace=.15)
    fig.text(.035,.875,"失稳前最后 100 ms 的训练窗口还有多少状态监督？",size=17,color=ink,weight="bold")
    for ax,g,label in zip(axes,["pre100","LP_down_pre100"],["全部失稳 · 1,075 个窗口","低摩擦向下冲击 · 63 个窗口"]):
        d=[r for r in rows if r["split"]=="train" and r["group"]==g]
        xx=np.arange(len(d))
        n=np.array([int(r["valid"]) for r in d])
        a=np.array([int(r["at_or_after_onset"]) for r in d])
        denom=int(d[0]["anchors"])
        ax.bar(xx,(n-a)/denom,color=teal,width=.64)
        ax.bar(xx,a/denom,bottom=(n-a)/denom,color="#93B3D0",width=.64)
        for i,num in enumerate(n):
            ax.text(i,num/denom+.026,str(num),ha="center",color=ink,fontsize=10)
        ax.set_xticks(xx,[r["ms"] for r in d])
        ax.set(ylim=(0,1.17),yticks=[0,.5,1],yticklabels=["0","50%","100%"])
        ax.set_title(label,loc="left",fontsize=11,color=ink)
        ax.spines[:].set_visible(False)
        ax.tick_params(length=0,colors=gray)
        ax.grid(axis="y",color="#e9eff2");ax.set_axisbelow(True)
    fig.text(.036,.063,"横轴为预测时距（ms），柱顶为有效目标数。",color=gray)
    fig.text(.49,.063,"■   目标早于失稳起点",color=teal)
    fig.text(.72,.063,"■   目标在起点或之后",color="#5179A0")
    save("coverage")


def tradeoff():
    with (R/"alarm/historical/summary.csv").open(encoding="utf-8-sig") as f:
        rows={(x["model"],x["rule"],x["mode"]):x for x in csv.DictReader(f) if x["subset"]=="all"}
    fig,axs=plt.subplots(1,3,figsize=(13.2,5.2))
    fig.subplots_adjust(left=.155,bottom=.19,top=.73,right=.97,wspace=.10)
    fig.text(.038,.87,"等权融合让更多事件触发报警，却减少了提前 200 ms 的命中",fontsize=19,color=ink,weight="bold")
    fig.text(.038,.79,"05E.3 B 组  ·  合并验证集 250 次失稳  ·  逐种子统计后取均值  ·  分母均为全体事件",fontsize=11,color=gray)
    pairs=[("classifier","k3"),("classifier","graded"),("full","k3"),("full","graded")]
    for col,(ax,key,title) in enumerate(zip(axs,["event_recall","success100","success200"],
                                                   ["事件召回","提前至少 100 ms","提前至少 200 ms"])):
        ax.set(xlim=(0,112),ylim=(-.6,3.6),xticks=[0,25,50,75,100],yticks=[])
        ax.tick_params(length=0,colors=gray,labelsize=9)
        ax.set_title(title+"（%）",color=ink,fontsize=13,pad=9)
        ax.grid(axis="x",color="#e4eaf0",lw=.7)
        ax.set_axisbelow(True)
        for s in ax.spines.values():
            s.set_visible(False)
        for j,(m,r) in enumerate(pairs):
            y=3-j
            if not col:
                ax.text(-4,y,("LSTM" if m=="classifier" else "RSSM")+(" · 三帧" if r=="k3" else " · 分级"),
                        ha="right",va="center",color=ink,fontsize=11)
            for mode,dy,c in (("one",.17,blue),("blend",-.17,ochre)):
                value=100*float(rows[m,r,mode][key+"_mean"])
                ax.barh(y+dy,value,height=.265,color=c)
                ax.text(value+1.7,y+dy,f"{value:.1f}",va="center",color=c,fontsize=10)
    fig.text(.155,.06,"■   仅 1 秒评分",color=blue,fontsize=11)
    fig.text(.32,.06,"■   三时距等权",color=ochre,fontsize=11)
    fig.text(.51,.06,"各方案独立校准，合并验证集误报预算为 0.5 次/负分钟",color=gray,fontsize=10)
    save("tradeoff")


if __name__=="__main__":
    architecture()
    coverage()
    tradeoff()
