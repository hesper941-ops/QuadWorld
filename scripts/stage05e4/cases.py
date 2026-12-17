"""Choose two LP examples by proximity to the direction-specific median time, ignoring scores."""
import matplotlib
matplotlib.use("Agg")
from matplotlib import pyplot as plt
import numpy as np
from scripts.stage05e4.figures import D,F,NAMES,PLAN,ink,colors,labels,save
from quadworld.alarm05 import read_json,csv_rows,write_csv

T=D/"independent"
raw=csv_rows(T/"manifest.csv")
index=read_json(T/"index.json")
with np.load(T/"frames.npz") as f:
    ends=f["ends"]
fig,ax=plt.subplots(2,2,figsize=(12,7.4),sharex="col")
fig.subplots_adjust(top=.76,bottom=.2,hspace=.14,wspace=.23,left=.09,right=.96)
fig.text(.035,.90,"相同的低摩擦加冲击，失稳发生在不同阶段",color=ink,fontsize=18,weight="bold")
fig.text(.035,.835,"各方向选取最接近该方向失稳演化时间中位数的轨迹，并列按编号取首条。曲线为三种子的 1 秒评分均值。",color=ink)
items=[]
for c,direction in enumerate(["down","horizontal"]):
    indices=[i for i,r in enumerate(index) if r["arm"]=="LP" and r["direction"]==direction and r["onset"]>=0]
    times=np.array([index[i]["onset"]-index[i]["impact"] for i in indices])
    i=indices[np.argmin(abs(times-np.median(times)))]
    row=index[i]
    r=raw[i]
    p=row["impact"]
    duration=row["onset"]-p
    with np.load(T/r["trajectory"]) as z:
        t=z["time_s"]*1000-p
        height=z["height_m"]
        ax[0,c].plot(t,height,color=ink,lw=2)
    sel=(ends>=row["start"])&(ends<row["stop"])
    t=(ends[sel]-row["start"])*20-p
    for j,m in enumerate(NAMES):
        a=np.stack([np.load(T/f"{m}_{s}/scores.npy",mmap_mode="r")[sel,2] for s in PLAN["seeds"]])
        ax[1,c].plot(t,a.mean(0),color=colors[j],label=labels[j],lw=1.7)
    for y in ax[:,c]:
        y.axvspan(row["low_start"]-p,min(duration,2400+row["low_start"]-p),color="#78b8c9",alpha=.12)
        y.axvline(0,color=ink,ls="--",lw=1)
        y.axvline(duration,color="#B04018",ls="--",lw=1.5)
        y.set_xlim(-250 if not c else -400,duration+(25 if not c else 100))
        y.grid(alpha=.15)
    ax[0,c].set_title(("向下" if not c else "水平")+"   "+row["id"]+f"   ·   {duration} ms",pad=10)
    ax[1,c].set(xlabel="相对冲击起点（ms）",ylim=(-.02,1.02))
    items.append(dict(id=row["id"],direction=direction,ms=duration,cause=r["cause"],start=p,
                      onset=row["onset"],recovery=row["recovery"]))
ax[0,0].set_ylabel("机体高度（m）")
ax[1,0].set_ylabel("风险评分")
fig.legend(*ax[1,0].get_legend_handles_labels(),loc="lower center",bbox_to_anchor=(.50,.055),ncol=5,frameon=False)
fig.text(.07,.026,"浅蓝区为低摩擦期，灰色虚线是冲击起点，棕色虚线是失稳起点。评分仅绘至起点前，触发结果按每个种子独立计算。",fontsize=10,color=ink)
save(fig,"cases")
write_csv(F/"cases.csv",items)
print(items)
