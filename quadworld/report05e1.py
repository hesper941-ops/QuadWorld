"""Rebuild paired event diagnostics and plots from the local sealed results."""
from itertools import groupby
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from .analyze05e1 import read_data, estimate
from .alarm05 import MODELS, SEEDS, csv_rows, read_json, write_csv, require, utc
from .score05e1 import ROOT, M, SPEC

FIG = ROOT / "figures"
ARMS = ("N", "L", "P", "LP")
NAMES = ["RF", "XGBoost", "LSTM", "LSTM + 辅助", "完整 RSSM", "仅历史头", "去预测损失"]
COLORS = ["#778797", "#1c9a86", "#214f96", "#cc5027"]
CASES = {"m34": "向下冲击 · 两条轨迹均失稳", "m45": "向下冲击 · 短暂越线", "m24": "水平冲击 · 仅常摩擦失稳"}


def table(name):
    return csv_rows(ROOT/(name+".csv"))


def save(fig, name):
    fig.savefig(FIG/(name+".png"), dpi=152, bbox_inches="tight", pad_inches=.18)
    plt.close(fig)


def diagnostics(rows, cuts, idx, scores):
    plan = {x['group']:x for x in read_json(M/"design.json")["plan"]}
    rec = []
    for r in rows:
        d = plan[r["group"]]
        fx, fy, fz = d["force"] if r["arm"] in ("P", "LP") else [0.]*3
        rec.append(dict(id=r["id"], vx=d["command"][0], vy=d["command"][1], yaw_rate=d["command"][2],
                        fx_n=fx, fy_n=fy, fz_n=fz, magnitude_n=np.linalg.norm([fx,fy,fz]),
                        duration_ms=int(r["push_substeps"])*5, impulse_ns=r["impulse_ns"],
                        contact_mu=r["contact_mu"], feet=r["contact_at_push"]))
    write_csv(ROOT/"interventions.csv",rec)
    ep = {(x["id"],x["model"],int(x["seed"])):x for x in table("episodes")}
    ids = {r["id"]:i for i,r in enumerate(rows)}
    by_arm = {a:{r["group"] for r in rows if r["arm"]==a and r["onset"]} for a in ("P","LP")}
    common = sorted(by_arm["P"] & by_arm["LP"])
    assert len(common)==17
    samples, pairs = [], []
    ix = [np.flatnonzero((idx["episode"]==i)&(idx["label"][:,2]==1)) for i in range(len(rows))]
    for m in MODELS:
        for seed in SEEDS:
            score = scores[f"{m}_{seed}"][:,2]
            for i, r in enumerate(rows):
                if not r["onset"]:
                    continue
                k = ix[i]
                x = ep[r["id"],m,seed]
                t = (idx["tick"][k].astype(int)-int(r["push_tick"]))*20
                above = score[k]>=cuts[m,seed]
                longest = max((len(list(g)) for a,g in groupby(above) if a),default=0)
                require(np.all(np.diff(t)==20) and len(k)==50,"event grid")
                samples.append(dict(model=m,seed=seed,id=r["id"],group=r["group"],arm=r["arm"],
                    common=int(r["group"] in common),delay_ms=x["delay_ms"],peak=score[k].max(),
                    threshold=cuts[m,seed],first_high_ms=t[above][0] if above.any() else None,
                    longest_run=longest,hit=x["hit"],lead_ms=x["lead_ms"]))
            def values(a):
                return [ep[g+"_"+a,m,seed] for g in common]
            p,l = values("P"),values("LP")
            leads = [float(b["lead_ms"])-float(a["lead_ms"]) for a,b in zip(p,l)
                     if a["lead_ms"] and b["lead_ms"]]
            hits = lambda z:sum(int(x["hit"]) for x in z)
            pairs.append(dict(model=m,seed=seed,n=len(common),P_hits=hits(p),LP_hits=hits(l),
               delta_recall=(hits(l)-hits(p))/len(common),both_hit=len(leads),
               delta_median_ms=np.median(leads) if leads else None))
    write_csv(ROOT/"crossings.csv",samples)
    write_csv(ROOT/"paired_recall.csv",pairs)
    common_rows = [x for x in table("paired_scores") if x["group"] in common
                   and x["point"] in ("pre_push","plus20","plus40")]
    paired_scores = []
    for m in MODELS:
        for point in ("pre_push","plus20","plus40"):
            block = [x for x in common_rows if x["model"]==m and x["point"]==point]
            require(len({x["group"] for x in block})==len(block)==len(common),"common groups")
            paired_scores.append(dict(model=m,point=point,groups=len(block),
                **{k:np.mean([float(x[k]) for x in block]) for k in (*ARMS,"interaction")}))
    write_csv(ROOT/"common_scores.csv",paired_scores)
    pts = {(x["group"],x["arm"],x["point"]):x for x in table("motion_points")}
    paired = []
    rng = np.random.default_rng(SPEC["bootstrap_seed"])
    for point in ("pre_push","plus40"):
        for a,b in (("L","N"),("P","N"),("LP","L"),("LP","P")):
            for var in ("height_m","tilt_deg","omega_rad_s","speed_mps"):
                v = [float(pts[g,a,point][var])-float(pts[g,b,point][var]) for g in sorted(plan)]
                paired.append(dict(point=point,contrast=a+"-"+b,variable=var,**estimate(v,rng)))
    write_csv(ROOT/"paired_motion.csv",paired)
    for arm in ("P","LP"):
        v = [x for x in samples if x["arm"]==arm and x["model"]=="full"]
        print(arm,"events x seeds",len(v),"run lengths 0/1/2/3+",
              np.bincount([min(3,x["longest_run"]) for x in v],minlength=4))


def overview():
    s = {(r["model"],r["arm"]):r for r in table("metrics_summary") if r["by"]=="all"}
    fig,(a,b) = plt.subplots(1,2,figsize=(10.4,4.2),width_ratios=[.85,1.4],layout="constrained")
    cond = table("conditions")
    for j,arm in enumerate(["P","LP"]):
        val = [int(next(x["events"] for x in cond if x["level"]==d and x["arm"]==arm))
               for d in ("down","horizontal")]
        bars = a.bar(np.arange(2)+.33*(j-.5),val,.32,color=COLORS[j+2],label=arm)
        a.bar_label(bars,labels=[str(v)+"/25" for v in val],padding=3)
        recall = [float(s[m,arm]["event_recall_mean"])*100 for m in MODELS]
        bars = b.barh(np.arange(7)+.35*(j-.5),recall,.34,color=COLORS[j+2])
        b.bar_label(bars,fmt="%.1f%%",padding=4,fontsize=9)
    a.set(xticks=[0,1],xticklabels=["向下","水平"],ylim=(0,29),ylabel="失稳轨迹数")
    a.legend(loc="upper right",frameon=False)
    a.set_title("失稳率随方向变化",loc="left",pad=14)
    b.set(yticks=np.arange(7),yticklabels=NAMES,xlim=(0,72),xlabel="事件召回率（%）")
    b.invert_yaxis()
    b.set_title("冻结报警规则下的三种子均值",loc="left",pad=14)
    a.grid(axis="y")
    b.grid(axis="x")
    save(fig,"outcomes")
    c = {(r["model"],r["point"],r["metric"]):r for r in table("contrasts") if r["by"]=="all"}
    fig,axes = plt.subplots(1,2,figsize=(10.6,4.15),layout="constrained")
    for ax,pt,metric,title,color in zip(axes,["pre_push","plus40"],["friction","interaction"],
           ["冲击前 20 ms    L − N","冲击后 40 ms    (LP − L) − (P − N)"],[COLORS[1],COLORS[3]]):
        v = [c[m,pt,metric] for m in MODELS]
        mean,lo,hi = [np.array([float(x[k]) for x in v]) for k in ("mean","low","high")]
        ax.axvline(0,c="#607184",ls="--",lw=1)
        ax.errorbar(mean,np.arange(7),xerr=[mean-lo,hi-mean],fmt="o",color=color,capsize=4)
        ax.set(yticks=np.arange(7),yticklabels=NAMES,xlabel="配对评分差及 95% 区间")
        ax.set_title(title,loc="left",pad=14)
        ax.invert_yaxis()
        ax.grid(axis="x")
    save(fig,"contrast")


def cases(rows, cuts, index, scores):
    out = []
    alarms = [x for x in table("alarms") if x["model"]=="full" and x["seed"]=="2027"]
    cut = cuts["full",2027]
    for g,title in CASES.items():
        fig,axes = plt.subplots(3,1,figsize=(10,6.5),sharex=True,layout="constrained")
        for arm,color in zip(ARMS,COLORS):
            i,r = next((i,x) for i,x in enumerate(rows) if x["group"]==g and x["arm"]==arm)
            tick = int(r["push_tick"])
            low = (int(r["low_tick"])-tick)*20
            end = round((float(r["onset"])-tick/50)*1000) if r["onset"] else None
            with np.load(M/r["trajectory"]) as z:
                t = np.rint((z["sim_end_s"]-tick/50)*1000).astype(int)
                good = t<=end if end is not None else np.ones(len(t),bool)
                for a,y in zip(axes,[z["sim_height_m"]*100,np.abs(z["sim_roll_pitch_deg"]).max(axis=1)]):
                    a.plot(t[good],y[good],color=color,label=arm,lw=1.9)
                    if end is not None:
                        a.scatter(end,y[good][-1],s=46,marker="X",color=color,zorder=5)
            sel = (index["episode"]==i)&(index["label"][:,2]>=0)
            ms = (index["tick"][sel].astype(int)-tick)*20
            y = scores["full_2027"][sel,2]
            axes[2].plot(ms,y,color=color,lw=1.7,marker="o",ms=3.1)
            fired = {int(x["tick"]) for x in alarms if x["id"]==r["id"]}
            for x,v in zip(ms,y):
                alarm = int(x//20+tick in fired)
                if alarm:
                    axes[2].scatter(x,v,marker="*",s=185,c=color,edgecolor="#102638",zorder=6)
                out.append(dict(id=r["id"],relative_ms=x,score=v,threshold=cut,alarm=alarm,onset_ms=end))
        axes[2].axhline(cut,color="#59436d",ls=":",lw=1.6)
        axes[2].set(ylim=(-.045,1.13),xlabel="相对冲击开始的时间（ms）")
        for a,label in zip(axes,["躯干高度（cm）","最大倾角（°）","1 秒风险评分"]):
            a.set(xlim=(low-100,560 if g=="m24" else 215),ylabel=label)
            a.axvline(low,lw=1.2,color=COLORS[1],ls="--")
            a.axvline(0,lw=1.2,color="#485969",ls="--")
            a.grid(axis="y")
        axes[0].set_title(g+"    "+title,loc="left",pad=13)
        axes[0].legend(ncol=4,frameon=False,bbox_to_anchor=(1,1.25),loc="upper right",borderaxespad=0)
        save(fig,g)
    write_csv(ROOT/"case_scores.csv",out)


def main():
    print(utc(),"start")
    FIG.mkdir(exist_ok=True)
    plt.rcParams.update({"font.sans-serif":["Microsoft YaHei","Noto Sans CJK SC","SimHei","DejaVu Sans"],
        "axes.unicode_minus":False,"axes.spines.top":False,"axes.spines.right":False,
        "axes.edgecolor":"#b5c3cf","axes.axisbelow":True,"grid.color":"#e1e7ef","text.color":"#142f49",
        "axes.labelcolor":"#294761","axes.titleweight":"bold","font.size":10})
    data = read_data()
    diagnostics(*data)
    overview()
    cases(*data)
    print(utc(),"done")


if __name__=="__main__":
    main()
