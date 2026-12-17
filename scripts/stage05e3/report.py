"""Produce numeric Markdown tables for the acceptance report."""
from .tables import *

def row(cols):
    return "|"+ "|".join(map(str,cols))+"|"


def table(cols,body):
    return "\n".join([row(cols),row(["---"]+["---:"]*(len(cols)-1))]+[row(line) for line in body])


def num(v,digits=3):
    return "—" if v is None else f"{v:.{digits}f}"


def pct(v):
    return "—" if v is None else f"{100*v:.1f}%"


def get(sub,arm,m,rule="k3"):
    split,name=sub
    return results[split,name,arm,m,rule]


def outcome(t):
    return [num(t["ap_mean"],4),pct(t["event_recall_mean"]),pct(t["success100_mean"]),
            pct(t["success200_mean"]),num(t["fa_per_min_mean"]),num(t["median_ms_mean"],1),
            num(t["post_delay_ms_mean"],1)]


def scores(sub,legacy=False):
    body=[]
    for m in MODELS:
        for arm in (["T0","A","B"] if legacy else ["A","B"]):
            t=get(sub,arm,m,"V1_k3" if arm=="T0" else "k3")
            body.append([MODELN[m]+" "+arm]+outcome(t))
    return table(["模型","1 秒 AP","召回","≥100 ms","≥200 ms","误报/负分钟","提前 ms","响应 ms"],body)


def policies(sub):
    body=[]
    for m in MODELS:
        for rule in RULES:
            t=get(sub,"B",m,rule)
            body.append([MODELN[m]+" "+NAMES[rule]]+outcome(t)[1:]+[num(t["post_n_mean"],1)])
    return table(["B 组","召回","≥100 ms","≥200 ms","误报/负分钟","提前 ms","响应 ms","纯冲击后命中数均值"],body)


def ranges():
    rows=[]
    raw=[numeric(t) for t in csv_rows(ROOT/"boot_joint/paired.csv") if t["s"]=="mean"]
    for sub in ("v2","v2_LP"):
        for m in MODELS:
            def val(metric):
                r=next(t for t in raw if t["subset"]==sub and t["m"]==m and t["metric"]==metric)
                return f"{r['delta']:+.3f} [{r['low']:+.3f}, {r['high']:+.3f}]"
            rows.append([("V2" if sub=="v2" else "LP")+" "+MODELN[m]]+[val(k) for k in
                         ("ap","event_recall","success100","success200","fa_per_min")])
    return table(["三帧，B−A","AP","召回","≥100 ms","≥200 ms","误报/负分钟"],rows)


def fields():
    rows=[]
    ss=[numeric(t) for t in csv_rows(D/"states.csv")]
    for subset,split,label in (("all","test","V1 常规"),("all","unknown","V1 组合"),("all","v2test","V2"),("v2_LP","v2test","LP")):
        for h in (.2,.5,1.):
            part=[t for t in ss if t["subset"]==subset and t["split"]==split and t["horizon"]==h]
            def measures(field):
                return " / ".join(num(next(t["rmse_mean"] for t in part if t["arm"]==a and t["field"]==field),4)
                                  for a in ("A","B"))
            rows.append([label,num(h,1),pct(part[0]["coverage_mean"])]+[measures(k)for k in
                         ("gravity","angular_velocity","joint_position","joint_velocity")])
    return table(["集合","秒","有效覆盖","重力投影","角速度 rad/s","关节角 rad","关节速度 rad/s"],rows)


def directions():
    rows=[]
    for name,label in (("v2_P_down","P 向下"),("v2_P_horizontal","P 水平"),("v2_LP_down","LP 向下"),
                       ("v2_LP_horizontal","LP 水平"),("common_P","共同组 P"),("common_LP","共同组 LP")):
        for m in ("classifier","full"):
            a,b=[get(("v2test",name),arm,m) for arm in "AB"]
            rows.append([label+" "+MODELN[m],int(a["events"]),pct(a["event_recall_mean"]),pct(b["event_recall_mean"]),
                         pct(b["success100_mean"]),num(b["pre_hits_mean"],1),num(b["mixed_hits_mean"],1),
                         num(b["post_hits_mean"],1),num(b["post_delay_ms_mean"],1)])
    return table(["工况与模型","事件","A 召回","B 召回","B ≥100 ms","冲击前","跨冲击","冲击后","响应 ms"],rows)


def generate():
    global results
    results={(r["split"],r["subset"],r["arm"],r["m"],r["rule"]):numeric(r) for r in csv_rows(D/"summary.csv")}
    data={"scores":scores(("v2test","all"),True),"lp":scores(("v2test","v2_LP")),
          "v1":scores(("test","all")),"unknown":scores(("unknown","all")),"ranges":ranges(),"policies":policies(("v2test","all")),
          "lp_policies":policies(("v2test","v2_LP")),"state":fields(),"directions":directions()}
    source=Path("scripts/stage05e3/report_zh.md").read_text(encoding="utf-8")
    for k,v in data.items():
        source=source.replace("{{"+k+"}}",v)
    require("{{" not in source,"incomplete report")
    (D/"阶段05E3正式实验报告.md").write_text(source,encoding="utf8",newline="\n")


if __name__=="__main__":
    generate()
