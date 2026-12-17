"""Audit the B anchors, including off-grid terminations. Preassign a fresh holdout."""
from collections import Counter
from itertools import product
from pathlib import Path
import numpy as np
from .model05e4 import inputs,six_indices,STEPS,SPEC,OUT
from .data05e3 import read_json,write_json,write_csv,csv_rows,verify,require,utc,digest,ROOT,V1,V2
from .design05e2 import allocation,SPEC as V2SPEC


def proposal():
    old,pilot=allocation()
    conf=SPEC["holdout"]
    prior={x["seed"] for x in old+pilot}|{85071000,85071049}
    prior.update(int(x["seed"]) for x in csv_rows(V1/"splits.csv"))
    prior.update(int(x["seed"]) for x in csv_rows(Path("stage05e1/matched/manifest.csv")))
    old_cells={(x["direction"],x["mu_bin"],x["duration_ticks"]) for x in old+pilot}
    plan=[]
    for k,d,i,j in product(range(conf["replicates"]),("down","horizontal"),range(5),range(5)):
        seed=conf["seed_base"]+len(plan)
        rng=np.random.default_rng([seed,54])
        b=(i+2*j+k)%5
        sector=(2*i+j+3*k)%5
        u=(b+conf["offset"])%5
        strength=rng.uniform(*V2SPEC["force_edges"][d][i:i+2])
        mu=np.exp(rng.uniform(*np.log(V2SPEC["mu_edges"][b:b+2])))
        az=2*np.pi*(sector+rng.random())/5
        angle=np.deg2rad(rng.uniform(0,10)) if d=="down" else np.pi/2
        force=strength*np.array([np.cos(az)*np.sin(angle),np.sin(az)*np.sin(angle),
                                -np.cos(angle) if d=="down" else 0.])
        speed=(3*i+2*j+2*k)%5
        cmd=[rng.uniform(.35+.11*speed,.46+.11*speed),rng.uniform(-.08,.08),rng.uniform(-.7,.45)]
        if (i+j+k)%5==0:
            cmd[1:]=[0.,0.]
        plan.append(dict(group=f"e4_{len(plan)+1:03}",seed=seed,split="independent_test",
            direction=d,band=i+1,phase=V2SPEC["phase_centers"][j],mu_bin=b,mu=float(mu),
            duration_ticks=V2SPEC["duration_ticks"][d][u],offset=conf["offset"],sector=sector,
            force_n=float(strength),force=force.tolist(),command=cmd,delay=int(rng.integers(15,36)),
            push_target=int(rng.integers(111,143))))
    seeds={x["seed"] for x in plan}
    cells=Counter((x["direction"],x["mu_bin"],x["duration_ticks"]) for x in plan)
    strata=Counter((x["direction"],x["band"],x["phase"]) for x in plan)
    require(len(plan)==len(seeds)==len({x["group"] for x in plan})==200 and seeds.isdisjoint(prior),"overlap")
    require(set(cells).isdisjoint(old_cells) and len(cells)==10 and set(cells.values())=={20},"held combinations")
    require(len(strata)==50 and set(strata.values())=={4},"coverage")
    path=OUT/"holdout_design.json"
    if path.exists():
        require(plan==read_json(path),"design drift")
    else:
        write_json(path,plan)
    write_csv(OUT/"holdout_strata.csv",[dict(direction=d,mu_bin=m,ticks=t,groups=n)
                                       for (d,m,t),n in sorted(cells.items())])
    return dict(groups=len(plan),trajectories_planned=4*len(plan),simulated=0,
                old_cells=len(old_cells),new_cells=len(cells),cell_overlap=0,seed_overlap=0,
                previous_seeds=len(prior),design=digest(path))


def coverage(split):
    d=inputs(split)
    ix,valid=six_indices(d)
    # Check that raw timestamps actually exist for every valid target, including
    # fractional terminal substeps. Load training and validation episodes only.
    source={v:{r["trajectory_id"]:r for r in csv_rows(p/"splits.csv") if r["split"]==split}
            for v,p in (("v1",V1),("v2",V2))}
    off=0
    for n,row in enumerate(d.rows):
        v=row["version"]
        rec=source[v][row["id"]]
        path=(V1 if v=="v1" else V2)/rec["file"]
        verify(path,rec["sha256"])
        with np.load(path) as z:
            times=z["time_s"]
        require(round(times[-1]*1000)==row["last_ms"],"terminal time")
        off+=int(row["last_ms"]%20!=0)
        lo,hi=np.searchsorted(d.ep,[n,n+1])
        anchor=d.tick[lo:hi]
        pos=anchor[:,None]+STEPS
        present=pos<len(times)
        actual=np.where(present,pos,anchor[:,None])
        ok=present&(np.abs(times[actual]-times[anchor,None]-.02*np.asarray(STEPS))<1e-8)
        require(np.array_equal(ok,valid[lo:hi]) and np.array_equal(
                np.where(ok,pos,anchor[:,None])+row["start"],ix[lo:hi]),"target mismatch")
    def attr(k):
        return np.array([x[k] for x in d.rows])[d.ep]
    lead=attr("onset")-d.tick*20
    lp=(attr("arm")=="LP")&(attr("direction")=="down")
    event=(lead>0)
    near=event&(lead<=100)
    rows=[]
    for group,cond in (("all",np.ones(len(lead),bool)),("event_1s",event&(lead<=1000)),
                       ("pre200",event&(lead<=200)),("pre100",near),("LP_down_pre100",lp&near),
                       ("LP_down_post_to_event",lp&event&(d.tick*20>attr("impact"))),
                       ("impact_fast_pre100",near&(attr("impact")>=0)&(attr("onset")-attr("impact")<=200))):
        mask=valid[cond]
        for h,step in enumerate(STEPS):
            count=int(mask[:,h].sum())
            rows.append(dict(split=split,group=group,ms=step*20,anchors=int(cond.sum()),valid=count,
                       fraction=count/int(cond.sum()) if cond.any() else None,
                       trajectories=len(np.unique(d.ep[cond])),supervised_trajectories=len(np.unique(d.ep[cond&valid[:,h]])),
                       at_or_after_onset=int(np.sum(cond&event&(lead<=20*step)&valid[:,h]))))
    return rows,dict(tracks=len(d.rows),anchors=len(d.y),fractional_tails=off,
        all_positions_checked=int(valid.size),extra_anchors=int((valid[:,:3].any(1)&~valid[:,3:].any(1)).sum()),
        no_target=int((~valid.any(1)).sum()),lp_down_events_without_sampled_post_window=sum(
            row["arm"]=="LP" and row["direction"]=="down" and row["onset"]>=0 and not np.any(
            (d.ep==j)&(d.tick*20>row["impact"])) for j,row in enumerate(d.rows)))


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    report=dict(utc=utc(),holdout=proposal())
    rows=[]
    for split in ("train","validation"):
        part,summary=coverage(split)
        rows.extend(part)
        report[split]=summary
        print(utc(),split,summary,flush=True)
    write_csv(OUT/"coverage.csv",rows)
    report["coverage"]=digest(OUT/"coverage.csv")
    write_json(OUT/"audit.json",report)
    print(report["holdout"])


if __name__=="__main__":
    main()
