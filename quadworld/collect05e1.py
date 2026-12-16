"""Exploratory paired A1 simulation. Each reset block contains all four interventions."""
from concurrent.futures import ProcessPoolExecutor
from itertools import product
from hashlib import sha256
from pathlib import Path
from time import perf_counter
import argparse
import platform
import numpy as np
import torch
import mujoco
from .collect02 import A1, load_config, disturbance_evidence, canonical, file_hash
from .alarm05 import read_json,write_json,write_csv,require,verify,utc,DATA,csv_rows

ROOT=Path("outputs/stage05e1")
CONFIG=Path("configs/stage05e1.json")
SPEC=read_json(CONFIG)


def design():
    rng=np.random.default_rng(SPEC["design_seed"])
    plan=[]
    for j,(direction,level,phase) in enumerate(product(["horizontal","down"],range(5),range(5))):
        g=f"m{j+1:02}"
        seed=SPEC["seed_base"]+j
        r=np.random.default_rng(np.random.SeedSequence([seed,5,1]))
        azimuth=2*np.pi*((level*2+phase)%5+r.random())/5
        mag=r.uniform(*SPEC[direction+"_bands_n"][level])
        theta=np.deg2rad(r.uniform(0,10)) if direction=="down" else np.pi/2
        force=[mag*np.sin(theta)*np.cos(azimuth),mag*np.sin(theta)*np.sin(azimuth),
               -mag*np.cos(theta) if direction=="down" else 0.]
        cmd=[r.uniform(.35,.9),r.uniform(-.08,.08),r.uniform(-.7,.45)]
        if (level+phase)%5==0:
            cmd[1:]=[0.,0.]
        mu=np.exp(r.uniform(*np.log(SPEC["mu_range"])))
        plan.append(dict(group=g,seed=seed,direction=direction,band=level+1,
                         phase=SPEC["phase_centers"][phase],force_n=mag,force=force,mu=mu,command=cmd,
                         delay=int(r.integers(15,36)),push_target=int(r.integers(111,143))))
    return [plan[j] for j in rng.permutation(len(plan))]


def phase_time(a,plan):
    # Remove isolated contact bounces, use complete consecutive left-fore strides.
    support=np.convolve(a['foot_contact'][:,0].astype(int),np.ones(5),"same")>=3
    start=np.where(~support[:-1]&support[1:])[0]+1
    options=[]
    for first,last in zip(start,start[1:]):
        if 19<=last-first<=44:
            tick=round(first+plan['phase']*(last-first))
            if 75<=tick-plan["delay"]<=130:
                options.append((abs(tick-plan['push_target']),int(tick),int(first),int(last)))
    require(len(options)>0,("no phase",plan["group"],start))
    _,p,a,b=min(options)
    return dict(push_tick=p,low_tick=p-plan['delay'],left_start=a,left_end=b,actual_phase=(p-a)/(b-a))


def initialize(settings,dest):
    global SIM,FR,DEST
    SIM,FR,DEST=A1(),settings,dest
    require(SIM.control_dt==.02 and SIM.physics_dt==.005,"period")


def run(case):
    sim=SIM
    sim.reset(case['seed'],FR['joint_jitter_rad'])
    require(not np.any(sim.history) and not np.any(sim.last_action) and
            not np.any(sim.data.ctrl) and not np.any(sim.data.xfrc_applied) and
            np.array_equal(sim.model.geom_friction,sim.original_friction),"reset")
    a,b,term,ctrl=sim.run(case,FR,FR['reference_height_m'])
    require(term!="system_anomaly" and np.isfinite(a['input_45']).all(),"run")
    np.testing.assert_array_equal(a['input_45'][1:,30:42],a['act_action_12'])
    return a,b,term,ctrl


def compare(a,b,n):
    for field in ("qpos","qvel","input_45","foot_contact","roll_pitch_deg","height_m","time_s",
                  "act_policy_input_270","act_policy_raw_12","act_action_12"):
        require(len(a[field])>n and len(b[field])>n and np.array_equal(a[field][:n+1],b[field][:n+1]),field)
    for field in ("sim_height_m","sim_ctrl_nm","sim_actual_nm","sim_foot_contact_mu"):
        require(np.array_equal(a[field][:4*n],b[field][:4*n],equal_nan=True),field)


def block(plan):
    tic=perf_counter()
    g=plan["group"]
    cases={}
    rows=[]
    for arm in SPEC["conditions"]:
        effects=[]
        if "L" in arm:
            effects.append(dict(kind="low_friction",start_s=low/50,duration_s=SPEC["friction_duration_ticks"]/50,
                                sliding_mu=plan["mu"]))
        if "P" in arm:
            effects.append(dict(kind="push",start_s=push/50,duration_s=SPEC["duration_ticks"]/50,
                                force_world_n=plan["force"]))
        case=dict(kind={"N":"normal","P":"push","L":"low_friction","LP":"unknown_combination"}[arm],
                  command=plan["command"],seed=plan["seed"],effects=effects)
        a,b,term,ctrl=run(case)
        if arm=="N":
            timing=phase_time(a,plan)
            low,push=timing["low_tick"],timing["push_tick"]
            require(abs(timing["actual_phase"]-plan["phase"])<=.03,"phase")
        require(len(a["input_45"])>push and (b.onset is None or b.onset>push/50),"timing support")
        evidence=disturbance_evidence(a,case,SIM)
        require(evidence["passed"],"intervention")
        if arm!="N":
            compare(cases["N"],a,low)
        if arm in ("P","LP"):
            compare(cases[arm[:-1] or "N"],a,push)
        ticks=a["sim_control_index"]
        mask=(ticks>=low)&(ticks<low+SPEC["friction_duration_ticks"])
        contact=a['sim_foot_contact_mu']
        mu=np.where(mask & ("L" in arm),plan["mu"],SPEC["normal_contact_mu"])
        np.testing.assert_allclose(contact[np.isfinite(contact)],
            np.broadcast_to(mu[:,None],contact.shape)[np.isfinite(contact)],rtol=0,atol=1e-12)
        observed=contact[mask]
        require(np.isfinite(observed).any(),"foot contact")
        active=(ticks>=push)&(ticks<push+SPEC["duration_ticks"])
        f=a["sim_wrench_world"][:,:3]
        expected=np.outer(active,plan['force']) if 'P' in arm else np.zeros_like(f)
        np.testing.assert_array_equal(f,expected)
        count=int(active.sum()) if 'P' in arm else 0
        require(count==0 or count==32 or term=='physical_instability',"truncated push")
        key=g+"_"+arm
        path=DEST/"trajectories"/(key+".npz")
        # Keep the original frame-level masks; avoid duplicated controller inputs and future vectors.
        np.savez_compressed(path,**{k:v for k,v in a.items() if k not in {"act_policy_input_270","future_state_30"}})
        row=dict(group=g,arm=arm,id=key,seed=plan["seed"],direction=plan["direction"],band=plan["band"],
                 phase=plan["phase"],**timing,command=plan["command"],force_vector_n=plan["force"],
                 force_n=plan["force"],planned_mu=plan["mu"],contact_mu=float(np.nanmedian(observed)),
                 contact_samples=int(np.isfinite(observed).sum()),contact_at_push=a["foot_contact"][push].astype(int).tolist(),
                 impulse_ns=float(np.linalg.norm(f.sum(axis=0))*.005),push_substeps=count,
                 initial_hash=sha256(a['qpos'][0].tobytes()+a['qvel'][0].tobytes()).hexdigest(),
                 controls=ctrl,termination=term,onset=b.onset,confirmed=b.confirmed,cause=b.cause,
                 seconds=float(a['time_s'][-1]),trajectory=path.relative_to(DEST).as_posix(),sha256=file_hash(path))
        rows.append(row)
        cases[arm]=a
    # Recheck the baseline after the most perturbed trajectory in the first design block.
    if g=="m01":
        sample=run(dict(case,kind="normal",effects=[]))[0]
        for name,v in cases["N"].items():
            require(np.array_equal(sample[name],v,equal_nan=True),name)
    return dict(group=g,rows=rows,wall_s=perf_counter()-tic,reset_replay=(g=="m01"))


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--probe",action="store_true")
    parser.add_argument("--workers",type=int,default=6)
    args=parser.parse_args()
    root=ROOT/("probe" if args.probe else "matched")
    _,fr,h=load_config(Path("configs/stage02.json"))
    require(fr==read_json(DATA/"config.json")["frozen"] and h==read_json(DATA/"config.json")["frozen_hashes"],"V1")
    plan=design()
    seeds={q['seed'] for q in plan}
    require(len(seeds)==50 and seeds.isdisjoint(int(r["seed"]) for r in csv_rows(DATA/"splits.csv")),"seed overlap")
    if args.probe:
        plan=[dict(t,seed=SPEC['seed_base']+1000+j) for j,t in enumerate(sorted(plan,key=lambda r:r["group"])) if j in (0,49)]
    else:
        require(read_json(ROOT/"probe/verified.json")["passed"],"probe")
    require(not root.exists(),str(root))
    (root/"trajectories").mkdir(parents=True)
    write_json(root/"design.json",dict(spec=SPEC,plan=plan,stage01=h,created=utc(),python=platform.python_version(),
                                       torch=torch.__version__,numpy=np.__version__,mujoco=mujoco.__version__))
    tic=perf_counter()
    rows=[]
    with ProcessPoolExecutor(max_workers=args.workers,initializer=initialize,initargs=(fr,root)) as pool:
        with (root/"collection.jsonl").open("w",encoding="utf8",buffering=1) as log:
            for out in pool.map(block,plan):
                log.write(canonical(dict(**out,utc=utc()))+"\n")
                rows.extend(out['rows'])
                print(utc(),out["group"],len(rows),"trajectories",round(perf_counter()-tic,2),flush=True)
    require(len(rows)==4*len(plan) and len({x["initial_hash"] for x in rows})==len(plan),"size")
    write_csv(root/"manifest.csv",rows)
    checks=dict(passed=True,blocks=len(plan),trajectories=len(rows),controls=sum(r["controls"] for r in rows),
                all_pre_histories_identical=True,reset_replay=True,all_contacts_verified=True,all_wrenches_verified=True,
                truncated=sum(0<r["push_substeps"]<32 for r in rows),wall_s=perf_counter()-tic,
                workers=args.workers,manifest=file_hash(root/"manifest.csv"),design=file_hash(root/"design.json"))
    write_json(root/"verified.json",checks)
    print(checks,flush=True)


if __name__=="__main__":
    main()
