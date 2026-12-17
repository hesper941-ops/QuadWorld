"""Collect the preallocated V2 blocks without outcome-dependent replacement."""
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
from pathlib import Path
from time import perf_counter
import argparse
import platform
import numpy as np
import torch
import mujoco
from .collect02 import load_config, disturbance_evidence, canonical, file_hash
from . import collect05e1 as sim
from .collect05e1 import run, compare, phase_time
from .alarm05 import (read_json, write_json, write_csv, require, verify, utc, DATA, digest)
from .design05e2 import SPEC, ROOT, DATA2, allocation


def block(plan):
    tic=perf_counter()
    record=sim.DEST/"blocks"/(plan["group"]+".json")
    if record.exists():
        old=read_json(record)
        for r in old["rows"]:
            verify(sim.DEST/r["trajectory"],r["sha256"])
        return old
    g=plan["group"]
    cases={}
    rows=[]
    for arm in SPEC["conditions"]:
        effects=[]
        if "L" in arm:
            effects.append(dict(kind="low_friction",start_s=low/50,duration_s=SPEC["friction_duration_ticks"]/50,
                                sliding_mu=plan["mu"]))
        if "P" in arm:
            effects.append(dict(kind="push",start_s=push/50,duration_s=plan["duration_ticks"]/50,
                                force_world_n=plan["force"]))
        case=dict(kind={"N":"normal","P":"push","L":"low_friction","LP":"unknown_combination"}[arm],
                  command=plan["command"],seed=plan["seed"],effects=effects)
        a,b,term,ctrl=run(case)
        if arm=="N":
            timing=phase_time(a,plan)
            low,push=timing["low_tick"],timing["push_tick"]
            require(abs(timing["actual_phase"]-plan["phase"])<=.03,"phase")
        require(len(a["input_45"])>push and (b.onset is None or b.onset>push/50),"timing support")
        evidence=disturbance_evidence(a,case,sim.SIM)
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
        active=(ticks>=push)&(ticks<push+plan["duration_ticks"])
        f=a["sim_wrench_world"][:,:3]
        expected=np.outer(active,plan['force']) if 'P' in arm else np.zeros_like(f)
        np.testing.assert_array_equal(f,expected)
        count=int(active.sum()) if 'P' in arm else 0
        require(count==0 or count==4*plan["duration_ticks"] or term=='physical_instability',"truncated push")
        key=g+"_"+arm
        path=sim.DEST/"trajectories"/(key+".npz")
        # Keep the original frame-level masks; avoid duplicated controller inputs and future vectors.
        np.savez_compressed(path,**{k:v for k,v in a.items() if k not in {"act_policy_input_270","future_state_30"}})
        row=dict(group=g,arm=arm,id=key,seed=plan["seed"],direction=plan["direction"],band=plan["band"],
                 phase=plan["phase"],**timing,command=plan["command"],force_vector_n=plan["force"],
                 force_n=plan["force_n"],split=plan["split"],duration_ticks=plan["duration_ticks"],mu_bin=plan["mu_bin"],planned_mu=plan["mu"],contact_mu=float(np.nanmedian(observed)),
                 contact_samples=int(np.isfinite(observed).sum()),contact_at_push=a["foot_contact"][push].astype(int).tolist(),
                 impulse_ns=float(np.linalg.norm(f.sum(axis=0))*.005),push_substeps=count,
                 initial_hash=sha256(a['qpos'][0].tobytes()+a['qvel'][0].tobytes()).hexdigest(),
                 controls=ctrl,termination=term,onset=b.onset,confirmed=b.confirmed,cause=b.cause,
                 seconds=float(a['time_s'][-1]),trajectory=path.relative_to(sim.DEST).as_posix(),sha256=file_hash(path))
        rows.append(row)
        cases[arm]=a
    # Recheck the baseline after the most perturbed trajectory in a fixed block.
    if g in ("v001","probe01"):
        sample=run(dict(case,kind="normal",effects=[]))[0]
        for name,v in cases["N"].items():
            require(np.array_equal(sample[name],v,equal_nan=True),name)
    result=dict(group=g,rows=rows,wall_s=perf_counter()-tic,reset_replay=(g in ("v001","probe01")),utc=utc())
    write_json(record,result)
    return result


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--probe",action="store_true")
    parser.add_argument("--workers",type=int,default=8)
    parser.add_argument("--resume",action="store_true")
    args=parser.parse_args()
    full,probe=allocation()
    root=ROOT/"probe" if args.probe else DATA2
    plan=probe if args.probe else full
    if not args.probe:
        require(read_json(ROOT/"probe/verified.json")["passed"],"probe")
    _,fr,h=load_config(Path("configs/stage02.json"))
    original=read_json(DATA/"config.json")
    require(fr==original["frozen"] and h==original["frozen_hashes"],"V1")
    lock=digest(ROOT/"allocation.json")
    if args.resume:
        require(read_json(root/"config.json")["allocation"]==lock and not (root/"verified.json").exists(),"resume")
    else:
        root.mkdir()
        (root/"trajectories").mkdir()
        (root/"blocks").mkdir()
        write_json(root/"config.json",dict(frozen=fr,frozen_hashes=h,allocation=lock,
            started=utc(),python=platform.python_version(),numpy=np.__version__,torch=torch.__version__,
            mujoco=mujoco.__version__,workers=args.workers))
    tic=perf_counter()
    rows=[]
    with ProcessPoolExecutor(max_workers=args.workers,initializer=sim.initialize,initargs=(fr,root)) as pool:
        for out in pool.map(block,plan):
            rows.extend(out['rows'])
            print(utc(),out["group"],len(rows),"tracks",round(perf_counter()-tic,2),flush=True)
    require(len(rows)==4*len(plan) and len({r["initial_hash"] for r in rows})==len(plan),"size")
    require(all(r["push_substeps"]>0 for r in rows if "P" in r["arm"]),"no force")
    write_csv(root/"manifest.csv",rows)
    checks=dict(passed=True,allocation=lock,blocks=len(plan),trajectories=len(rows),controls=sum(r["controls"] for r in rows),
                all_pre_histories_identical=True,reset_replay=True,all_contacts_verified=True,all_wrenches_verified=True,
                truncated=sum(0<r["push_substeps"]<4*r['duration_ticks'] for r in rows),
                wall_s=perf_counter()-tic,workers=args.workers,resumed=args.resume,end=utc(),
                manifest=digest(root/"manifest.csv"),config=digest(root/"config.json"))
    write_json(root/"verified.json",checks)
    print(checks,flush=True)


if __name__=="__main__":
    main()
