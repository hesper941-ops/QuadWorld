"""Standalone check of the four-arm experiment from archived arrays, without model loading."""
from collections import Counter
from pathlib import Path
import json
import numpy as np
from .alarm05 import (MODELS,SEEDS,read_json,csv_rows,digest,verify,write_csv,write_json,utc,require)
from .labels import classify, Boundary

ROOT=Path("outputs/stage05e1")
M=ROOT/"matched"


def main():
    info=read_json(M/"verified.json")
    verify(M/"manifest.csv",info["manifest"])
    verify(M/"design.json",info["design"])
    design=read_json(M/"design.json")
    plan={r["group"]:r for r in design["plan"]}
    spec=design["spec"]
    require(spec==read_json("configs/stage05e1.json"),"spec")
    verify(Path("stage05/frozen.json"),spec["stage05_seal"])
    cut={(r["model"],r["seed"]):r["threshold"] for r in read_json("stage05/frozen.json")["models"]}
    v1=read_json("stage02/dataset/delivery_checks.json")
    verify(Path("stage02/dataset/splits.csv"),v1["sha256"]["splits.csv"])
    v1seeds={int(r['seed']) for r in csv_rows(Path("stage02/dataset/splits.csv"))}
    require(len(plan)==len({r['seed'] for r in plan.values()})==50 and
            all(r["seed"] not in v1seeds for r in plan.values()),"new seeds")
    require(len({(r['direction'],r['band'],r['phase']) for r in plan.values()})==50,"strata")
    digest05=read_json(ROOT/"analysis.json")
    for n,h in digest05["files"].items():
        verify(ROOT/(n+".csv"),h)
    scores={}
    shared={}
    for name in ("trees","sequence"):
        f=ROOT/(name+".npz")
        log=read_json(ROOT/(name+".json"))
        verify(f,log["sha256"])
        require(log["seal"]==spec["stage05_seal"] and log["manifest"]==info["manifest"],"inference provenance")
        with np.load(f) as z:
            for k in z.files:
                if k in ("tick","episode","label"):
                    np.testing.assert_array_equal(z[k],shared.setdefault(k,z[k]))
                else:
                    scores[k]=z[k]
    t,e,Y=shared["tick"],shared["episode"],shared["label"]
    require(len(scores)==21 and set(e)==set(range(200)),"predictions")
    alarms={}
    for a in csv_rows(ROOT/"alarms.csv"):
        alarms.setdefault((a["model"],int(a["seed"]),a["id"]),[]).append(int(a["tick"]))
    table={(v['model'],int(v['seed']),v["id"]):v for v in csv_rows(ROOT/"episodes.csv")}
    checks=[]
    rows=csv_rows(M/"manifest.csv")
    require(len(rows)==200 and len(table)==4200,"row counts")
    conf=read_json("configs/stage01.json")
    boundary=conf["boundary"]
    matched={}
    fresh=0
    for i,r in enumerate(rows):
        g,arm=r['group'],r['arm']
        expected=plan[g]
        path=M/r["trajectory"]
        verify(path,r["sha256"])
        with np.load(path) as z:
            a={k:z[k] for k in z.files}
        np.testing.assert_array_equal(a["input_45"][:,42:],np.tile(np.float32(expected["command"]),(len(a["time_s"]),1)))
        require(int(r['seed'])==expected['seed'] and r["direction"]==expected['direction'],"plan")
        push,low=int(r["push_tick"]),int(r["low_tick"])
        require(push-low==expected["delay"] and push==round(int(r["left_start"])+expected["phase"]*
                (int(r["left_end"])-int(r["left_start"]))),"schedule")
        n=len(a["sim_end_s"])
        ticks=np.arange(n)//4
        np.testing.assert_array_equal(ticks,a["sim_control_index"])
        np.testing.assert_allclose(a["sim_end_s"],(np.arange(n)+1)*.005,rtol=0,atol=1e-9)
        friction=(ticks>=low)&(ticks<low+120)&("L" in arm)
        active=(ticks>=push)&(ticks<push+8)&("P" in arm)
        np.testing.assert_array_equal(a["sim_effect_mask"],2*friction+active)
        np.testing.assert_array_equal(a["sim_wrench_world"][:,:3],np.outer(active,expected["force"]))
        require(not a["sim_wrench_world"][:,3:].any(),"torque")
        contact=a['sim_foot_contact_mu']
        applied=np.where(friction,expected["mu"],.8)
        finite=np.isfinite(contact)
        np.testing.assert_allclose(contact[finite],np.repeat(applied[:,None],4,axis=1)[finite],atol=1e-12,rtol=0)
        require(np.any(finite[(ticks>=low)&(ticks<push)]),"no actual pre-push contact")
        b=Boundary(boundary['angle_deg'],conf["reference_height_m"]*boundary["height_fraction"],boundary["duration_s"])
        for args in zip(a["sim_end_s"],a["sim_height_m"],a["sim_roll_pitch_deg"],a["sim_trunk_contact"]):
            b.update(*args)
            if b.onset is not None:
                break
        require(b.onset==(float(r['onset']) if r['onset'] else None) and b.cause==(r['cause'] or None),"onset")
        require((b.confirmed is None and n==1200) or b.confirmed==a["sim_end_s"][-1],"termination")
        label,valid,eligible,_,_=classify(a["time_s"],a["on_control_grid"],a["input_45"][:,:30],b,[.2,.5,1.],25)
        np.testing.assert_array_equal(a["label"],label)
        sel=np.flatnonzero(e==i)
        np.testing.assert_array_equal(t[sel],np.flatnonzero(eligible&valid.any(1)))
        np.testing.assert_array_equal(Y[sel],label[t[sel]])
        if arm=="N":
            matched={}
            touchdown=np.convolve(a["foot_contact"][:,0].astype(int),np.ones(5),"same")>=3
            strikes=np.flatnonzero(~touchdown[:-1]&touchdown[1:])+1
            require((int(r["left_start"]),int(r["left_end"])) in list(zip(strikes,strikes[1:])),"phase")
        matched[arm]=(a,sel)
        differences=[]
        for other,limit in ([("N",low)] if arm!="N" else [])+([("N" if arm=="P" else "L",push)] if "P" in arm else []):
            ref,ix=matched[other]
            for field in ("input_45","act_action_12","qpos","qvel","foot_contact"):
                np.testing.assert_array_equal(a[field][:limit+1],ref[field][:limit+1])
            for values in scores.values():
                d=np.abs(values[sel[t[sel]<=limit]]-values[ix[t[ix]<=limit]]).max()
                differences.append(d)
        require(max(differences,default=0)<1e-4,"risk before intervention")
        sel=sel[Y[sel,2]>=0]
        for (m,s),threshold in cut.items():
            v=scores[f"{m}_{s}"][sel,2]
            run=0
            actual=[]
            for j,(tick,value) in enumerate(zip(t[sel],v)):
                if j and t[sel[j-1]]+1!=tick:
                    run=0
                run=run+1 if value>=threshold else 0
                if run==3:
                    actual.append(int(tick))
            key=(m,s,r['id'])
            require(actual==alarms.get(key,[]),"alarm ticks")
            leads=[round((b.onset-u/50)*1000,4) for u in actual if b.onset is not None and
                   0<round(b.onset-u/50,8)<=1]
            entry=table[key]
            require(float(entry["threshold"])==threshold and
                    int(entry["false_alarms"])==len(actual)-len(leads) and
                    (float(entry['lead_ms']) if entry['lead_ms'] else None)==(leads[0] if leads else None),"lead")
            fresh+=len(actual)
        checks.append(dict(id=r["id"],group=g,arm=arm,contact_samples=int(finite.sum()),
            samples_before_push=int(finite[(ticks>=low)&(ticks<push)].sum()),applied_steps=int(active.sum()),
            completed_push=int(active.sum()==32) if "P" in arm else None,
            max_score_difference=float(max(differences,default=0)),onset=b.onset,passed=True))
    write_csv(ROOT/"checks_by_track.csv",checks)
    result=dict(passed=True,utc=utc(),blocks=50,tracks=len(checks),all_new_seeds=True,
                pre_score_max=max(r['max_score_difference'] for r in checks),alerts=fresh,model_tracks=len(table),
                windows=len(t),counts=dict(Counter(r['arm'] for r in checks)),hash=digest(ROOT/"analysis.json"))
    write_json(ROOT/"checks.json",result)
    print(result)


if __name__=="__main__":
    main()
