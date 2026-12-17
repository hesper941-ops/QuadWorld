"""Recompute V2 boundaries from physics and build the stage 02 lazy-loader format."""
from hashlib import sha256
from pathlib import Path
import numpy as np
import shutil
from .alarm05 import DATA, read_json, csv_rows, digest, verify, write_csv, write_json, utc, require
from .data02 import RolloutWindows, statistics
from .labels import classify, Boundary
from .design05e2 import ROOT, DATA2 as M, SPEC, SPLITS, allocation
from .score05e2 import manifest


def main():
    print(utc(),"audit started",flush=True)
    rows=manifest()
    plan={x["group"]:x for x in allocation()[0]}
    conf=read_json("configs/stage01.json")
    require(conf==read_json(M/"config.json")["frozen"],"frozen configuration")
    boundary=conf["boundary"]
    offsets=[0]
    index, quality, splits, counts, moments = [],[],[],[],[]
    event_count=0
    changed=0
    hashes=set()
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
        friction=(ticks>=low)&(ticks<low+SPEC['friction_duration_ticks'])&("L" in arm)
        active=(ticks>=push)&(ticks<push+expected['duration_ticks'])&("P" in arm)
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

        require(int(r["push_substeps"])==active.sum() and int(r["duration_ticks"])==expected["duration_ticks"],"duration")
        require(np.isclose(float(r["impulse_ns"]),np.linalg.norm(a["sim_wrench_world"][:,:3].sum(0))*.005),"impulse")
        require(float(r["planned_mu"])==expected["mu"] and float(r["force_n"])==expected["force_n"],"parameters")
        require(r["id"]==g+"_"+arm and int(r["band"])==expected["band"] and int(r["mu_bin"])==expected["mu_bin"],"identity")
        require(r["termination"]==("physical_instability" if b.onset is not None else "normal_timeout"),"termination flag")
        require(b.confirmed==(float(r["confirmed"]) if r["confirmed"] else None),"confirmation")
        x,t=a["input_45"],a["time_s"]
        require(x.shape==(int(r["controls"])+1,45) and np.isfinite(x).all(),"finite")
        np.testing.assert_allclose(t, np.minimum(np.arange(x.shape[0])*.02,n*.005),rtol=0,atol=1e-8)
        np.testing.assert_array_equal(x[1:,30:42],a["act_action_12"])
        require(not x[0,30:42].any() and not a["sim_wrench_world"][:4*low].any(),"reset")
        grid=np.isclose(t*50,np.rint(t*50),atol=1e-7,rtol=0)
        np.testing.assert_array_equal(grid,a["on_control_grid"])
        label,valid,eligible,_,sm=classify(t,grid,x[:,:30],b,[.2,.5,1.],25)
        for k,v in (("label",label),("label_valid",valid),("history_eligible",eligible),("future_state_valid",sm)):
            np.testing.assert_array_equal(a[k],v)
        # Independent integer-tick reconstruction of eligibility, targets and censoring.
        phys=np.rint(t*200).astype(int)
        cutoff=round(b.onset*200) if b.onset is not None else None
        tail=round(b.run_start*200) if cutoff is None and b.run_start is not None else None
        history=grid & (np.arange(len(t))>=24) & (phys<(cutoff or tail or n+1))
        np.testing.assert_array_equal(history,eligible)
        future=phys[:,None]+[40,100,200]
        at=np.arange(len(t))[:,None]+[10,25,50]
        np.testing.assert_array_equal(sm,history[:,None]&(future<=n))
        state=np.where(sm,at,-1).astype(np.int32)
        np.testing.assert_array_equal(phys[state[sm]],future[sm])
        possible=history[:,None]&((future<=n)&(future<(tail or n+1)) if cutoff is None else True)
        y=np.where(possible,(future>=(cutoff or n+1)).astype(np.int8),np.int8(-1))
        np.testing.assert_array_equal(y,np.where(history[:,None],label,-1))
        event=int(b.onset is not None)
        event_count+=event
        np.testing.assert_array_equal((y==1).sum(0),np.array([10,25,50])*event)
        index.append(dict(label=y,label_valid=y>=0,history_eligible=history,future_state_valid=sm,future_state_index=state))
        offsets.append(offsets[-1]+len(t))
        h=sha256(a['qpos'][0].tobytes()+a['qvel'][0].tobytes()).hexdigest()
        require(h==r["initial_hash"],"initial hash")
        if arm=="N":
            require(h not in hashes,"duplicate initial state")
            hashes.add(h)
            matched={}
            touchdown=np.convolve(a["foot_contact"][:,0].astype(int),np.ones(5),"same")>=3
            strikes=np.flatnonzero(~touchdown[:-1]&touchdown[1:])+1
            require((int(r["left_start"]),int(r["left_end"])) in list(zip(strikes,strikes[1:])),"phase")
        matched[arm]=a
        for other,limit in ([("N",low)] if arm!="N" else [])+([("N" if arm=="P" else "L",push)] if "P" in arm else []):
            for field in ("input_45","act_action_12","qpos","qvel","foot_contact"):
                np.testing.assert_array_equal(a[field][:limit+1],matched[other][field][:limit+1])
        if arm=="LP":
            changed+=int(not np.array_equal(a["foot_contact"][push],matched["P"]["foot_contact"][push]))
        info=dict(raw_index=i,trajectory_id=r["id"],source_group=g,split=r["split"],arm=arm,direction=r["direction"])
        splits.append(dict(**info,seed=r["seed"],file=r["trajectory"],sha256=r["sha256"],
            event_onset_s=r["onset"],event_confirmed_s=r["confirmed"],
            event_cause=r["cause"],kind=dict(N="normal",L="low_friction",P="push",LP="matched_combination")[arm],
            outcome="instability" if event else ("normal" if arm=="N" else "disturbed_stable"),
            termination=r["termination"],control_updates=r["controls"]))
        anchors=np.flatnonzero((y>=0).any(1))
        stride=SPEC["train_stride"] if r["split"]=="train" else 1
        phase=int.from_bytes(sha256(r["id"].encode()).digest()[:4],"little")%stride
        sampled=anchors[phase::stride]
        require(not event or (y[sampled]==1).any(0).all(),"lost event")
        quality.append(dict(**info,event=event,samples=int(finite.sum()),force_steps=int(active.sum()),anchors=len(anchors),
            phase_error=abs(float(r["actual_phase"])-expected["phase"]),off_grid=int((~grid).sum()),
            short_history=24,after_onset=int((grid & (phys>=(cutoff or n+1))).sum()),
            censored=int((history&~(y>=0).any(1)).sum()),sampled=len(sampled),passed=True))
        moments.append(dict(**info,band=expected["band"],mu_bin=expected["mu_bin"],mu=expected["mu"],
            phase=expected["phase"],duration_ms=20*expected["duration_ticks"],force_n=expected["force_n"],
            event=event,cause=r["cause"],delay_ms=cutoff*5-20*push if event else None,
            pre_height_m=a["height_m"][push-1],pre_omega=np.linalg.norm(x[push-1,3:6]),
            post40_height_m=a["height_m"][push+2],max_tilt_deg=np.abs(a["sim_roll_pitch_deg"]).max(),
            speed_mps=np.linalg.norm(a["body_linear_mps"][push-1,:2]),actual_impulse_ns=r["impulse_ns"]))
        for mode,w in (("full",anchors),("protocol",sampled)):
            for j,step in enumerate((10,25,50)):
                m=sm[w,j]
                counts.append(dict(**info,mode=mode,step=step,anchors=len(w),positive=int((y[w,j]==1).sum()),
                    negative=int((y[w,j]==0).sum()),invalid=int((y[w,j]<0).sum()),state=int(m.sum()),
                    positive1=int((y[w,2]==1).sum()),state_positive1=int((m&(y[w,2]==1)).sum())))
        if (i+1)%100==0:
            print(utc(),i+1,"checked",flush=True)
    require(len(hashes)==250 and len({x['sha256'] for x in splits})==1000,"distinct raw")
    require(hashes.isdisjoint(x["initial_hash"] for x in csv_rows(Path("stage05e1/matched/manifest.csv"))),"prior")
    write_csv(M/"splits.csv",splits)
    write_csv(ROOT/"checks_by_track.csv",quality)
    write_csv(ROOT/"window_counts.csv",counts)
    write_csv(ROOT/"motion.csv",moments)
    np.savez_compressed(M/"targets.npz",episode_offsets=offsets,episode_ids=[x["trajectory_id"] for x in splits],
                        **{k:np.concatenate([z[k] for z in index]) for k in index[0]})
    shutil.copyfile(DATA/"normalization.json",M/"normalization.json")
    for split in SPLITS:
        seq=RolloutWindows(M,split)
        tree=RolloutWindows(M,split,"stats")
        scaled=RolloutWindows(M,split,normalize=True)
        require(len(seq)==sum(r["anchors"] for r in quality if r["split"]==split),"anchors")
        for i in np.linspace(0,len(seq)-1,12,dtype=int):
            item=seq[i]
            np.testing.assert_array_equal(tree.inputs(i),statistics(item["x"]))
            require(np.isfinite(scaled.inputs(i)).all() and item["x"].shape==(25,45),"reader")
            require(np.isfinite(item["target_state"]).all(1).tolist()==item["target_state_valid"].tolist(),"masked")
    paths=[M/n for n in ("targets.npz","normalization.json","splits.csv","manifest.csv","config.json","verified.json")]
    paths.extend(ROOT/n for n in ("checks_by_track.csv","window_counts.csv","motion.csv","allocation.json"))
    report=dict(end=utc(),passed=True,rows=len(rows),events=event_count,hashes=len(hashes),foot_changes=changed,
                max_phase_error=max(x["phase_error"] for x in quality),sample_checks=36,
                files={p.relative_to(ROOT).as_posix():digest(p) for p in paths})
    write_json(ROOT/"quality.json",report)
    print(utc(),"done",len(rows),event_count,changed)


if __name__=="__main__":
    main()
