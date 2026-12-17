"""Run the prespecified matched holdout after joint freeze, without outcome selection."""
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from time import perf_counter
import numpy as np
import torch
import mujoco
from .protocol05e4 import TEST,SEAL,DESIGN,frozen
from .collect05e2 import block,sim,load_config
from .alarm05 import DATA,read_json,write_json,write_csv,verify,require,digest,csv_rows,utc
from .labels import Boundary,classify


def validate(rows,plan,fr):
    frames,labels,states,ends,index=[],[],[],[],[]
    pos=0
    for i,r in enumerate(rows):
        p=plan[i//4]
        arm=r["arm"]
        require(r["group"]==p["group"] and r["seed"]==p["seed"] and
                arm==("N","L","P","LP")[i%4] and r["id"]==p["group"]+"_"+arm,"plan")
        path=TEST/r["trajectory"]
        verify(path,r["sha256"])
        with np.load(path) as z:
            a={k:z[k] for k in z.files}
        x,t=a["input_45"],a["time_s"]
        push,low=r["push_tick"],r["low_tick"]
        require(push-low==p["delay"] and abs(r["actual_phase"]-p["phase"])<=.03,"schedule")
        n=len(a["sim_end_s"])
        tick=np.arange(n)//4
        np.testing.assert_array_equal(a["sim_control_index"],tick)
        np.testing.assert_allclose(a["sim_end_s"],(np.arange(n)+1)*.005,atol=1e-9,rtol=0)
        friction=(tick>=low)&(tick<low+120)&("L" in arm)
        active=(tick>=push)&(tick<push+p["duration_ticks"])&("P" in arm)
        np.testing.assert_array_equal(a["sim_effect_mask"],2*friction+active)
        np.testing.assert_array_equal(a["sim_wrench_world"][:,:3],np.outer(active,p["force"]))
        mu=a["sim_foot_contact_mu"]
        finite=np.isfinite(mu)
        expect=np.where(friction,p["mu"],.8)
        np.testing.assert_allclose(mu[finite],np.broadcast_to(expect[:,None],mu.shape)[finite],atol=1e-12,rtol=0)
        require(finite[(tick>=low)&(tick<push)].any() and not a["sim_wrench_world"][:,3:].any(),"contact")
        b=fr["boundary"]
        event=Boundary(b["angle_deg"],fr["reference_height_m"]*b["height_fraction"],b["duration_s"])
        for v in zip(a["sim_end_s"],a["sim_height_m"],a["sim_roll_pitch_deg"],a["sim_trunk_contact"]):
            event.update(*v)
            if event.onset is not None:
                break
        require(event.onset==r["onset"] and event.confirmed==r["confirmed"] and
                (event.confirmed==a["sim_end_s"][-1] or (event.confirmed is None and n==1200)),"boundary")
        require(x.shape==(len(t),45) and np.isfinite(x).all(),"input")
        np.testing.assert_array_equal(x[:,42:],np.tile(np.float32(p["command"]),(len(t),1)))
        np.testing.assert_array_equal(x[1:,30:42],a["act_action_12"])
        np.testing.assert_allclose(t,np.minimum(np.arange(len(t))*.02,n*.005),atol=1e-8,rtol=0)
        grid=np.isclose(t*50,np.rint(t*50),atol=1e-7,rtol=0)
        y,valid,hist,_,mask=classify(t,grid,x[:,:30],event,[.2,.5,1.],25)
        for field,value in [("label",y),("label_valid",valid),("history_eligible",hist),("future_state_valid",mask)]:
            np.testing.assert_array_equal(a[field],value)
        anchors=np.flatnonzero(hist&valid.any(1))
        np.testing.assert_array_equal((y[anchors]==1).sum(0),np.array([10,25,50])*int(event.onset is not None))
        np.testing.assert_array_equal(mask[anchors],(anchors[:,None]+[10,25,50])*4<=n)
        if arm=="N":
            matched={}
            require(sim.phase_time(a,p)["push_tick"]==push,"phase")
        for other,end in ([("N",low)] if arm!="N" else [])+([("N" if arm=="P" else "L",push)] if "P" in arm else []):
            np.testing.assert_array_equal(matched[other][:end+1],x[:end+1])
        matched[arm]=x
        frames.append(x)
        labels.append(y[anchors])
        ends.append(pos+anchors)
        states.append(mask[anchors])
        index.append(dict(id=r["id"],group=p["group"],version="v2",arm=arm,split="independent_test",
            direction=p["direction"],impact=push*20 if "P" in arm else -1,
            low_start=low*20 if "L" in arm else -1,recovery=(low+120)*20 if "L" in arm and n>(low+120)*4 else -1,
            onset=round(event.onset*1000) if event.onset is not None else -1,start=pos,stop=pos+len(t),last_ms=n*5))
        pos+=len(t)
    write_json(TEST/"index.json",index)
    np.savez(TEST/"frames.npz",frames=np.concatenate(frames),ends=np.concatenate(ends),
             y=np.concatenate(labels),valid=np.concatenate(states))


def main():
    frozen()
    plan=read_json(DESIGN)
    require(len(plan)==200 and len(set(p["seed"] for p in plan))==200,"design")
    _,fr,h=load_config(Path("configs/stage02.json"))
    original=read_json(DATA/"config.json")
    require(fr==original["frozen"] and h==original["frozen_hashes"],"simulation")
    for sub in ("blocks","trajectories"):
        (TEST/sub).mkdir(exist_ok=True,parents=True)
    require(not (TEST/"complete.json").exists(),"already collected")
    if (TEST/"started.json").exists():
        require(read_json(TEST/"started.json")["seal"]==digest(SEAL),"different protocol")
    else:
        write_json(TEST/"started.json",dict(utc=utc(),seal=digest(SEAL),simulation=h,
                   torch=str(torch.__version__),numpy=np.__version__,mujoco=mujoco.__version__))
    start=perf_counter()
    rows=[]
    with ProcessPoolExecutor(max_workers=8,initializer=sim.initialize,initargs=(fr,TEST)) as pool:
        for result in pool.map(block,plan):
            rows.extend(result["rows"])
            print(utc(),result["group"],len(rows),flush=True)
    require(len(rows)==800 and len({x["sha256"] for x in rows})==800,"size")
    initial={x["initial_hash"] for x in rows}
    require(len(initial)==200 and all(len({x["initial_hash"] for x in rows[i:i+4]})==1
                for i in range(0,800,4)),"initial")
    for path in ("stage05e1/matched/manifest.csv","outputs/stage05e2/dataset/manifest.csv"):
        require(initial.isdisjoint(r["initial_hash"] for r in csv_rows(Path(path))),"prior")
    sim.initialize(fr,TEST)
    for i in (0,3,0):
        r=rows[i]
        p=plan[0]
        effects=[]
        if i:
            effects=[dict(kind="low_friction",start_s=r["low_tick"]/50,duration_s=2.4,sliding_mu=p["mu"]),
                     dict(kind="push",start_s=r["push_tick"]/50,duration_s=p["duration_ticks"]/50,force_world_n=p["force"])]
        replay=sim.run(dict(seed=p["seed"],command=p["command"],kind="unknown_combination" if i else "normal",effects=effects))[0]
        with np.load(TEST/r["trajectory"]) as a:
            for k in a.files:
                np.testing.assert_array_equal(replay[k],a[k])
    write_csv(TEST/"manifest.csv",rows)
    validate(rows,plan,fr)
    write_json(TEST/"complete.json",dict(utc=utc(),seal=digest(SEAL),groups=200,tracks=800,
        events=sum(r["onset"] is not None for r in rows),reset_replay=True,wall_s=perf_counter()-start,
        files={f:digest(TEST/f) for f in ("manifest.csv","frames.npz","index.json","started.json")}))
    print(read_json(TEST/"complete.json"))


if __name__=="__main__":
    main()
