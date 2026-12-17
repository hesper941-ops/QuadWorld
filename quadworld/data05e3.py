"""Compact frame store. Only the joint freeze gate may open a held-out split."""
import json
import shutil
from pathlib import Path
from hashlib import sha256
from io import BytesIO
import numpy as np
from .baseline_cache import read_json,write_json,write_csv,digest,count_labels
from .data02 import statistics, csv_rows
from .alarm05 import require,verify,utc

ROOT=Path("outputs/stage05e3")
PACK=ROOT/"input"
CFG=Path("configs/stage05e3.json")
C=read_json(CFG)
V1=Path("stage02/dataset")
V2=Path("outputs/stage05e2/dataset")
SEEDS=C["seeds"]
MODELS=C["models"]


def sources():
    for name,h in C["dependencies"].items():
        verify(name,h)
    for name in ("normalization.json","targets.npz","splits.csv"):
        verify(V1/name,read_json(V1/"delivery_checks.json")["sha256"][name])
    for name,h in read_json(V2.parent/"quality.json")["files"].items():
        verify(V2.parent/name,h)
    verify(V2/"normalization.json",digest(V1/"normalization.json"))
    require(C["seeds"]==[2027,2028,2029] and C["train_stride"]==5,"protocol")


def build_part(root,split,directory):
    if split not in ("train","validation"):
        from .freeze05e3 import check_joint
        check_joint()
    ids=csv_rows(root/"splits.csv")
    version="v1" if root==V1 else "v2"
    with np.load(root/"targets.npz",allow_pickle=False) as z:
        offsets=z["episode_offsets"]
        np.testing.assert_array_equal(z["episode_ids"],[r["trajectory_id"] for r in ids])
        labels,possible,masks,future=(z[k] for k in ("label","label_valid","future_state_valid","future_state_index"))
    records=[]
    frames,ends,y,available=[],[],[],[]
    cursor=0
    stride=5 if split=="train" else 1
    for i,r in enumerate(ids):
        if r["split"]!=split:
            continue
        identity=r["trajectory_id"]
        raw=(root/r["file"]).read_bytes()
        require(sha256(raw).hexdigest()==r["sha256"],identity)
        start,stop=offsets[i:i+2]
        with np.load(BytesIO(raw)) as z:
            x,t=z["input_45"],z["time_s"]
            force=z["sim_wrench_world"][:,:3]
            phys=z["sim_start_s"]
            mu=z["sim_effect_mask"]
        require(x.shape==(stop-start,45) and x.dtype==np.float32 and np.isfinite(x).all(),identity)
        np.testing.assert_allclose(t[:-1],np.arange(len(t)-1)*.02,rtol=0,atol=1e-8)
        require(0<t[-1]-t[-2]<=.02000001,"terminal")
        full=np.flatnonzero(possible[start:stop].any(1))
        phase=int.from_bytes(sha256(identity.encode()).digest()[:4],"little")%stride
        tick=full[phase::stride]
        pos=start+tick
        valid=masks[pos]
        require(len(tick)>0 and tick[0]>=24 and np.all(np.diff(tick)==stride),"history")
        np.testing.assert_array_equal(labels[pos]>=0,possible[pos])
        onset=round(float(r["event_onset_s"])*1000) if r["event_onset_s"] else -1
        expected=tick[:,None]+[10,25,50]
        np.testing.assert_array_equal(valid,expected*20<=round(t[-1]*1000))
        np.testing.assert_array_equal(expected[valid],future[pos][valid])
        if onset>0:
            np.testing.assert_array_equal((labels[pos]==1).sum(0),np.array([10,25,50])//stride)
            require(tick[-1]*20<onset,"post event")
        push=np.flatnonzero(np.any(force!=0,axis=1))
        low=np.flatnonzero((mu&2)>0)
        impact=round(phys[push[0]]*1000) if len(push) else -1
        require(impact<0 or impact%20==0,"push grid")
        direction=("down" if force[push[0],2]<-1e-7 else "horizontal") if len(push) else "none"
        if version=="v2" and len(push):
            require(direction==r["direction"],"direction")
        recovery=round(phys[low[-1]+1]*1000) if len(low) and low[-1]+1<len(phys) else -1
        records.append(dict(id=identity,group=r["source_group"],version=version,split=split,
            arm=r.get("arm",r["kind"]),direction=r.get("direction",direction),impact=impact,onset=onset,
            low_start=round(phys[low[0]]*1000) if len(low) else -1,recovery=recovery,
            start=cursor,stop=cursor+len(x),last_ms=round(t[-1]*1000),raw_index=i))
        frames.append(x)
        y.append(labels[pos])
        available.append(valid)
        ends.append(cursor+tick)
        cursor+=len(x)
    name=version+"_"+split
    directory.mkdir(exist_ok=True,parents=True)
    np.savez(directory/(name+".npz"),frames=np.concatenate(frames),ends=np.concatenate(ends),
             y=np.concatenate(y),valid=np.concatenate(available))
    write_json(directory/(name+".json"),records)
    print(utc(),name,len(records),sum(map(len,y)),flush=True)


class Frames:
    def __init__(self,arm,split="train",smoke=False):
        require(arm in ("A","B"),"arm")
        location=PACK
        if split not in ("train","validation"):
            from .freeze05e3 import check_joint
            check_joint()
            location=ROOT/"holdout"
        versions=["v1","v2"] if split=="validation" or (split=="train" and arm=="B") else ["v1"]
        if split=="v2test":
            versions=["v2"]
            split="test"
        self.split=split
        self.arm=arm
        self.rows=[]
        cursor=0
        chunks=[]
        for version in versions:
            stem=location/(version+"_"+split)
            records=read_json(stem.with_suffix(".json"))
            with np.load(stem.with_suffix(".npz")) as z:
                frames,ends,y,valid=(z[n] for n in ("frames","ends","y","valid"))
            if smoke:
                # Sample whole trajectories or blocks. Never select by test outcomes.
                if version=="v2":
                    groups=list(dict.fromkeys(r["group"] for r in records))[:10]
                    n=4*len(groups)
                    require(all(r["group"] in groups for r in records[:n]),"pilot blocks")
                else:
                    n=64
                records=records[:n]
                frames=frames[:records[-1]["stop"]]
                mask=ends<len(frames)
                ends,y,valid=ends[mask],y[mask],valid[mask]
            for r in records:
                require(r["split"]==split and r["version"]==version,"split")
                self.rows.append(dict(r,start=r["start"]+cursor,stop=r["stop"]+cursor))
            chunks.append((frames,ends+cursor,y,valid))
            cursor+=len(frames)
        self.raw,self.ends,self.y,self.valid=(np.concatenate(v) for v in zip(*chunks))
        starts=np.array([r["start"] for r in self.rows])
        stops=np.array([r["stop"] for r in self.rows])
        self.ep=np.searchsorted(starts,self.ends,side="right")-1
        self.tick=self.ends-starts[self.ep]
        require(starts[0]==0 and stops[-1]==len(self.raw) and np.array_equal(starts[1:],stops[:-1]),"offsets")
        require(self.tick.min()>=24 and (self.ends<stops[self.ep]).all(),"causality")
        self.future=np.where(self.valid,self.ends[:,None]+[10,25,50],self.ends[:,None])
        require((self.future<stops[self.ep,None]).all(),"cross boundary")
        self.counts=count_labels(self.y)
        norm=read_json(PACK/"normalization.json")["sequence_45"]
        self.mean,self.scale=(np.asarray(norm[k],np.float32) for k in ("mean","scale"))
        require(np.all(self.scale>0) and np.isfinite(self.raw).all(),"features")
        if not smoke and split in ("train","validation"):
            expected=(3150,139736) if arm=="A" else (3750,167436)
            if split=="validation":
                expected=(875,195394)
            require((len(self.rows),len(self.y))==expected,"protocol size")

    def stats(self):
        x=np.empty((len(self.ends),255),np.float32)
        for k in range(0,len(x),1024):
            sl=slice(k,k+1024)
            x[sl]=statistics(self.raw[self.ends[sl,None]+np.arange(-24,1)])
        require(np.isfinite(x).all(),"stats")
        return x


def check_pack():
    manifest=read_json(PACK/"manifest.json")
    verify(CFG,manifest["spec"])
    for name,h in manifest["hashes"].items():
        verify(PACK/name,h)
    require(set(manifest["hashes"])=={f"{v}_{s}.{ext}" for v in ("v1","v2")
            for s in ("train","validation") for ext in ("npz","json")}|{"normalization.json"},"pack")
    return digest(PACK/"manifest.json")


def main():
    sources()
    require(not (PACK/"manifest.json").exists(),"already exported")
    for root in (V1,V2):
        split_groups={}
        for row in csv_rows(root/"splits.csv"):
            require(split_groups.setdefault(row["source_group"],row["split"])==row["split"],"split leakage")
        for split in ("train","validation"):
            build_part(root,split,PACK)
    shutil.copyfile(V1/"normalization.json",PACK/"normalization.json")
    proof={}
    for arm,sp in (("A","train"),("B","train"),("A","validation")):
        d=Frames(arm,sp)
        if sp=="train":
            weights=[r for r in csv_rows(V2.parent/"proposed_weights.csv") if r["arm"]==arm]
            np.testing.assert_array_equal(d.counts,[[int(r["negative"]),int(r["positive"])] for r in weights])
        for i in np.linspace(0,len(d.y)-1,32,dtype=int):
            r=d.rows[d.ep[i]]
            t=d.tick[i]
            segment=d.raw[r["start"]:r["stop"]].copy()
            reference=statistics(segment[t-24:t+1])
            segment[t+1:]=np.nan
            np.testing.assert_array_equal(reference,statistics(segment[t-24:t+1]))
        proof[arm+"_"+sp]=dict(episodes=len(d.rows),windows=len(d.y),events=sum(r["onset"]>=0 for r in d.rows),
            counts=d.counts.tolist(),states=d.valid.sum(0).tolist(),future_poison_checks=32)
    files={f.name:digest(f) for f in PACK.iterdir()}
    write_json(PACK/"manifest.json",dict(spec=digest(CFG),hashes=files,protocol=proof))
    print(utc(),check_pack(),proof)


if __name__=="__main__":
    main()
