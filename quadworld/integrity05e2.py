"""Read-only checks of V1 and 05E.1 against their accepted receipts."""
from pathlib import Path
from hashlib import sha256
import json
import numpy as np
from .alarm05 import DATA, utc, verify, csv_rows, read_json, digest, require, write_json
from .design05e2 import ROOT,DATA2,allocation


def main():
    allocation()
    print(utc(),"checking prior deliveries",flush=True)
    receipt=read_json(DATA/"delivery_checks.json")
    for n,h in receipt["sha256"].items():
        verify(DATA/n,h)
    for x in csv_rows(DATA/"splits.csv"):
        verify(DATA/x["file"],x["sha256"])
    old=[json.loads(line) for line in (DATA/"run.jsonl").read_text(encoding="utf8").splitlines()]
    prior={x["initial_pose_sha256"] for x in old}
    # V1 records qpos only. 05E.1 and V2 additionally hash qvel.
    def poses(root,blocks):
        positions,states=set(),set()
        for r in csv_rows(root/"manifest.csv"):
            verify(root/r["trajectory"],r["sha256"])
            with np.load(root/r["trajectory"]) as z:
                q=z["qpos"][0].tobytes()
                state=sha256(q+z["qvel"][0].tobytes()).hexdigest()
                require(state==r["initial_hash"],"initial state")
                positions.add(sha256(q).hexdigest())
                states.add(state)
        require(len(positions)==len(states)==blocks,"block count")
        return positions,states
    positions,current=poses(DATA2,250)
    probe,probe_states=poses(ROOT/"probe",10)
    require(len(prior)==5000 and len(positions|probe)==260 and prior.isdisjoint(positions|probe),"V1 overlap")
    root=ROOT.parent/"stage05e1"
    for n in ("matched","probe"):
        folder=root/n
        verify(folder/"manifest.csv",read_json(folder/"verified.json")["manifest"])
        previous,old_states=poses(folder,50 if n=="matched" else 2)
        require((positions|probe).isdisjoint(previous) and (current|probe_states).isdisjoint(old_states),"E1 overlap")
    for k,h in read_json("stage05e1/analysis.json")["files"].items():
        verify(root/(k+".csv"),h)
    weights={}
    for name in ("trees","sequence"):
        meta=read_json("stage05e1/"+name+".json")
        verify(root/(name+".npz"),meta["sha256"])
        weights.update(meta["weights"])
    for f,h in weights.items():
        verify(f,h)
    result=dict(end=utc(),v1_tracks=len(old),v1_files=len(receipt["sha256"]),weights=len(weights),
                diagnostic_tracks=200,prior_probe=8,unique_v2_qpos=len(positions),
                probe_qpos=len(probe),overlap=0,comparison="sha256(qpos[0])",passed=True)
    write_json(ROOT/"prior_integrity.json",result)
    print(result)


if __name__=="__main__":
    main()
