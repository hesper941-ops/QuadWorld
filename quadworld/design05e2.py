"""05E.2 allocation is deterministic and independent of all simulation outcomes."""
from collections import Counter
from itertools import product
from pathlib import Path
import numpy as np
from .alarm05 import (DATA, require, verify, utc, read_json, write_json, write_csv,
                      csv_rows, digest, MODELS, SEEDS)

ROOT = Path("outputs/stage05e2")
DATA2 = ROOT/"dataset"
CONFIG = Path("configs/stage05e2.json")
SPEC = read_json(CONFIG)
SEAL = Path("stage05/frozen.json")
ARMS = SPEC["conditions"]
SPLITS = ("train","validation","test")


def design():
    rng = np.random.default_rng(SPEC["design_seed"])
    plan = []
    for k in range(5):
        split = ("train","train","train","validation","test")[k]
        for d in ("down","horizontal"):
            # Every allocation has all 25 force x nominal phase cells per direction.
            for i,j in product(range(5),repeat=2):
                number = len(plan)
                seed = SPEC["seed_base"]+number
                r = np.random.default_rng([seed,52])
                b = (i+2*j+k)%5
                offset = k if k!=3 else (i+(d=="down"))%3
                u = (b+offset)%5
                bins = SPEC["mu_edges"]
                edges = SPEC["force_edges"][d]
                strength = r.uniform(edges[i],edges[i+1])
                mu = np.exp(r.uniform(*np.log(bins[b:b+2])))
                sector = (2*i+j+3*k)%5
                az = 2*np.pi*(sector+r.random())/5
                theta = np.deg2rad(r.uniform(0,10)) if d=="down" else np.pi/2
                f = strength*np.array([np.cos(az)*np.sin(theta),np.sin(az)*np.sin(theta),
                                        -np.cos(theta) if d=="down" else 0.])
                speed = (3*i+2*j+k)%5
                cmd = [r.uniform(.35+.11*speed,.46+.11*speed),r.uniform(-.08,.08),r.uniform(-.7,.45)]
                if (i+j+k)%5==0:
                    cmd[1:] = [0.,0.]
                plan.append(dict(group=f"v{number+1:03}",seed=seed,split=split,direction=d,band=i+1,
                    phase=SPEC["phase_centers"][j],mu_bin=b,mu=float(mu),duration_ticks=SPEC["duration_ticks"][d][u],
                    offset=offset,force_n=float(strength),force=f.tolist(),sector=sector,command=cmd,
                    delay=int(r.integers(15,36)),push_target=int(r.integers(111,143))))
    # Pilot has separate seeds, no held-out cells and never enters the dataset.
    pilot = []
    for d in ("down","horizontal"):
        for i in range(5):
            x = next(a for a in plan if a["direction"]==d and a["split"]=="train"
                     and a["band"]==i+1 and a["phase"]==SPEC["phase_centers"][i])
            pilot.append(dict(x,group=f"probe{len(pilot)+1:02}",seed=SPEC["probe_seed"]+len(pilot),split="probe"))
    return [plan[i] for i in rng.permutation(len(plan))],pilot


def validate(plan,pilot):
    require(len(plan)==250 and len(pilot)==10,"plan")
    for key in ("group","seed"):
        require(len({x[key] for x in plan+pilot})==260,key)
    require(Counter(x["split"] for x in plan)==dict(train=150,validation=50,test=50),"sizes")
    cells = {}
    for split,n in zip(SPLITS,[3,1,1]):
        rows = [x for x in plan if x["split"]==split]
        counts = Counter((x["direction"],x["band"],x["phase"]) for x in rows)
        require(len(counts)==50 and set(counts.values())=={n},"strata")
        cells[split] = {(x["direction"],x["mu_bin"],x["duration_ticks"]) for x in rows}
        for x in rows:
            require(x["offset"] in SPEC["offsets"][split],"offset")
    require(cells["validation"]<=cells["train"] and cells["test"].isdisjoint(cells["train"]),"holdout")
    for j in (1,2):
        require({(x[0],x[j]) for x in cells["test"]}=={(x[0],x[j]) for x in cells["train"]},"support")
    return {k:len(v) for k,v in cells.items()}


def allocation():
    seal = read_json(ROOT/"allocation.json")
    for f,h in seal["files"].items():
        verify(f,h)
    plan,pilot = (read_json(ROOT/n) for n in ("design.json","probe_plan.json"))
    validate(plan,pilot)
    require((plan,pilot)==design(),"plan changed")
    return plan,pilot


def main():
    ROOT.mkdir(exist_ok=True,parents=True)
    require(not (ROOT/"allocation.json").exists(),"allocation already sealed")
    require(tuple(SPEC["baseline_models"])==tuple(MODELS) and SEEDS==SPEC["seeds"],"models")
    verify(SEAL,SPEC["stage05_seal"])
    for name,h in read_json(SEAL)["hashes"].items():
        verify(Path("quadworld")/name if name=="alarm05.py" else name,h)
    for name in ["splits.csv","normalization.json","config.json"]:
        verify(DATA/name,read_json(DATA/"delivery_checks.json")["sha256"][name])
    plan,pilot = design()
    cells = validate(plan,pilot)
    prior = {int(r["seed"]) for r in csv_rows(DATA/"splits.csv")}
    prior.update(int(r["seed"]) for r in csv_rows(Path("stage05e1/matched/manifest.csv")))
    prior.update([85071000,85071049])
    require(prior.isdisjoint(x["seed"] for x in plan+pilot),"seed overlap")
    write_json(ROOT/"design.json",plan)
    write_json(ROOT/"probe_plan.json",pilot)
    write_csv(ROOT/"groups.csv",plan)
    paths = [CONFIG,SEAL,DATA/"splits.csv",DATA/"normalization.json",DATA/"config.json",
             Path("stage05e1/matched/manifest.csv"),Path(__file__).relative_to(Path.cwd()),
             ROOT/"design.json",ROOT/"probe_plan.json",ROOT/"groups.csv"]
    receipt = dict(created=utc(),groups=250,prior_seed_count=len(prior),cells=cells,
                   files={x.as_posix():digest(x) for x in paths})
    write_json(ROOT/"allocation.json",receipt)
    print(receipt["created"],cells,digest(ROOT/"allocation.json"))


if __name__=="__main__":
    main()
