"""Independent evaluation has one immutable entry point for all 15 runs."""
from pathlib import Path
from .alarm05 import read_json,require,verify,digest

DEST=Path("outputs/stage05e4_final")
GPU=DEST/"received/outputs/stage05e4_ready"
SEAL=DEST/"joint.json"
CONF=Path("configs/stage05e4_ready.json")
PLAN=read_json(CONF)
DESIGN=Path("outputs/stage05e4/holdout_design.json")
TEST=DEST/"independent"
NAMES=PLAN["reuse"]+PLAN["train"]
KEYS=[f"{name}_{s}" for name in NAMES for s in PLAN["seeds"]]


def frozen():
    j=read_json(SEAL)
    require(list(j["models"])==KEYS and len(KEYS)==15,"all models")
    for k,v in j["hashes"].items():
        verify(k,v)
    verify(DESIGN,PLAN["holdout"])
    for k,v in j["models"].items():
        verify(v["path"],v["sha"])
        require(set(v["alarm"])=={"one","blend"} and len(v["cuts"])==3,"policy")
        for policies in v["alarm"].values():
            require(set(policies)=={"k3","graded"},"rules")
    return j
