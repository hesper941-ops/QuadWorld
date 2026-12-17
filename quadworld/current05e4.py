"""M4 reuses the M3 dynamics, loss, projection and three-way gate."""
from pathlib import Path
import torch
from .model05e4 import ShortRSSM,build,SPEC,CFG,STEPS
from .data05e3 import read_json,require

BASE=Path("outputs/stage05e4_ready")
PLAN=Path("configs/stage05e4_ready.json")
P=read_json(PLAN)
require(P["seeds"]==SPEC["seeds"] and P["steps"]==list(STEPS)
        and P["epochs"]==CFG["epochs"] and P["batch_size"]==CFG["batch_size"]
        and P["short_weight"]==SPEC["short_weight"] and P["budget"]==SPEC["alarm_budget"]
        and P["current_blocks"]==[6,12,12],"protocol drift")


class CurrentRSSM(ShortRSSM):
    def __init__(self):
        super().__init__(True)

    def classify(self,context,states,current):
        base=self.risk[0](torch.cat((context,states[:,3:].flatten(1)),-1))
        # Replicating -current three times would cancel the gate and its gradients.
        # Disjoint blocks preserve the sign and recover -current at uniform weights.
        weights=self.gate(context).softmax(-1)
        blocks=current.split(P["current_blocks"],dim=-1)
        direct=torch.cat([-3*weights[:,j:j+1]*block for j,block in enumerate(blocks)],-1)
        return self.risk[2](self.risk[1](base+self.delta(direct)))


def make(name,device="cpu"):
    return CurrentRSSM().to(device) if name=="current" else build(name,device)
