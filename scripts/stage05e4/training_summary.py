"""Export an audit of selected checkpoints and cost, without modifying receipts."""
from pathlib import Path
import numpy as np
from quadworld.protocol05e4 import DEST,GPU,PLAN,frozen
from quadworld.alarm05 import csv_rows,read_json,write_csv,require,verify
from quadworld.summary05 import stats


def main():
    j=frozen()
    records=[]
    policies=[]
    training=[]
    for name,r in j["models"].items():
        tag=dict(model=r["model"],seed=r["seed"])
        row=dict(**tag,epoch=r["best_epoch"],gpu_ap1=r["gpu_ap"],ap02=r["ap"][0],ap05=r["ap"][1],
                 ap1=r["ap"][2],max_score_gap=r["max_abs"],max_ap_gap=max(r["ap_gap"]),
                 **dict(zip(["f1_cut02","f1_cut05","f1_cut1"],r["cuts"])),weights=r["sha"])
        for mode,rules in r["alarm"].items():
            for rule,policy in rules.items():
                false=policy["false_alarms"]
                policies.append(dict(**tag,mode=mode,rule=rule,**policy,fa_per_negative_min=false*3000/157894))
                require(false*3000/157894<=PLAN["budget"],"budget")
        if r["model"] in PLAN["train"]:
            rows=csv_rows(GPU/"formal"/name/"epochs.csv")
            training.extend(dict(**tag,**v) for v in rows)
            row.update(train_s=sum(float(x["train_s"]) for x in rows),
                       validation_s=sum(float(x["validation_s"]) for x in rows),
                       updates=sum(int(x["updates"]) for x in rows),
                       **{field+"_MiB":max(int(x[field+"_bytes"]) for x in rows)/2**20
                          for field in ("cuda_peak_reserved","cuda_peak_allocated","process_peak_rss")})
        records.append(row)
    require(len(training)==180 and len(policies)==60 and len(records)==15,"matrix")
    write_csv(DEST/"selected.csv",records)
    write_csv(DEST/"training.csv",training)
    write_csv(DEST/"policies.csv",policies)
    write_csv(DEST/"validation_summary.csv",stats(records,["model"],["ap02","ap05","ap1","train_s","validation_s"]))
    print("PASS",max(x["max_ap_gap"] for x in records),max(x["fa_per_negative_min"] for x in policies))


if __name__=="__main__":
    main()
