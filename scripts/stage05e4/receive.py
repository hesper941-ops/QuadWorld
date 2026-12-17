"""Verify return artifacts before any evaluation or server shutdown."""
import hashlib
import json
import tarfile
import csv
import math
from pathlib import Path
from datetime import datetime,timezone

OUT=Path("outputs/stage05e4_final")
RETURN=OUT/"received"
BASE=RETURN/"outputs/stage05e4_ready"


def sha(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f,"sha256").hexdigest()


def check(ok,tag):
    if not ok:
        raise RuntimeError(tag)


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def main():
    archive=OUT/"runs05e4.tar.gz"
    h=sha(archive)
    check(h==Path(str(archive)+".sha256").read_text().split()[0],"archive digest")
    for f in ("formal.log","pilot.log","check.log"):
        check((OUT/f).stat().st_size>0,f)
    with tarfile.open(archive) as tar:
        members=[m for m in tar if not m.isdir()]
        paths={m.name for m in members}
        check(len(paths)==len(members) and all(m.isfile() and (m.name=="RESULTS.sha256" or
          m.name.startswith(("outputs/stage05e4_ready/formal/","outputs/stage05e4_ready/pilot/")))
          and ".." not in Path(m.name).parts for m in members),"member scope")
        tar.extractall(RETURN,members=members,filter="data")
    table={k:v for v,k in (a.split("  ",1) for a in (RETURN/"RESULTS.sha256").read_text().splitlines())}
    check(set(table)==paths-{"RESULTS.sha256"},"manifest")
    for f,v in table.items():
        check(sha(RETURN/f)==v,f)
    pkg=read(Path("outputs/stage05e4_ready/upload.json"))
    expected=read(Path("configs/stage05e4_ready.json"))
    for path,v in pkg["files"].items():
        check(sha(Path(path))==v,path)
    jobs=[]
    spec=None
    for phase in ("pilot","formal"):
        folder=BASE/phase
        data=read(folder/"complete.json")
        prot=data["protocol"]
        check(prot==read(folder/"protocol.json") and prot["phase"]==phase,"protocol")
        if spec is None:
            spec=prot["spec"]
        check(prot["spec"]==spec and spec["input"]==pkg["files"]["outputs/stage05e3/input/manifest.json"],"setup")
        for f,v in spec["legacy"].items():
            check(pkg["files"]["quadworld/"+f+".py"]==v,f)
        for f,v in spec["code"].items():
            check(pkg["files"][f if "/" in f else "quadworld/"+f]==v,f)
        formal=phase=="formal"
        keys=[f"{m}_{s}" for s in (expected["seeds"] if formal else [2027]) for m in expected["train"]]
        check([r["key"] for r in data["runs"]]==keys,"run set")
        for r in data["runs"]:
            key=r["key"]
            job=folder/key
            check(r==read(job/"record.json") and r["protocol"]==prot,key)
            for f in ("latest.pt","epochs.csv","best.pt","validation.npz"):
                check(sha(job/f)==r["files"][f],key+f)
            rows=list(csv.DictReader((job/"epochs.csv").open(encoding="utf8")))
            check([int(x["epoch"]) for x in rows]==list(range(1,21 if formal else 2)),key+" epochs")
            check(all(int(x["updates"])==(655 if formal else 19) and int(x["windows"])==(167436 if formal else 4626)
                      and all(math.isfinite(float(v)) for k,v in x.items() if k!="key") for x in rows),key+" finite")
            best=max(rows,key=lambda x:float(x["ap1"]))
            check(int(best["epoch"])==r["best_epoch"] and float(best["ap1"])==r["ap"][2],key+" selection")
            jobs.append(dict(phase=phase,key=key,epochs=len(rows),updates=r["updates"],best=r["best_epoch"],
                             ap=r["ap"],train_s=sum(float(x["train_s"]) for x in rows),
                             val_s=sum(float(x["validation_s"]) for x in rows),
                             peak_cuda=max(int(x["cuda_peak_reserved_bytes"]) for x in rows)))
    result=dict(sha256=h,checked=len(table),logs={f:sha(OUT/f) for f in ("formal.log","pilot.log","check.log")},
                utc=datetime.now(timezone.utc).isoformat(),jobs=jobs)
    (OUT/"receipt.json").write_text(json.dumps(result,indent=2),encoding="utf8")
    print("PASS",h,len(table),len(jobs),sum(x["updates"] for x in jobs if x["phase"]=="formal"))


if __name__=="__main__":
    main()
