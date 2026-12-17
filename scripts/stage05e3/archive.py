"""Build a local-only review archive, excluding frame stores, scores and weights."""
from pathlib import Path
from zipfile import ZipFile,ZIP_DEFLATED
import re,hashlib
from quadworld.data05e3 import ROOT,digest,verify,read_json,require,utc
from quadworld.freeze05e3 import check_joint


def main():
    check_joint()
    r=ROOT
    paths=[Path("configs/stage05e3.json"),Path("configs/stage05e3_evaluation.json"),
           Path("requirements-stage03b.txt"),Path("requirements-stage04.txt"),Path("requirements-baseline.txt")]
    paths.extend(Path("quadworld").glob("*05e3.py"))
    paths.extend(Path("scripts/stage05e3").glob("*.py"))
    paths.extend(Path("scripts/stage05e3").glob("*.md"))
    paths.append(Path("scripts/stage05e3/gpu.sh"))
    paths.extend([r/"input/manifest.json",r/"full05e3.tar.gz.sha256",r/"holdout/verified.json",
                  r/"QuadWorld-05E3-gpu.tar.gz.sha256",r/"阶段05E3本地验证.md"])
    files=["precision.csv","precision_outliers.csv","precision.json","budget_audit.json","budget_audit.csv","joint.json"]
    paths.extend([r/f for f in files])
    for folder in ("delivery","trees","smoke","smoke_tree","formal","pilot","remote","log",
                   "validation_reference","validation_trees","validation_formal","timing_formal","timing_reference",
                   "timing_trees","timing_joint","results_test","results_unknown","results_v2test","latency","boot_joint",
                   "reference","replay_formal","final","review_trees","analysis_trees","analysis_smoke","analysis_reference","boot_trees"):
        for p in (r/folder).rglob("*"):
            if not p.is_file() or p.stat().st_size==0:
                continue
            if p.suffix in [".html",".md",".csv",".json",".jsonl",".log",".png",".sha256"] or folder in ("boot_joint","latency") or p.name=="SHA256SUMS":
                paths.append(p)
    paths=sorted(set(paths))
    dest=r/"QuadWorld-05E3-acceptance.zip"
    hashes={}
    with ZipFile(dest,"w",compression=ZIP_DEFLATED,compresslevel=6) as z:
        for p in paths:
            name=p.as_posix()
            require(not p.is_absolute() and ".." not in p.parts and p.suffix not in (".pt",".ubj",".npy"),name)
            b=p.read_bytes()
            if p.suffix not in (".png",".npz"):
                if p.suffix==".log":
                    b=re.sub(rb"(?i)[a-z]:[\\/]Users[\\/][^\\/\r\n]+",b"<HOME>",b)
                require(not re.search(rb"(?i)-----BEGIN [A-Z ]*PRIVATE KEY|github_pat_[a-z0-9_]{10,}|ghp_[A-Za-z0-9]{20,}|root@[a-z0-9]|[A-Za-z]:[\\/]Users[\\/]|password\s*=",b),name)
            hashes[name]=hashlib.sha256(b).hexdigest()
            z.writestr(name,b)
        z.writestr("SHA256SUMS","".join(f"{v}  {k}\n" for k,v in hashes.items()))
    with ZipFile(dest) as z:
        require(z.testzip() is None and len(z.namelist())==len(paths)+1,"crc")
        for n,h in hashes.items():
            require(hashlib.sha256(z.read(n)).hexdigest()==h,n)
    h=digest(dest)
    Path(str(dest)+".sha256").write_bytes((h+"  "+dest.name+"\n").encode())
    print(utc(),dest,len(paths),dest.stat().st_size,h)


if __name__=="__main__":
    main()
