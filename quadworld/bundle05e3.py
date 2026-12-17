"""Local review export. Keep trained artifacts and all frame stores separate."""
from pathlib import Path
import re
from zipfile import ZipFile,ZIP_DEFLATED
from hashlib import sha256
from .data05e3 import ROOT,CFG,PACK,require,digest,verify,check_pack,read_json


def main():
    check_pack()
    p=ROOT
    require(read_json(p/"review_trees/audit.json")["matched_A_weights"]==9,"audit")
    files=[CFG,Path("scripts/stage05e3/gpu.sh"),PACK/"manifest.json",
           p/"QuadWorld-05E3-gpu.tar.gz.sha256",Path("requirements-baseline.txt"),
           Path("requirements-stage04.txt"),Path("requirements-stage03b.txt")]
    files.extend(Path("quadworld").glob("*05e3.py"))
    files.extend(p.glob("*.md"))
    for folder in ("log","review_trees","review_reference","analysis_trees","analysis_smoke","analysis_reference",
                   "boot_trees","smoke","smoke_tree","trees","reference"):
        for file in (p/folder).rglob("*"):
            if not file.is_file() or file.stat().st_size==0:
                continue
            if file.suffix in (".json",".jsonl",".csv",".log",".png") or (folder=="boot_trees" and file.suffix==".npz"):
                files.append(file)
    paths=sorted(set(files))
    hashes={}
    dest=p/"QuadWorld-05E3-local-review.zip"
    with ZipFile(dest,"w",compression=ZIP_DEFLATED,compresslevel=6) as z:
        for path in paths:
            name=path.as_posix()
            require(path.is_relative_to(".") and ".." not in path.parts,"relative")
            raw=path.read_bytes()
            if path.suffix not in (".png",".npz"):
                require(not re.search(rb"(?i)-----BEGIN [A-Z ]*PRIVATE KEY|github_pat_[A-Za-z0-9_]{10,}|ghp_[A-Za-z0-9]{20,}|root@[a-z0-9]|[A-Za-z]:[\\/]Users[\\/]|password\s*=",raw.replace(b"root@"+b"${env:SSH_HOST}",b"")),name)
            hashes[name]=sha256(raw).hexdigest()
            z.writestr(name,raw)
        z.writestr("SHA256SUMS","".join(f"{v}  {k}\n" for k,v in hashes.items()))
    with ZipFile(dest) as z:
        require(z.testzip() is None and len(z.namelist())==len(paths)+1,"archive")
        for n,h in hashes.items():
            require(sha256(z.read(n)).hexdigest()==h,n)
    h=digest(dest)
    Path(str(dest)+".sha256").write_bytes((h+"  "+dest.name+"\n").encode())
    print(dest,len(paths),dest.stat().st_size,h)


if __name__=="__main__":
    main()
