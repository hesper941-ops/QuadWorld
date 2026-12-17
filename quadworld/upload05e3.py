"""Build a minimal self-contained training package, with no holdout files."""
import io, tarfile, gzip, hashlib
from pathlib import Path
from .data05e3 import ROOT,PACK,CFG,read_json,check_pack,digest,require


def main():
    pack=check_pack()
    spec=read_json(ROOT/"smoke/complete.json")["spec"]
    require(spec["input"]==pack,"pack changed")
    files=[CFG,Path("configs/stage05.json"),Path("quadworld/__init__.py"),Path("scripts/stage05e3/gpu.sh"),
           Path("requirements-stage03b.txt"),Path("requirements-stage04.txt"),PACK/"manifest.json"]
    for name,h in spec["code"].items():
        path=Path("quadworld")/(name+".py")
        require(digest(path)==h,name)
        files.append(path)
    files.extend(PACK/name for name in read_json(PACK/"manifest.json")["hashes"])
    hashes={p.as_posix():digest(p) for p in sorted(files)}
    sums="".join(f"{v}  {n}\n" for n,v in hashes.items()).encode()
    dest=ROOT/"QuadWorld-05E3-gpu.tar.gz"
    with open(dest,"wb") as stream,gzip.GzipFile(filename="",mode="wb",fileobj=stream,mtime=0,compresslevel=3) as gz:
        with tarfile.open(fileobj=gz,mode="w|") as tar:
            for n in [*hashes,"SHA256SUMS"]:
                payload=sums if n=="SHA256SUMS" else Path(n).read_bytes()
                if n.endswith(".sh"):
                    require(b"\r" not in payload,"LF")
                entry=tarfile.TarInfo(n)
                entry.size=len(payload)
                tar.addfile(entry,io.BytesIO(payload))
    with tarfile.open(dest,"r|gz") as tar:
        check={m.name:hashlib.sha256(tar.extractfile(m).read()).hexdigest() for m in tar}
        require(check==dict(hashes,SHA256SUMS=hashlib.sha256(sums).hexdigest()),"archive")
    line=digest(dest)+"  "+dest.name+"\n"
    Path(str(dest)+".sha256").write_bytes(line.encode())
    print(line,len(check),dest.stat().st_size,sum(p.stat().st_size for p in files)+len(sums))


if __name__=="__main__":
    main()
