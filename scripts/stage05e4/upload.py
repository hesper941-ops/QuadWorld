"""Allowlisted GPU payload. Validate all members after extracting into an empty directory."""
import io
import json
import hashlib
import tarfile
import tempfile
import subprocess
import sys
from pathlib import Path


def sha(file):
    with file.open("rb") as handle:
        return hashlib.file_digest(handle,"sha256").hexdigest()


def main():
    base=Path("outputs/stage05e4_ready")
    base.mkdir(parents=True,exist_ok=True)
    old=Path("outputs/stage05e3")
    input_dir=old/"input"
    cfg=Path("configs/stage05e4.json")
    source=json.loads(cfg.read_text(encoding="utf8"))
    manifest=input_dir/"manifest.json"
    if sha(manifest)!=source["pack"] or sha(old/"joint.json")!=source["source_seal"]:
        raise ValueError("check original data")
    headers=json.loads(manifest.read_text(encoding="utf8"))["hashes"]
    if set(headers)!={"normalization.json"}|{f"{v}_{s}.{e}" for v in ("v1","v2")
                        for s in ("train","validation") for e in ("npz","json")}:
        raise ValueError("pack scope")
    modules=("__init__","alarm05","alarm05e3","data02","baseline_cache","data05e3","sequence03b",
             "train03b","report03b","net05e3","rssm04","model05e4","current05e4","train05e4")
    files=[Path("quadworld")/(m+".py") for m in modules]
    files.extend([cfg,Path("configs/stage05e4_ready.json"),Path("configs/stage05.json"),
                  Path("configs/stage05e3.json"),Path("scripts/stage05e4/gpu.sh"),
                  Path("requirements-stage03b.txt"),Path("requirements-stage04.txt"),
                  manifest,*[input_dir/k for k in headers]])
    checks={p.as_posix():sha(p) for p in files}
    archive=base/"QuadWorld-05E4-gpu.tar.gz"
    with tarfile.open(archive,"w:gz",compresslevel=2) as tar:
        for f in files:
            info=tarfile.TarInfo(f.as_posix())
            info.size=f.stat().st_size
            with f.open("rb") as src:
                tar.addfile(info,src)
        payload="".join(f"{v}  {k}\n" for k,v in checks.items()).encode()
        info=tarfile.TarInfo("SHA256SUMS")
        info.size=len(payload)
        tar.addfile(info,io.BytesIO(payload))
    h=sha(archive)
    Path(str(archive)+".sha256").write_text(h+"  "+archive.name+"\n",encoding="ascii",newline="\n")
    with tempfile.TemporaryDirectory(dir=base) as tmp:
        with tarfile.open(archive) as tar:
            if tar.getnames()!=list(checks)+["SHA256SUMS"]:
                raise ValueError("scope")
            tar.extractall(tmp,filter="data")
        for f,v in checks.items():
            if sha(Path(tmp)/f)!=v:
                raise ValueError(f)
        if (Path(tmp)/"SHA256SUMS").read_bytes()!=payload:
            raise ValueError("hash list")
        # Resolve the project only from this payload, using the caller's installed dependencies.
        extra=[str(Path(s).resolve()) for s in sys.path if s and Path(s).name.lower()=="site-packages"]
        code=("import sys,runpy;sys.path.extend("+repr(extra)+");"
              "runpy.run_module('quadworld.train05e4',run_name='__main__')")
        subprocess.run([sys.executable,"-B","-u","-c",code,"verify"],cwd=tmp,check=True)
    proof=dict(file=archive.name,sha256=h,bytes=archive.stat().st_size,files=checks,
               extracted_cpu_check=True)
    (base/"upload.json").write_text(json.dumps(proof,indent=2)+"\n",encoding="utf8")
    print(archive,h,proof["bytes"],len(checks))


if __name__=="__main__":
    main()
