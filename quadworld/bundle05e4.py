"""Validate the local 05E.4 evidence, render the report and create a review archive."""
from pathlib import Path
from hashlib import sha256
from zipfile import ZipFile,ZIP_DEFLATED
import base64
import re
import markdown
import numpy as np
from .model05e4 import SPEC,CONF,OUT
from .data05e3 import ROOT,digest,verify,check_pack,read_json,write_json,csv_rows,require

TITLE="阶段05E4设计与试跑"


def audit():
    require(check_pack()==SPEC["pack"],"pack")
    verify(ROOT/"joint.json",SPEC["source_seal"])
    receipt=read_json(ROOT/"joint.json")
    formal=ROOT/"formal/complete.json"
    verify(formal,receipt["hashes"][formal.as_posix()])
    old=[x for x in read_json(formal)["records"] if x["arm"]=="B"]
    require(len(old)==6,"prior controls")
    for x in old:
        folder=ROOT/"formal"/f"B_{x['model']}_{x['seed']}"
        verify(folder/"best.pt",x["weights"])
        verify(folder/"validation.npz",x["validation"])
    times=csv_rows(Path("stage05e3/delivery/resources.csv"))
    costs={m:sum(float(x["train_s"])+float(x["validation_s"]) for x in times
                 if x["arm"]=="B" and x["model"]==m and x["phase"]=="formal")
           for m in ("classifier","full")}
    require(round(costs["full"])==4064 and round(costs["classifier"])==138,"costs")
    d=read_json(OUT/"audit.json")
    verify(OUT/"coverage.csv",d["coverage"])
    verify(OUT/"holdout_design.json",d["holdout"]["design"])
    require(d["holdout"]["simulated"]==0 and d["holdout"]["cell_overlap"]==0
            and d["holdout"]["seed_overlap"]==0 and d["holdout"]["groups"]==200,"holdout")
    require([d[k]["all_positions_checked"] for k in ("train","validation")]==[1004616,1172364],"coverage")
    fit=read_json(OUT/"cpu/complete.json")
    verify(CONF,fit["config"])
    require(not set(fit["train_ids"]).intersection(fit["validation_ids"]),"train/val split")
    epochs=csv_rows(OUT/"cpu/epochs.csv")
    require(len(epochs)==12 and [x["model"] for x in fit["records"]]==SPEC["models"],"fits")
    for x in fit["records"]:
        m=x["model"]
        verify(OUT/"cpu"/(m+".pt"),x["weights"])
        verify(OUT/"cpu"/(m+".npz"),x["scores"])
        part=[i for i in epochs if i["model"]==m]
        require(len(part)==3 and sum(int(i["updates"]) for i in part)==57 and
                max(float(i["ap1"]) for i in part)==x["best_ap1"] and
                float(part[-1]["loss"])<float(part[0]["loss"]),"pilot")
    checks=read_json(OUT/"checks.json")
    require(checks["future_poison_checks"]==8 and checks["masks_nan_all_missing_and_backward"] and
            checks["alarm_prefix_and_calibration_guard"] and min(checks["fusion_risk_gradient"][:3])>0,"checks")
    for sub,n in [("historical",24),("smoke",16)]:
        alarm=csv_rows(OUT/"alarm"/sub/"all.csv")
        all_rows=[x for x in alarm if x["subset"]=="all"]
        require(len(all_rows)==n and max(float(x["fa_per_min"]) for x in all_rows)<=.5,"alarm")
        for x in all_rows:
            require(int(x["events"])==(250 if sub=="historical" else 31),"event denominator")
    for folder in ("initial",".","repeat_1","repeat_4"):
        raw=csv_rows(OUT/folder/"latency_samples.csv")
        for row in csv_rows(OUT/folder/"latency.csv"):
            a=np.array([float(x["ms"]) for x in raw if x["model"]==row["model"]])
            require(len(a)==256 and int(row["over20"])==int((a>20).sum()),"timing")
            np.testing.assert_allclose(np.quantile(a,[.5,.95,1]),[float(row[k]) for k in ("median_ms","p95_ms","peak_ms")])
    require(len(csv_rows(OUT/"occlusion.csv"))==12 and len(csv_rows(OUT/"early_errors.csv"))==108,"diagnostics")
    write_json(OUT/"复核.json",dict(base="a221cfb2bb984bafbba6b9766799988bb394cc29",
               confirmed_old_pairs=len(old),prior_gpu_seconds=costs,train_val_hash=check_pack(),
               runs=len(fit["records"]),latency_samples=4096,epochs=len(epochs),passed=True))


def render():
    html=markdown.markdown((OUT/(TITLE+".md")).read_text(encoding="utf-8"),
                           extensions=["tables","fenced_code"])
    for link in re.findall(r'(?:href|src)="([^"]+)"',html):
        require((OUT/link).is_file(),link)
        if link.endswith(".png"):
            image=base64.b64encode((OUT/link).read_bytes()).decode("ascii")
            html=html.replace('src="'+link+'"','src="data:image/png;base64,'+image+'"')
    require(html.count("<table>")>=7 and html.count("data:image/png")==3,"render")
    page="""<!doctype html><html lang="zh-CN"><meta charset="utf-8">
    <meta name="viewport" content="width=device-width,initial-scale=1"><title>QuadWorld 05E.4 | 设计与试跑</title>
    <style>body{margin:0;color:#173148;font:16px/1.76 'Microsoft YaHei',sans-serif;background:#f2f6f8}
    main{background:white;max-width:1050px;margin:auto;padding:4vw;border-top:7px solid #007c73}
    h1{font-size:1.8em;line-height:1.45}h2{margin-top:2em;color:#00645d;border-bottom:1px solid #bed7dc}
    img{width:100%;height:auto}table{width:100%;font-size:.9em;border-collapse:collapse}
    tr:nth-child(even){background:#edf5f6}th{background:#173148;color:white}th,td{padding:8px}
    a{color:#14618e}li{margin:.6em 0}strong{color:#965019}code{overflow-wrap:anywhere}
    @media(max-width:800px){table{display:block;overflow:auto}body{font-size:14px}}
    @media print{body{font-size:10pt}main{padding:0}img,table,tr{break-inside:avoid}
    h2,h3{break-after:avoid}th{color:#173148;background:white}}</style><main>"""
    (OUT/(TITLE+".html")).write_text(page+html+"</main></html>",encoding="utf-8")


def main():
    audit()
    render()
    files={CONF.as_posix():CONF.read_bytes()}
    for path in sorted(Path("quadworld").glob("*05e4.py")):
        compile(path.read_bytes(),str(path),"exec")
        files[path.as_posix()]=path.read_bytes()
    for path in sorted(OUT.rglob("*")):
        if not path.is_file() or path.suffix not in (".html",".md",".csv",".json",".log",".svg",".png"):
            continue
        data=path.read_bytes()
        if not data or path.name=="bundle_qa.log":
            continue
        if path.name=="checks.log":
            data=data.replace(str(Path.cwd()).encode(),b"<PROJECT>").replace(str(Path.home()).encode(),b"<HOME>")
        files[path.relative_to(OUT).as_posix()]=data
    for name,b in files.items():
        if not name.endswith(".png"):
            require(not re.search(rb"(?i)(\b[a-z]:[\\/]|@[\w.-]*seetacloud|BEGIN [A-Z ]*PRIVATE KEY|gh[pousr]_[a-zA-Z0-9]{30})",b),name)
    files["SHA256SUMS"]="".join(f"{sha256(b).hexdigest()}  {name}\n" for name,b in files.items()).encode()
    path=OUT/"QuadWorld-05E4-design.zip"
    with ZipFile(path,"w",ZIP_DEFLATED) as z:
        for name,b in files.items():
            z.writestr(name,b)
    with ZipFile(path) as z:
        require(z.testzip() is None and len(z.namelist())==len(files),"CRC")
        for line in z.read("SHA256SUMS").decode().splitlines():
            h,name=line.split("  ",1)
            require(sha256(z.read(name)).hexdigest()==h,name)
    Path(str(path)+".sha256").write_text(digest(path)+"  "+path.name+"\n",encoding="ascii",newline="\n")
    print(path,len(files),path.stat().st_size,digest(path))


if __name__=="__main__":
    main()
