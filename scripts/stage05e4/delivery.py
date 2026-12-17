"""Create an offline review bundle, retaining large raw simulator files outside it."""
import re
import hashlib
import json
import base64
import zipfile
from pathlib import Path
import markdown
from quadworld.protocol05e4 import DEST as D,SEAL,frozen
from quadworld.alarm05 import read_json,digest,require

TITLE="05E4正式实验报告"


def render():
    body=(D/(TITLE+".md")).read_text(encoding="utf-8")
    values=read_json(D/"tables.json")
    for key,x in values.items():
        body=body.replace("{{"+key+"}}",x)
    require("{{" not in body,"table")
    (D/(TITLE+"完整版.md")).write_text(body,encoding="utf-8")
    html=markdown.markdown(body,extensions=["tables","fenced_code","toc"],extension_configs={"toc":{"toc_depth":"2-2"}})
    def image(match):
        path=D/match.group(1)
        return 'src="data:image/png;base64,'+base64.b64encode(path.read_bytes()).decode()+'"'
    html=re.sub(r'src="([^"]+\.png)"',image,html)
    for link in re.findall(r'href="([^"]+)"',html):
        if not link.startswith("#"):
            require((D/link).is_file(),link)
    head="""<!doctype html><html lang="zh-CN"><meta charset="utf-8">
    <meta name="viewport" content="width=device-width,initial-scale=1">
    <title>QuadWorld · 05E.4 正式实验</title>
    <style>body{margin:0;background:#eff3f7;color:#203545;font:16px/1.75 'Microsoft YaHei',sans-serif}
    main{max-width:1160px;margin:auto;background:white;padding:3.5vw;border-top:7px solid #08776d}
    h1{font-size:30px;line-height:1.42}h2{color:#006c64;border-bottom:1px solid #ccdedb;margin-top:2em}
    h3{color:#214c77}img{width:100%;height:auto}th{background:#193a56;color:white}th,td{padding:6px 9px}
    table{border-collapse:collapse;font-size:14px;width:100%;font-variant-numeric:tabular-nums}
    tr:nth-child(even){background:#eff6f7}code{overflow-wrap:anywhere}strong{color:#903f19}
    blockquote{border-left:4px solid #08776d;margin:18px 0;padding:6px 20px;background:#eaf6f5}
    a{color:#206697}.toc ul{display:flex;flex-wrap:wrap;gap:7px 24px;padding:0;list-style:none}
    .toc ul ul{display:none}li{margin:.3em 0}.toc a{text-decoration:none;font-size:14px}
    @media(max-width:970px){table{display:block;overflow-x:auto;font-size:13px}td,th{white-space:nowrap}}
    @media print{body{font-size:10pt;background:white}main{padding:0}th{color:#193a56;background:white}
    table{font-size:8pt}img,table,tr{break-inside:avoid}h2,h3{break-after:avoid}.toc{display:none}}</style><main>"""
    (D/(TITLE+".html")).write_text(head+html+"</main></html>",encoding="utf-8")
    print("Tables",html.count("<table>"),"Figures",html.count("data:image/png"))


def package():
    frozen()
    audit=read_json(D/"audit.json")
    require(audit["passed"] and audit["seal"]==digest(SEAL),"audit")
    files={}
    for f in D.rglob("*"):
        if not f.is_file() or f.name in {"运行交接.md",TITLE+".md","tables.json","frames.npz","states.npy"}:
            continue
        p=f.relative_to(D)
        if p.parts[0] in ("received","log") or "blocks" in p.parts or "trajectories" in p.parts:
            continue
        if f.suffix in (".csv",".md",".html",".json",".png",".npz",".npy",".log",".gz") or f.name=="runs05e4.tar.gz.sha256":
            files[p.as_posix()]=f
    files["template/"+TITLE+".md"]=D/(TITLE+".md")
    for name in ("collect","validate","independent","regression","ind_eval","regress_eval","mask","timing","summary","audit","cases","secondary"):
        f=D/"log"/(name+".log")
        if f.exists() and f.stat().st_size and "Traceback" not in f.read_text(encoding="utf8"):
            files["log/"+f.name]=f
    for pattern in ("quadworld/*05e4.py","configs/stage05e4*.json","scripts/stage05e4/*.py","scripts/stage05e4/*.sh",
                    "outputs/stage05e4/holdout_design.json","outputs/stage05e4/holdout_strata.csv",
                    "outputs/stage05e4_ready/正式训练准备记录.md","outputs/stage05e4_ready/upload.json"):
        for f in Path(".").glob(pattern):
            if f.suffix==".py":
                compile(f.read_bytes(),f.as_posix(),"exec")
            files[f.as_posix()]=f
    for m in ("classifier","full"):
        for seed in (2027,2028,2029):
            path=Path(f"outputs/stage05e3/formal/B_{m}_{seed}/best.pt")
            files[path.as_posix()]=path
    for name,f in files.items():
        if f.suffix in (".csv",".md",".html",".json",".log",".py",".sh"):
            require(not re.search(rb"(?i)(\b[a-z]:[\\]|@[\w.-]*seetacloud|BEGIN [A-Z ]*PRIVATE KEY|gh[pousr]_[a-zA-Z0-9]{30})",f.read_bytes()),name)
    sums="".join(digest(f)+"  "+n+"\n" for n,f in sorted(files.items()))
    path=D/"QuadWorld-05E4-final.zip"
    with zipfile.ZipFile(path,"w",zipfile.ZIP_DEFLATED,compresslevel=2) as z:
        for k,f in sorted(files.items()):
            z.write(f,k)
        z.writestr("SHA256SUMS",sums)
    with zipfile.ZipFile(path) as z:
        require(z.testzip() is None and len(z.namelist())==len(files)+1,"CRC")
        for line in z.read("SHA256SUMS").decode().splitlines():
            h,k=line.split("  ",1)
            require(hashlib.sha256(z.read(k)).hexdigest()==h,k)
    h=digest(path)
    Path(str(path)+".sha256").write_text(h+"  "+path.name+"\n",encoding="ascii",newline="\n")
    print("PASS",len(files)+1,path.stat().st_size,h)


if __name__=="__main__":
    render()
    package()
