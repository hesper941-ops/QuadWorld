"""Render the reviewed Markdown with embedded charts. Dependency: Markdown 3.8."""
from base64 import b64encode
from pathlib import Path
import re
import markdown
from .tables import D


def render():
    p=D/"阶段05E3正式实验报告.md"
    md=p.read_text(encoding="utf-8")
    for rel in re.findall(r"\]\(([^)]+)\)",md):
        assert (D/rel).is_file(),rel
    html=markdown.markdown(md,extensions=["tables","toc"])
    for f in (D/"figures").glob("*.png"):
        html=html.replace('src="figures/'+f.name+'"','src="data:image/png;base64,'+b64encode(f.read_bytes()).decode()+'"')
    html=html.replace("<table>",'<div class="scroll"><table>').replace("</table>","</table></div>")
    header="""<!doctype html><html lang="zh-CN"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>QuadWorld · 05E.3 增量训练与独立测试</title><style>
*{box-sizing:border-box}body{margin:0;background:#f1f5f7;color:#193246;font:16px/1.8 "Microsoft YaHei","Noto Sans CJK SC",sans-serif}
main{max-width:1190px;margin:28px auto;background:white;padding:5% 5% 6%;border-top:7px solid #04796c}
header{color:#04665f;font-weight:bold;font-size:14px;letter-spacing:.1em}
h1{line-height:1.4;margin:.55em 0 1em;font-size:2em}h2{border-top:1px solid #d5dfe5;padding-top:24px;margin-top:2.1em;font-size:1.48em}
h3{margin-top:2em;color:#134956;font-size:1.17em}strong{color:#005f54}a{color:#036f73}
.scroll{overflow-x:auto;margin:1.5em 0}table{font-size:14px;width:100%;border-collapse:collapse;white-space:nowrap;font-variant-numeric:tabular-nums}
tr:nth-child(even){background:#f0f6f7}th{background:#1e4259;color:white;font-weight:500;text-align:left}
td,th{padding:8px 10px;border-bottom:1px solid #dce6eb}img{display:block;width:100%;max-width:980px;margin:20px auto}
blockquote{margin:1em 0;padding:8px 22px;background:#eaf6f1;border-left:4px solid #008575}
code{word-break:break-all;font-size:.9em}p,li{max-width:70em}
@media print{body{background:white;font-size:11pt}main{margin:0;padding:0}h2,h3{break-after:avoid}tr,img{break-inside:avoid}
.scroll{overflow:visible}table{font-size:8pt;white-space:normal}td,th{padding:3px}th{color:#16334c;background:#eee}a{color:black}}
</style></head><body><main><header>QUADWORLD　/　05E.3　·　2026-12-17</header>"""
    p.with_suffix(".html").write_text(header+html+"</main></body></html>",encoding="utf8")
    print(p,html.count("<table>"),html.count("data:image/png"))


if __name__=="__main__":
    render()
