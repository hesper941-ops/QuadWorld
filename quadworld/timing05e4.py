"""Balanced inference timing. Use a single clock and identical anchors for all variants."""
from time import perf_counter_ns
import platform
import numpy as np
import torch
import psutil
from .current05e4 import BASE,P,make
from .model05e4 import OUT,inputs
from .data05e3 import read_json,write_json,write_csv,verify,require,utc
from .train03b import environment


def smoke_paths():
    for r in read_json(OUT/"cpu/complete.json")["records"]:
        name=r["model"]
        for suffix,key in [(".pt","weights"),(".npz","scores")]:
            verify(OUT/"cpu"/(name+suffix),r[key])
        yield name,OUT/"cpu"/(name+".pt"),OUT/"cpu"/(name+".npz")
    folder=BASE/"smoke/current_2027"
    r=read_json(folder/"record.json")
    for f in ("best.pt","validation.npz"):
        verify(folder/f,r["files"][f])
    yield "current",folder/"best.pt",folder/"validation.npz"


@torch.inference_mode()
def benchmark(d,weights,device,folder):
    cfg=P["benchmark"]
    rng=np.random.default_rng(cfg["seed"])
    models={}
    for m,path in weights.items():
        net=make(m,device).eval()
        net.load_state_dict(torch.load(path,map_location="cpu",weights_only=True))
        models[m]=net
    names=list(models)
    require(names==P["reuse"]+P["train"] and cfg["blocks"]%len(names)==0,"order balance")
    n=cfg["block_size"]
    warm=cfg["warmup"]
    anchors=rng.choice(d.ends,warm+n*cfg["blocks"],replace=False)
    def sync():
        if device.type=="cuda":
            torch.cuda.synchronize(device)
    def infer(model,end):
        sync()
        t=perf_counter_ns()
        x=torch.from_numpy(((d.raw[end-24:end+1]-d.mean)/d.scale)[None]).to(device)
        sync()
        start=perf_counter_ns()
        pred=model(x)[0]
        sync()
        mid=perf_counter_ns()
        scores=pred.sigmoid()[0].tolist()
        blend=sum(scores)/3
        sync()
        stop=perf_counter_ns()
        require(0<=blend<=1,"score")
        return dict(ms=(stop-t)*1e-6,forward_ms=(mid-start)*1e-6)
    start=utc()
    for model in models.values():
        for end in anchors[:warm]:
            infer(model,end)
    raw=[]
    for j,b in enumerate(anchors[warm:].reshape(-1,n)):
        for pos,m in enumerate(np.roll(names,-j).tolist()):
            for l,end in enumerate(b):
                raw.append(dict(model=m,block=j,order=pos,index=j*n+l,end=int(end),**infer(models[m],end)))
    rows=[]
    for m in names:
        part=[x for x in raw if x["model"]==m]
        np.testing.assert_array_equal([x["end"] for x in part],anchors[warm:])
        a=np.array([x["ms"] for x in part])
        rows.append(dict(model=m,n=len(a),median_ms=np.median(a),p95_ms=np.quantile(a,.95),
                  p99_ms=np.quantile(a,.99),peak_ms=a.max(),over20=int((a>20).sum()),
                  forward_median_ms=np.median([x["forward_ms"] for x in part])))
    write_csv(folder/"latency.csv",rows)
    write_csv(folder/"times.csv",raw)
    write_json(folder/"timing.json",dict(start=start,finish=utc(),cfg=cfg,env=environment(device),
        threads=torch.get_num_threads(),interop=torch.get_num_interop_threads(),
        cpu_cores=psutil.cpu_count(logical=False),system=platform.system()))
    print(rows)


if __name__=="__main__":
    import argparse
    parser=argparse.ArgumentParser()
    parser.add_argument("--repeat",action="store_true")
    folder=BASE/"repeat" if parser.parse_args().repeat else BASE
    folder.mkdir(exist_ok=True,parents=True)
    torch.set_num_threads(P["benchmark"]["threads"])
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    benchmark(inputs("validation",True),{m:p for m,p,_ in smoke_paths()},torch.device("cpu"),folder)
