"""Serial CPU inference on fixed validation windows, excluding disk and network time."""
from time import perf_counter_ns
import os,platform
import numpy as np
import torch
from .net05e3 import network
from .data05e3 import ROOT,Frames,SEEDS,MODELS,require,write_csv,write_json,verify,utc,check_pack
from .data02 import statistics
from .infer05e3 import model_files
from .baseline03a import model_load,score


@torch.inference_mode()
def main():
    torch.set_num_threads(4)
    torch.set_num_interop_threads(1)
    check_pack()
    d=Frames("A","validation")
    anchors=d.ends[np.random.default_rng(2027).choice(len(d.ends),288,replace=False)]
    rows=[]
    output=ROOT/"latency"
    output.mkdir(exist_ok=True)
    raw={}
    for m in MODELS:
        for arm in "AB":
            for seed in SEEDS:
                path,h=model_files(m,seed,arm)[-1]
                verify(path,h)
                if m=="xgb":
                    model=model_load(m,path)
                    model.set_params(n_jobs=6)
                    def run(x):
                        return score(model,statistics(x)[None])[0]
                else:
                    model=network(m,"cpu")
                    model.load_state_dict(torch.load(path,map_location="cpu",weights_only=True))
                    model.eval()
                    def run(x):
                        return model(torch.from_numpy(((x-d.mean)/d.scale)[None]))[0].sigmoid()[0,2].item()
                times=[]
                for end in anchors:
                    tic=perf_counter_ns()
                    value=run(d.raw[end-24:end+1])
                    ms=(perf_counter_ns()-tic)/1e6
                    require(np.isfinite(value),"score")
                    times.append(ms)
                values=np.array(times[32:])
                raw[f"{arm}_{m}_{seed}"]=values
                rec=dict(m=m,arm=arm,s=seed,median_ms=np.median(values),p95_ms=np.quantile(values,.95),
                    mean_ms=np.mean(values),over20ms=int((values>20).sum()),samples=len(values))
                print(rec,flush=True)
                rows.append(rec)
    write_csv(output/"summary.csv",rows)
    np.savez_compressed(output/"ms.npz",anchors=anchors,**raw)
    write_json(output/"run.json",dict(utc=utc(),cpu=platform.processor(),cores=os.cpu_count(),
        torch_threads=4,xgb_jobs=6,torch=str(torch.__version__),warmup=32,measured=256))


if __name__=="__main__":
    main()
