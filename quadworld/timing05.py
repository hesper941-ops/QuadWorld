"""Single-thread CPU replay on fixed validation windows, no fitting."""
import sys
import os
from pathlib import Path
from time import perf_counter_ns
import platform
import gc
import numpy as np
from threadpoolctl import threadpool_limits
from .alarm05 import (OUT, DATA, SEAL, A, B, C, SPEC, SEEDS, read_json, write_json, verify,
                      digest, require, metadata, utc)
from .data02 import statistics


def windows():
    rows=metadata()
    with np.load(C/"validation/index.npz") as z:
        ids=np.flatnonzero(z['label_valid'][:,2])
        sel=np.random.default_rng(SPEC['timing']['seed']).choice(ids,330,replace=False)
        ep,t=z['episode_index'][sel],z['control_frame'][sel]
    hist=[]
    for i,k in zip(ep,t):
        path=DATA/rows[i]['file']
        verify(path,rows[i]['sha256'])
        with np.load(path) as z:
            hist.append(z['input_45'][k-24:k+1])
    return np.array(hist),sel


def measure(fn):
    times=[]
    gc.collect()
    gc.disable()
    try:
        for k in range(330):
            begin=perf_counter_ns()
            fn(k)
            times.append((perf_counter_ns()-begin)/1e6)
    finally:
        gc.enable()
    return times[30:]


def main(family):
    require(read_json(SEAL)['spec']==SPEC and SPEC['timing']==dict(threads=1,warmup=30,samples=300,seed=2027),"timing protocol")
    log=dict(start=utc(),freeze=digest(SEAL),cpu=platform.processor(),python=platform.python_version(),system=platform.system(),records=[])
    hist,sel=windows()
    log['validation_rows']=sel.tolist()
    def save(m,seed,task,times,error):
        if task!="state":
            require(error<1e-4, (m,error))
        item=dict(model=m,seed=seed,task=task,median_ms=float(np.median(times)),p95_ms=float(np.percentile(times,95)),
                  max_abs_check=float(error))
        print(item,flush=True)
        log['records'].append(dict(**item,ms=times))

    if family=="trees":
        import joblib,sklearn,xgboost
        log.update(sklearn=sklearn.__version__,xgboost=xgboost.__version__)
        x=statistics(hist)
        def load(rec):
            p=A/rec['model_file']
            verify(p,rec['artifact_sha256'][p.name])
            if rec['model']=='rf':
                estimator=joblib.load(p)
            else:
                estimator=xgboost.XGBClassifier()
                estimator.load_model(p)
            estimator.set_params(n_jobs=1)
            return estimator
        with threadpool_limits(limits=1):
            for seed in SEEDS:
                for m in ('rf','xgb'):
                    records=sorted([r for r in read_json(A/'frozen.json')['main'] if r['model']==m and r['seed']==seed],
                                   key=lambda r:r['horizon_index'])
                    models=[load(r) for r in records]
                    err=0.
                    for model,r in zip(models,records):
                        with np.load((A/r['model_file']).parent/'scores.npz') as z:
                            ref=z['scores'][np.searchsorted(z['row'],sel)]
                        err=max(err,float(np.abs(model.predict_proba(x)[:,1]-ref).max()))
                    def one(i):
                        return models[2].predict_proba(x[i:i+1])[0,1]
                    def three(i):
                        return [mod.predict_proba(x[i:i+1])[0,1] for mod in models]
                    save(m,seed,"risk_1s",measure(one),err)
                    save(m,seed,"risk_all",measure(three),err)
    elif family=="sequence":
        import torch
        from .rssm04 import RSSM
        from .sequence03b import LSTMModel
        torch.set_num_threads(1)
        torch.set_num_interop_threads(1)
        log['torch']=torch.__version__
        norm=read_json(DATA/'normalization.json')['sequence_45']
        mean,scale=[np.array(norm[k],np.float32) for k in ('mean','scale')]
        x=torch.from_numpy((hist-mean)/scale)
        with torch.inference_mode(),threadpool_limits(limits=1):
            save("hold","","state_copy",measure(lambda i:np.repeat(hist[i,-1:,:30],3,axis=0)),0)
            for root in (B,C):
                cfg=read_json(root/'run.json')['effective']
                for r in read_json(root/'frozen.json')['models']:
                    m,seed=r['model'],r['seed']
                    net=LSTMModel(m,cfg['hidden_size']) if root==B else RSSM(cfg,m)
                    verify(root/r['weights'],r['weights_sha256'])
                    net.load_state_dict(torch.load(root/r['weights'],map_location="cpu",weights_only=True))
                    net.eval()
                    def forward(i):
                        out=net(x[i:i+1])
                        logits,state=out if root==B else (out.logits,out.states)
                        return logits.sigmoid().numpy() if logits is not None else state.numpy()
                    with np.load(root/'validation'/f'{m}_{seed}.npz') as z:
                        state_only=m=='forecast'
                        ref=z['predicted_state' if state_only else 'scores'][sel]
                        pred=np.concatenate([forward(i) for i in range(330)])
                        if state_only:
                            pred=pred*scale[:30]+mean[:30]
                            # Compare each physical channel with the same mixed tolerance as 04C.
                            np.testing.assert_allclose(pred,ref,atol=1e-4,rtol=1e-4)
                            print("state replay",seed,"max normalized error",np.max(np.abs(pred-ref)/scale[:30]),flush=True)
                        err=np.abs(pred-ref).max()
                    save(m,seed,'state' if state_only else 'risk_all',measure(forward),err)
    else:
        raise ValueError(family)
    log['end']=utc()
    write_json(OUT/('cpu_'+family+'.json'),log)


if __name__=="__main__":
    main(sys.argv[1])
