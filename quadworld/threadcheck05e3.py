"""Validation-only single-fit reproducibility audit."""
from .data05e3 import ROOT, Frames, read_json, digest, write_json, np, sha256
from quadworld.baseline03a import make_model
import os,tempfile
from pathlib import Path
from quadworld.baseline03a import score,model_load
from quadworld.alarm05 import A
from threadpoolctl import threadpool_info


def main():
    x=Frames('A')
    m=make_model('xgb',1,read_json('configs/stage03a.json'),2027)
    keep=x.y[:,2]>=0
    y=x.y[keep,2]
    m.fit(x.stats()[keep],y,sample_weight=(len(y)/(2*x.counts[2]))[y])
    out=ROOT/('log/omp'+os.environ['OMP_NUM_THREADS']+'.json')
    target=next(t for t in read_json('stage03a/frozen.json')['main'] if t['model']=='xgb' and t['seed']==2027 and t['horizon_index']==2)
    proof=dict(threads=os.environ['OMP_NUM_THREADS'],libraries=[(r["internal_api"],r["num_threads"]) for r in threadpool_info()],check=sha256(m.get_booster().save_raw(raw_format='ubj')).hexdigest(),old=target['artifact_sha256']['model.ubj'],new=digest(ROOT/'diagnostic_omp1/trees/A_xgb_2027/h2.ubj'))
    with tempfile.TemporaryDirectory(dir=ROOT) as tmp:
     f=Path(tmp)/'test.ubj';m.save_model(f);proof['saved']=digest(f)
    v=Frames('A','validation').stats()
    p=score(m,v)
    for name,path in [('T0',A/target['model_file']),('A',ROOT/'diagnostic_omp1/trees/A_xgb_2027/h2.ubj')]:
     prev=model_load('xgb',path)
     proof[name]=float(np.max(np.abs(p-score(prev,v))))
    print(proof);write_json(out,proof)


if __name__=="__main__":
    main()
