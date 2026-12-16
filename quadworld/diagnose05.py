"""Post-hoc coverage and timing diagnostics. No selection or model changes."""
from hashlib import sha256
from pathlib import Path
import json
import numpy as np
from .alarm05 import (DATA,OUT,SEAL,SPEC,MODELS,SEEDS,read_json,verify,write_csv,require,digest,csv_rows)
from .evaluate05 import describe
from .summary05 import grouped


def main():
    receipt=read_json(OUT/'evaluated.json')
    verify(SEAL,receipt['freeze'])
    raw=csv_rows(DATA/'splits.csv')
    meta=describe(raw)
    records=[json.loads(l) for l in (DATA/'run.jsonl').read_text(encoding='utf8').splitlines()]
    # Independently reconstruct the final full-grid control frame from recorded simulation duration.
    last=np.floor(np.array([r['trajectory_duration_s'] for r in records])*50+1e-7).astype(int)
    reference=csv_rows(Path("stage04c/review/coverage.csv"))
    coverage=[]
    timing=[]
    matched=[]
    with np.load(DATA/'targets.npz') as z:
        mask=z['history_eligible']&z['label_valid'].any(axis=1)
        labels=z['label']
        off=z['episode_offsets']
    for split in ('train','validation','test','unknown'):
        parts=[]
        for i,r in enumerate(raw):
            if r['split']!=split:
                continue
            step=5 if split=="train" else 1
            first=int.from_bytes(sha256(r["trajectory_id"].encode()).digest()[:4],"little")%step
            k=np.flatnonzero(mask[off[i]:off[i+1]])[first::step]
            parts.append(np.column_stack((np.full_like(k,i),k)))
        e,t=np.concatenate(parts).T
        pos=labels[off[e]+t,2]==1
        left=last[e]-t
        for step in range(1,51):
            known=left>=step
            expected=next(r for r in reference if r['split']==split and int(r['step'])==step)
            require(int(expected['valid'])==known.sum() and int(expected['anchors'])==len(t),"coverage")
            coverage.append(dict(split=split,step=step,all_windows=len(t),valid=known.sum(),rate=known.mean(),
                                 positive_1s=pos.sum(),valid_in_positive_1s=(known&pos).sum(),
                                 positive_rate=known[pos].mean()))
        if split=="train":
            continue
        f=OUT/(split+'_windows.npz')
        verify(f,receipt["sha256"][f.name])
        with np.load(f) as z:
            np.testing.assert_array_equal(z["episode_index"],e)
            np.testing.assert_array_equal(z["control_frame"],t)
            start=np.array([r['first_s'] for r in meta],float)[e]
            push=np.array([r['push_s'] for r in meta],float)[e]
            down=np.array([r['direction']=='down' for r in meta])[e]
            a=t/50
            phases={'before_first':a<start-1e-9,'from_first_to_push':(a>=start-1e-9)&(a<push-1e-9),
                    'from_push':a>=push-1e-9}
            for m in MODELS:
                for seed in SEEDS:
                    key=f"{m}_{seed}"
                    score=z[key][:,2]
                    if split=="unknown":
                        # Identical episodes at all three time points, fixed V1 metadata.
                        i=np.unique(e[pos&down])
                        starts={a:k for k,a in zip(*np.unique(e,return_index=True)[::-1])}
                        def values(field,delta):
                            ticks=np.array([int(round(meta[a][field]*50))+delta for a in i])
                            j=np.array([starts[a] for a in i])
                            loc=j+ticks-t[j]
                            require(np.all(e[loc]==i) and np.all(t[loc]==ticks) and pos[loc].all(),"paired timing")
                            return score[loc]
                        before=values("first_s",-1)
                        prior=values("push_s",-1)
                        post=values("push_s",1)
                        for a,x,y,z1 in zip(i,before,prior,post):
                            matched.append(dict(model=m,seed=seed,id=meta[a]["id"],pre_friction=x,
                                                pre_push=y,post_push_20ms=z1,change=y-x))
                    alarm=np.zeros(len(e),bool)
                    alarm[z['alarm_'+key]]=True
                    for phase,k in phases.items():
                        selected=down&pos&k
                        if selected.any():
                            v=score[selected]
                            timing.append(dict(split=split,model=m,seed=seed,phase=phase,n=len(v),
                                    episodes=len(np.unique(e[selected])),p50=np.median(v),p95=np.quantile(v,.95),
                                    p99=np.quantile(v,.99),mean=v.mean(),issued=alarm[selected].sum()))
    write_csv(OUT/"dense_coverage.csv",coverage)
    write_csv(OUT/"downward_scores.csv",timing)
    write_csv(OUT/"matched_scores.csv",matched)
    comp=[]
    for tag,g in grouped(csv_rows(OUT/"events.csv"),["split","model","seed"]):
        value=np.array([float(i['lead_s']) for i in g if i["lead_s"]])
        comp.append(dict(**tag,events=len(g),hits=len(value),median_ms=np.median(value)*1000 if len(value) else None,
                         over20ms=(value>.02).sum(),at_least100ms=(value>=.1).sum(),at_least200ms=(value>=.2).sum()))
    write_csv(OUT/"lead_counts.csv",comp)
    for part in ['test','unknown']:
        for r in coverage:
            if r['split']==part and r['step'] in (1,5,10,25,50):
                print(part,r['step'],r['valid_in_positive_1s'],r['positive_1s'])
    print("200 step counts agree with 04C")


if __name__=="__main__":
    main()
