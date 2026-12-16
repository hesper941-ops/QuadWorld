"""Train and freeze the stage 03A Random Forest and XGBoost baselines."""

import argparse
from collections import defaultdict
from datetime import datetime, timezone
from importlib.metadata import version
import json
import platform
from pathlib import Path
from subprocess import check_output
from threading import Event, Thread
from time import perf_counter

import joblib
import numpy as np
import psutil
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import average_precision_score, precision_recall_curve
from threadpoolctl import threadpool_limits
from xgboost import XGBClassifier

from .baseline_cache import Cache, count_labels, digest, read_json, write_csv, write_json


HORIZONS = ("02", "05", "10")
MODELS = ("rf", "xgb")


def now():
    return datetime.now(timezone.utc).isoformat()


def log(root, event, **details):
    with (root/"run.jsonl").open("a", encoding="utf-8") as f:
        f.write(json.dumps(dict(utc=now(),event=event,**details),allow_nan=False)+"\n")


class MemorySampler:
    """Measure process RSS during model fitting or prediction, including child workers."""

    def rss(self):
        total = self.process.memory_info().rss
        for child in self.process.children(recursive=True):
            try:
                total += child.memory_info().rss
            except (psutil.NoSuchProcess, psutil.AccessDenied):
                continue
        return total

    def __enter__(self):
        self.process=psutil.Process()
        self.stop=Event()
        self.start_rss=self.peak=self.rss()
        self.thread=Thread(target=self.poll,daemon=True)
        self.thread.start()
        return self

    def poll(self):
        while not self.stop.wait(.02):
            self.peak=max(self.peak,self.rss())

    def __exit__(self,*args):
        self.stop.set()
        self.thread.join()
        self.peak=max(self.peak,self.rss())


def threshold_f1(y,scores):
    precision,recall,thresholds=precision_recall_curve(y,scores)
    p,r=precision[:-1],recall[:-1]
    f1=np.divide(2*p*r,p+r,out=np.zeros_like(p),where=(p+r)>0)
    # Highest threshold on a tie. Keep the test set entirely outside this function.
    return float(thresholds[np.flatnonzero(np.isclose(f1,f1.max(),atol=1e-12,rtol=0))[-1]])


def metrics(y,scores,threshold):
    pos=y==1
    pred=scores>=threshold
    tp=int((pos & pred).sum())
    fp=int((~pos & pred).sum())
    fn=int((pos & ~pred).sum())
    tn=len(y)-tp-fp-fn
    return dict(n=len(y),positives=tp+fn,negatives=tn+fp,prevalence=(tp+fn)/len(y) if len(y) else None,
                ap=float(average_precision_score(y,scores)) if tp+fn else None,
                precision=tp/(tp+fp) if tp+fp else None,recall=tp/(tp+fn) if tp+fn else None,
                f1=2*tp/(2*tp+fp+fn) if 2*tp+fp+fn else None,
                tn=tn,fp=fp,fn=fn,tp=tp)


def pr_artifact(path,y,scores):
    precision,recall,thresholds=precision_recall_curve(y,scores)
    np.savez_compressed(path,precision=precision,recall=recall,thresholds=thresholds)


def nested_episodes(cache,seed,percents):
    strata=defaultdict(list)
    assert len({e["source_group"] for e in cache.episodes})==len(cache.episodes)
    for e in cache.episodes:
        strata[(e["kind"],e["event"])].append(e)
    rng=np.random.default_rng(seed)
    common=[]
    for _,rows in sorted(strata.items()):
        ordered=sorted(rows,key=lambda a:a["episode_id"])
        for rank,index in enumerate(rng.permutation(len(ordered))):
            common.append(((rank+.5)/len(ordered),float(rng.random()),ordered[index]))
    common.sort(key=lambda row:row[:2])
    n=len(common)
    return {pct:[row[2] for row in common[:(n*pct+50)//100]] for pct in percents}


def make_model(name,candidate,config,seed):
    design=config[name][candidate]
    threads=config["cpu_threads"]
    if name=="rf":
        return RandomForestClassifier(**design,random_state=seed,n_jobs=threads,
                                      criterion="gini",max_features="sqrt",bootstrap=True)
    return XGBClassifier(**design,random_state=seed,n_jobs=threads,device="cpu",tree_method="hist",
                         objective="binary:logistic",eval_metric="logloss",max_bin=96,
                         subsample=.85,colsample_bytree=.85,min_child_weight=4,reg_lambda=2,verbosity=0)


def model_load(name,path):
    if name=="rf":
        return joblib.load(path)
    m=XGBClassifier()
    m.load_model(path)
    return m


def score(model,x):
    return np.asarray(model.predict_proba(x)[:,1],dtype=np.float64)


def save_prediction_index(root,cache,split):
    path=root/f"{split}_prediction_index.npz"
    np.savez_compressed(path,episode_index=cache.idx[:,0],control_frame=cache.idx[:,1],label=cache.y,
                        valid=cache.y!=-1)


def model_parameters(model):
    return {key:("NaN" if isinstance(v,float) and np.isnan(v) else v)
            for key,v in model.get_params().items()}


def fit_one(root,train,val,selected,config,name,h,seed,pct,candidate,pilot=False):
    key=f"{name}_h{HORIZONS[h]}_s{seed}_p{pct}_c{candidate}"
    directory=root/("pilot_models" if pilot else "validation")/key
    directory.mkdir(parents=True,exist_ok=True)
    record_path=directory/"run.json"
    model_path=directory/("model.joblib" if name=="rf" else "model.ubj")
    model=make_model(name,candidate,config,seed)
    spec=dict(key=key,model=name,horizon_s=config["horizons_s"][h],horizon_index=h,seed=seed,
              train_percent=pct,candidate=candidate,pilot=pilot,parameters=model_parameters(model),
              train_episode_count=len(selected),train_events=sum(x["event"]=="True" for x in selected),
              full_train_control_updates=sum(int(x["control_updates"]) for x in selected))
    selections=sorted(selected,key=lambda row:int(row["begin"]))
    membership=[x["episode_id"] for x in selected]
    if record_path.exists():
        prev=read_json(record_path)
        assert all(prev[k]==v for k,v in spec.items()) and prev["train_episode_ids"]==membership
        for path,want in prev["artifact_sha256"].items():
            assert digest(directory/path)==want
        return prev
    log(root,"fit_start",key=key,pilot=pilot)
    with MemorySampler() as mem, threadpool_limits(limits=1,user_api="blas"):
        prep=perf_counter()
        ix=np.concatenate([np.arange(int(row["begin"]),int(row["end"])) for row in selections])
        ix=ix[train.y[ix,h]!=-1]
        x=train.x[ix]
        y=np.asarray(train.y[ix,h])
        counts=np.bincount(y,minlength=2)
        assert (counts>0).all()
        weights=len(y)/(2*counts)
        w=weights[y]
        positive_runs=len(np.unique(train.idx[ix[y==1],0]))
        assert positive_runs==spec["train_events"]
        prep_s=perf_counter()-prep
        t=perf_counter()
        model.fit(x,y,sample_weight=w)
        fit_s=perf_counter()-t
    del x,y,w
    if name=="rf":
        joblib.dump(model,model_path,compress=3)
    else:
        model.save_model(model_path)
    tv=perf_counter()
    valid=val.y[:,h]!=-1
    hold=np.flatnonzero(valid)
    truth=val.y[hold,h]
    scores=score(model,val.x[hold])
    threshold=threshold_f1(truth,scores)
    computed=metrics(truth,scores,threshold)
    validation_s=perf_counter()-tv
    np.savez_compressed(directory/"scores.npz",row=hold,scores=scores)
    pr_artifact(directory/"pr.npz",truth,scores)
    paths=("scores.npz","pr.npz",model_path.name)
    result=dict(**spec,train_episode_ids=membership,train_positive_trajectories=positive_runs,
                train_rows=int(counts.sum()),train_negative=int(counts[0]),train_positive=int(counts[1]),
                class_weight_negative=float(weights[0]),class_weight_positive=float(weights[1]),
                threshold=threshold,validation=computed,fit_wall_s=fit_s,prep_wall_s=prep_s,
                validation_wall_s=validation_s,peak_rss_bytes=mem.peak,initial_rss_bytes=mem.start_rss,
                model_file=model_path.relative_to(root).as_posix(),record_path=record_path.relative_to(root).as_posix(),
                artifact_sha256={p:digest(directory/p) for p in paths},finished_utc=now())
    write_json(record_path,result)
    log(root,"fit_done",key=key,pilot=pilot,ap=computed["ap"],fit_s=fit_s,peak_rss=mem.peak)
    print(f"{key} AP={computed['ap']:.5f}, fit={fit_s:.2f}s, peak RSS={mem.peak/2**20:.1f} MiB",flush=True)
    return result


def overview(record):
    keys=("key","model","seed","horizon_s","train_percent","candidate","train_episode_count","train_events",
          "full_train_control_updates","train_positive_trajectories","train_rows","train_positive","train_negative",
          "class_weight_negative","class_weight_positive","threshold","fit_wall_s","prep_wall_s","peak_rss_bytes")
    return {**{k:record[k] for k in keys},**record["validation"]}


def verify_cache(root,split):
    folder=root/"cache"/split
    manifest=read_json(folder/"manifest.json")
    assert all(digest(folder/name)==sha for name,sha in manifest["cache_sha256"].items())
    return manifest


def run_trial(root,config,train,val):
    small=nested_episodes(train,config["seeds"][0],[10])[10]
    rows=[fit_one(root,train,val,small,config,m,2,config["seeds"][0],10,0,pilot=True) for m in MODELS]
    write_csv(root/"performance_trial.csv",[overview(row) for row in rows])
    return rows


def freeze(root,config,train,val,trial):
    freeze_file=root/"frozen.json"
    config_file=root/"experiment_config.json"
    if config_file.exists():
        assert read_json(config_file)==config
    else:
        write_json(config_file,config)
    if freeze_file.exists():
        assert read_json(freeze_file)["config_sha256"]==digest(config_file)
        print("Training was already frozen.",flush=True)
        return
    trial_records=run_trial(root,config,train,val)
    if trial:
        return
    assert len(trial_records)==2
    save_prediction_index(root,val,"validation")
    first=config["seeds"][0]
    memberships={s:nested_episodes(train,s,config["scale_percent"]) for s in config["seeds"]}
    groups=[]
    for s,plans in memberships.items():
        for pct,selected in plans.items():
            groups.extend(dict(seed=s,percent=pct,rank=i,episode_id=e["episode_id"],source_group=e["source_group"],
                               kind=e["kind"],event=e["event"]) for i,e in enumerate(selected))
    write_csv(root/"scale_membership.csv",groups)
    selection=[]
    main=[]
    scales=[]
    for name in MODELS:
        for h in range(3):
            candidates=[fit_one(root,train,val,memberships[first][100],config,name,h,first,100,c)
                        for c in range(len(config[name]))]
            chosen=max(candidates,key=lambda v:(v["validation"]["ap"],-v["candidate"]))
            selection.extend(dict(overview(c),selected=c["candidate"]==chosen["candidate"]) for c in candidates)
            main.append(chosen)
            for seed in config["seeds"][1:]:
                main.append(fit_one(root,train,val,memberships[seed][100],config,name,h,seed,100,chosen["candidate"]))
            if name=="xgb":
                for seed in config["seeds"]:
                    for pct in config["scale_percent"]:
                        if pct!=100:
                            scales.append(fit_one(root,train,val,memberships[seed][pct],config,name,h,seed,pct,
                                                  chosen["candidate"]))
    scales.extend(run for run in main if run["model"]=="xgb")
    assert len(main)==18 and len(scales)==36
    write_csv(root/"validation_search.csv",selection)
    write_csv(root/"validation_metrics.csv",[overview(run) for run in main])
    write_csv(root/"scale_validation_metrics.csv",[overview(run) for run in scales])
    relevant=main+[row for row in scales if row["train_percent"]<100]
    frozen=dict(frozen_utc=now(),selection_source="validation",selection_score="average_precision",
                threshold_rule="maximum validation F1, higher threshold breaks ties",
                config_sha256=digest(config_file),scale_membership_sha256=digest(root/"scale_membership.csv"),
                stage02_sha256=verify_cache(root,"train")["source"],
                train_cache=verify_cache(root,"train")["cache_sha256"],
                validation_cache=verify_cache(root,"validation")["cache_sha256"],
                validation_prediction_index_sha256=digest(root/"validation_prediction_index.npz"),
                main=[{k:row[k] for k in ("key","model","seed","horizon_index","horizon_s","threshold","model_file",
                                         "record_path","artifact_sha256","parameters")} for row in main],
                all_fit_record_hashes={row["record_path"]:digest(root/row["record_path"]) for row in relevant})
    write_json(freeze_file,frozen)
    log(root,"freeze",sha256=digest(freeze_file),main_models=len(main),scale_models=len(scales))
    print(f"Frozen {len(main)} main models and thresholds, SHA-256 {digest(freeze_file)}",flush=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out",type=Path,required=True)
    parser.add_argument("--config",type=Path,default=Path("configs/stage03a.json"))
    parser.add_argument("--trial",action="store_true")
    args=parser.parse_args()
    root=args.out
    assert check_output(["git","branch","--show-current"],text=True).strip()=="main"
    config=read_json(args.config)
    verify_cache(root,"train")
    verify_cache(root,"validation")
    log(root,"training_session",trial=args.trial,git_head=check_output(["git","rev-parse","HEAD"],text=True).strip(),
        os=platform.platform(),logical_cpus=psutil.cpu_count(),phys_cpu=psutil.cpu_count(logical=False),
        package_versions={p:version(p) for p in ("xgboost","scikit-learn","numpy","scipy","psutil","joblib")})
    freeze(root,config,Cache(root/"cache/train"),Cache(root/"cache/validation"),args.trial)
