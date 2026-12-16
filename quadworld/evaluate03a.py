"""Evaluate frozen stage 03A estimators once, with post-inference disturbance slices."""

import argparse
from collections import defaultdict
from pathlib import Path
from time import perf_counter
import json

import numpy as np
from sklearn.metrics import average_precision_score
from threadpoolctl import threadpool_limits

from .baseline03a import HORIZONS, MemorySampler, log, metrics, model_load, pr_artifact, score
from .baseline03a import save_prediction_index, verify_cache
from .baseline_cache import Cache, csv_rows, digest, matrix_cache, read_json, write_csv, write_json
from .data02 import STATS_FIELDS


def gate(root):
    """Verify the sealed settings, model and score artifacts before feature access for test."""
    frozen=read_json(root/"frozen.json")
    assert frozen["selection_source"]=="validation" and frozen["selection_score"]=="average_precision"
    assert frozen["config_sha256"]==digest(root/"experiment_config.json")
    assert frozen["scale_membership_sha256"]==digest(root/"scale_membership.csv")
    assert frozen["validation_prediction_index_sha256"]==digest(root/"validation_prediction_index.npz")
    assert verify_cache(root,"train")["cache_sha256"]==frozen["train_cache"]
    assert verify_cache(root,"validation")["cache_sha256"]==frozen["validation_cache"]
    assert len(frozen["main"])==18 and len(frozen["all_fit_record_hashes"])==45
    for path,value in frozen["all_fit_record_hashes"].items():
        assert digest(root/path)==value
        record=read_json(root/path)
        directory=(root/path).parent
        assert all(digest(directory/name)==h for name,h in record["artifact_sha256"].items())
    for item in frozen["main"]:
        run=read_json(root/item["record_path"])
        assert run["threshold"]==item["threshold"] and run["parameters"]==item["parameters"]
        assert item["artifact_sha256"]==run["artifact_sha256"]
    return frozen


def perturbation_metadata(root,cache):
    records=[json.loads(line) for line in (Path(root)/"run.jsonl").read_text(encoding="utf-8").splitlines()]
    assert len(records)==5000
    group=cache.idx[:,0]
    times=cache.idx[:,1]*.02
    kinds=np.empty(len(records),dtype="U24")
    start=np.full(len(records),np.inf)
    push_start=np.full(len(records),np.inf)
    directions=np.full(len(records),"no_push",dtype="U16")
    event=np.zeros(len(records),dtype=bool)
    for i,re in enumerate(records):
        kinds[i]=re["kind"]
        event[i]=re["event_onset_s"] is not None
        effects=re["effects"]
        if effects:
            start[i]=min(e["start_s"] for e in effects)
        for effect in effects:
            if effect["kind"]=="push":
                push_start[i]=effect["start_s"]
                vertical=effect["force_world_n"][2]
                directions[i]="downward" if vertical<0 else ("upward" if vertical>0 else "horizontal")
    kinds=kinds[group]
    event=event[group]
    before=(times<start[group]-1e-9) & np.isfinite(start[group])
    after=(times>=start[group]-1e-9) & np.isfinite(start[group])
    assert np.all((kinds=="normal").astype(np.int8)+before+after==1)
    unknown=kinds=="unknown_combination"
    before_push=unknown & (times<push_start[group]-1e-9)
    after_push=unknown & ~before_push
    directions=directions[group]
    parts={("condition",str(kind)):kinds==kind for kind in np.unique(kinds)}
    if before.any():
        parts.update({("disturbance_phase","before"):before,("disturbance_phase","on_or_after"):after})
    for kind in np.unique(kinds[kinds!="normal"]):
        parts["condition_phase",str(kind)+"/before"]=(kinds==kind)&before
        parts["condition_phase",str(kind)+"/on_or_after"]=(kinds==kind)&after
    if unknown.any():
        assert set(directions[unknown]) <= {"horizontal","downward"}
        for direction in ("horizontal","downward"):
            match=unknown & (directions==direction)
            parts["unknown_push_direction",direction]=match
            parts["unknown_direction_push_phase",direction+"/before_push"]=match & before_push
            parts["unknown_direction_push_phase",direction+"/on_or_after_push"]=match & after_push
    return parts,event


def result_row(item,split,**values):
    return dict(key=item["key"],split=split,model=item["model"],seed=item["seed"],
                horizon_s=item["horizon_s"],threshold=item["threshold"],**values)


def summary(rows,keys,measurements,count_name="seeds"):
    groups=defaultdict(list)
    for row in rows:
        groups[tuple(row[k] for k in keys)].append(row)
    aggregates=[]
    for group,records in sorted(groups.items()):
        out=dict(zip(keys,group),**{count_name:len(records)})
        for name in measurements:
            values=[]
            for record in records:
                value=record[name]
                if value is not None and value!="" and value!="None":
                    values.append(float(value))
            out[name+"_mean"]=float(np.mean(values)) if values else None
            out[name+"_sd"]=float(np.std(values,ddof=1)) if len(values)>1 else None
            out[name+"_n"]=len(values)
        aggregates.append(out)
    return aggregates


def permutation_report(root,frozen,config):
    val=Cache(root/"cache/validation")
    pools={"gravity":range(0,18),"angular_rate":range(18,36),"joint_position":range(36,108),
           "joint_velocity":range(108,180),"previous_action":range(180,252),"command":range(252,255)}
    valid=np.flatnonzero(val.y[:,2]!=-1)
    rng=np.random.default_rng(766001)
    idx=np.sort(rng.choice(valid,20000,replace=False))
    x=val.x[idx]
    y=val.y[idx,2]
    rows=[]
    for item in frozen["main"]:
        if item["seed"]!=config["seeds"][0] or item["horizon_index"]!=2:
            continue
        model=model_load(item["model"],root/item["model_file"])
        if item["model"]=="xgb":
            model.set_params(n_jobs=config["cpu_threads"])
        baseline=average_precision_score(y,score(model,x))
        top=np.argsort(-model.feature_importances_,kind="stable")[:8]
        units=[(name,list(cols),"group") for name,cols in pools.items()]
        units.extend((STATS_FIELDS[i],[int(i)],"feature") for i in top)
        for name,cols,kind in units:
            for repeat in range(3):
                replacement=np.random.default_rng(4986+repeat).permutation(len(y))
                altered=x.copy()
                altered[:,cols]=x[replacement[:,None],cols]
                ap=average_precision_score(y,score(model,altered))
                rows.append(dict(model=item["model"],type=kind,feature=name,repeat=repeat+1,n=len(y),
                                 positives=int(y.sum()),reference_ap=float(baseline),permuted_ap=float(ap),
                                 ap_drop=float(baseline-ap)))
    write_csv(root/"validation_permutation.csv",rows)
    write_csv(root/"validation_permutation_summary.csv",
              summary(rows,("model","type","feature"),("reference_ap","permuted_ap","ap_drop"),"repeats"))
    np.savez_compressed(root/"validation_permutation_rows.npz",row=idx)


def evaluate(root):
    frozen=gate(root)
    original_hash=digest(root/"frozen.json")
    config=read_json(root/"experiment_config.json")
    dataset=Path(config["dataset"])
    if (root/"test_completion.json").exists():
        raise FileExistsError("Held-out evaluation has already completed in this output directory")
    log(root,"heldout_open",freeze_sha256=original_hash)
    for split in ("test","unknown"):
        cache_manifest=matrix_cache(dataset,root/"cache",split,1)
        assert cache_manifest["source"]==frozen["stage02_sha256"]
    main_rows=[]
    detailed=[]
    for split in ("validation","test","unknown"):
        cache=Cache(root/"cache"/split)
        parts,events=perturbation_metadata(dataset,cache)
        if split!="validation":
            save_prediction_index(root,cache,split)
        for item in frozen["main"]:
            h=item["horizon_index"]
            threshold=item["threshold"]
            ix=np.flatnonzero(cache.y[:,h]>=0)
            y=cache.y[ix,h]
            elapsed=None
            peak=None
            if split=="validation":
                with np.load((root/item["model_file"]).parent/"scores.npz",allow_pickle=False) as packed:
                    np.testing.assert_array_equal(packed["row"],ix)
                    scores=packed["scores"]
            else:
                folder=root/"evaluation"/split
                folder.mkdir(parents=True,exist_ok=True)
                model=model_load(item["model"],root/item["model_file"])
                if item["model"]=="xgb":
                    model.set_params(n_jobs=config["cpu_threads"])
                with MemorySampler() as mem, threadpool_limits(limits=1,user_api="blas"):
                    start=perf_counter()
                    scores=score(model,cache.x[ix])
                    elapsed=perf_counter()-start
                peak=mem.peak
                np.savez_compressed(folder/f'{item["key"]}_scores.npz',row=ix,scores=scores)
                pr_artifact(folder/f'{item["key"]}_pr.npz',y,scores)
                del model
            whole=metrics(y,scores,threshold)
            if split=="validation":
                assert read_json(root/item["record_path"])["validation"]==whole
            main_rows.append(result_row(item,split,**whole,score_wall_s=elapsed,score_peak_rss_bytes=peak))
            for (axis,group),mask in parts.items():
                sub=mask[ix]
                picked=ix[sub]
                vals=metrics(y[sub],scores[sub],threshold)
                episodes=cache.idx[picked,0]
                positive_rows=picked[y[sub]==1]
                detailed.append(result_row(item,split,axis=axis,group=group,**vals,
                    trajectories=len(np.unique(episodes)),
                    physical_event_trajectories=len(np.unique(episodes[events[picked]])),
                    positive_trajectories=len(np.unique(cache.idx[positive_rows,0]))))
        log(root,"evaluation_split_done",split=split,models=len(frozen["main"]))
        print(f"{split}: {len(frozen['main'])} frozen predictions evaluated",flush=True)
    write_csv(root/"metrics_by_seed.csv",main_rows)
    write_csv(root/"confusion_matrices.csv",[{k:v for k,v in row.items() if k in
              {"key","split","model","seed","horizon_s","threshold","tn","fp","fn","tp"}} for row in main_rows])
    write_csv(root/"metrics_aggregate.csv",summary(main_rows,("split","model","horizon_s"),(
              "ap","precision","recall","f1","prevalence","score_wall_s","score_peak_rss_bytes")))
    write_csv(root/"slice_metrics_by_seed.csv",detailed)
    write_csv(root/"slice_metrics_aggregate.csv",summary(detailed,("split","model","horizon_s","axis","group"),(
              "ap","precision","recall","f1","prevalence","n","positives","negatives","trajectories","positive_trajectories")))
    scale=csv_rows(root/"scale_validation_metrics.csv")
    write_csv(root/"scale_validation_aggregate.csv",summary(scale,("horizon_s","train_percent"),(
              "ap","precision","recall","f1","fit_wall_s","peak_rss_bytes","train_episode_count","train_events",
              "train_rows","train_positive","train_negative","full_train_control_updates")))
    permutation_report(root,frozen,config)
    assert digest(root/"frozen.json")==original_hash
    counts=defaultdict(int)
    for row in main_rows:
        counts[row["split"]]+=1
    assert dict(counts)=={"validation":18,"test":18,"unknown":18}
    write_json(root/"test_completion.json",dict(freeze_sha256=original_hash,counts=dict(counts),
               heldout_config_changes=0,scope="fixed validation, sealed test and unknown"))
    log(root,"heldout_complete",freeze_sha256=original_hash)


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--out",required=True,type=Path)
    evaluate(cli.parse_args().out)
