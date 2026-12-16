"""Render local stage 03A acceptance materials from measured outputs."""

import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path
from subprocess import check_output

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from .baseline03a import HORIZONS, metrics
from .baseline_cache import csv_rows, digest, read_json, write_json


PALETTE={"rf":"#215d77","xgb":"#b04831"}
MODEL_NAMES={"rf":"Random Forest","xgb":"XGBoost"}


def emit(fig,output,name):
    fig.savefig(output/name,dpi=170,bbox_inches="tight",facecolor="white")
    plt.close(fig)


def plots(root,config,frozen):
    figs=root/"figures"
    figs.mkdir(exist_ok=True)
    for split in ("validation","test","unknown"):
        fig,axs=plt.subplots(1,3,figsize=(11,3.6),sharex=True,sharey=True,layout="constrained")
        for h,ax in enumerate(axs):
            for r in frozen["main"]:
                if r["horizon_index"]!=h:
                    continue
                first=r["seed"]==config["seeds"][0]
                if split=="validation":
                    path=(root/r["model_file"]).parent/"pr.npz"
                else:
                    path=root/"evaluation"/split/f'{r["key"]}_pr.npz'
                with np.load(path,allow_pickle=False) as data:
                    ax.plot(data["recall"],data["precision"],color=PALETTE[r["model"]],
                            alpha=1 if first else .24,lw=1.4 if first else .85,
                            label=MODEL_NAMES[r["model"]] if first else None)
            ax.grid(alpha=.22,zorder=0)
            ax.set(xlabel="Recall",title=f'{config["horizons_s"][h]:.1f} s',xlim=(0,1),ylim=(0,1.01))
        axs[0].set_ylabel("Precision")
        axs[0].legend(frameon=False,fontsize=8)
        fig.suptitle(f"Precision–recall curves · {split} · three seeds")
        emit(fig,figs,f"pr_{split}.png")

    measurements=csv_rows(root/"confusion_matrices.csv")
    for split in ("validation","test","unknown"):
        fig,axs=plt.subplots(2,3,figsize=(8.8,5.8),layout="constrained")
        for model,axes in zip(("rf","xgb"),axs):
            for h,ax in enumerate(axes):
                r=next(q for q in measurements if q["model"]==model and q["split"]==split and
                       int(q["seed"])==config["seeds"][0] and float(q["horizon_s"])==config["horizons_s"][h])
                m=np.array([[int(r["tn"]),int(r["fp"])],[int(r["fn"]),int(r["tp"])]])
                d=m/m.sum(axis=1,keepdims=True)
                ax.imshow(d,cmap="Blues",vmin=0,vmax=1)
                for i,j in np.ndindex(2,2):
                    ax.text(j,i,f"{m[i,j]:,}\n{d[i,j]:.1%}",ha="center",va="center",
                            color="white" if d[i,j]>.6 else "#1c2938",fontsize=8)
                ax.set(xticks=[0,1],yticks=[0,1],xlabel="Predicted",ylabel="True",
                       title=f'{MODEL_NAMES[model]} / {config["horizons_s"][h]:.1f} s')
        fig.suptitle(f'Confusion matrices · {split} · seed {config["seeds"][0]}')
        emit(fig,figs,f"confusion_{split}.png")

    rows=csv_rows(root/"scale_validation_aggregate.csv")
    fig,ax=plt.subplots(figsize=(7.0,4.0),layout="constrained")
    for hz,c in zip(config["horizons_s"],("#215d77","#6a598a","#b04831")):
        records=sorted((r for r in rows if float(r["horizon_s"])==hz),key=lambda r:int(r["train_percent"]))
        ax.errorbar([int(r["train_percent"]) for r in records],[float(r["ap_mean"]) for r in records],
                    yerr=[float(r["ap_sd"]) for r in records],marker="o",capsize=3,color=c,label=f"{hz:.1f} s")
    ax.set(xticks=config["scale_percent"],xlabel="Share of training trajectories (%)",ylabel="Validation AP",
           title="XGBoost data scale · mean ± sample SD over three seeds")
    ax.grid(alpha=.25)
    ax.legend(frameon=False)
    emit(fig,figs,"scale_validation.png")


def audit(root,frozen):
    result=read_json(root/"test_completion.json")
    assert result["freeze_sha256"]==digest(root/"frozen.json")
    full_metrics=csv_rows(root/"metrics_by_seed.csv")
    confusion=csv_rows(root/"confusion_matrices.csv")
    assert len(full_metrics)==len(confusion)==54
    assert Counter(r["split"] for r in full_metrics)=={"validation":18,"test":18,"unknown":18}
    config=read_json(root/"experiment_config.json")
    stage02=Path(config["dataset"])
    reference={r["split"]:r for r in read_json(stage02/"split_checks.json")["split_checks"]}
    for split in ("validation","test","unknown"):
        with np.load(root/f"{split}_prediction_index.npz",allow_pickle=False) as archive:
            label=archive["label"]
            np.testing.assert_array_equal(archive["valid"],label!=-1)
        for item in frozen["main"]:
            h=item["horizon_index"]
            key=item["key"]
            path=(root/item["model_file"]).parent/"scores.npz" if split=="validation" else (
                root/"evaluation"/split/f"{key}_scores.npz")
            with np.load(path,allow_pickle=False) as packed:
                ix=packed["row"]
                prob=packed["scores"]
            np.testing.assert_array_equal(ix,np.flatnonzero(label[:,h]!=-1))
            assert np.isfinite(prob).all() and 0<=prob.min()<=prob.max()<=1
            got=metrics(label[ix,h],prob,item["threshold"])
            assert got["positives"]==reference[split][f"positive_{HORIZONS[h]}"]
            assert got["negatives"]==reference[split][f"negative_{HORIZONS[h]}"]
            published=next(r for r in full_metrics if r["key"]==key and r["split"]==split)
            assert all(str(v)==published[n] if v is not None else published[n]=="" for n,v in got.items())
    scale=csv_rows(root/"scale_membership.csv")
    groups={(seed,pct):{r["source_group"] for r in scale if int(r["seed"])==seed and int(r["percent"])==pct}
            for seed in sorted({int(r["seed"]) for r in scale}) for pct in (10,25,50,100)}
    for seed in sorted({k[0] for k in groups}):
        sets=[groups[seed,pct] for pct in (10,25,50,100)]
        assert [len(s) for s in sets]==[315,788,1575,3150]
        assert sets[0]<sets[1]<sets[2]<sets[3]
        assert sets[3]=={r["source_group"] for r in csv_rows(stage02/"splits.csv") if r["split"]=="train"}
    assert len(csv_rows(root/"scale_validation_metrics.csv"))==36
    log=[json.loads(line) for line in (root/"run.jsonl").read_text(encoding="utf-8").splitlines()]
    assert next(i for i,r in enumerate(log) if r["event"]=="freeze") < next(
           i for i,r in enumerate(log) if r["event"]=="heldout_open")
    git_head=check_output(["git","rev-parse","main"],text=True).strip()
    assert check_output(["git","rev-parse","origin/main"],text=True).strip()==git_head
    write_json(root/"delivery_checks.json",dict(passed=True,predictions_recomputed=54,
               three_seed_main_model_count=18,xgboost_scale_result_count=36,
               nested_group_counts=[315,788,1575,3150],stage02_archive_main=git_head,
               freeze_sha256=digest(root/"frozen.json"),source_sha256=frozen["stage02_sha256"],
               result_sha256={file.name:digest(file) for file in sorted(root.glob("*.csv"))},
               figure_sha256={file.name:digest(file) for file in sorted((root/"figures").glob("*.png"))}))


def num(row,metric):
    mean=row[metric+"_mean"]
    sd=row[metric+"_sd"]
    if not mean:
        return "不适用"
    return f"{float(mean):.4f} ± {float(sd):.4f}" if sd else f"{float(mean):.4f}"


def markdown(root,config,frozen):
    aggregate=csv_rows(root/"metrics_aggregate.csv")
    trials=csv_rows(root/"performance_trial.csv")
    val=csv_rows(root/"validation_metrics.csv")
    scales=csv_rows(root/"scale_validation_aggregate.csv")
    slices=csv_rows(root/"slice_metrics_aggregate.csv")
    check=read_json(root/"delivery_checks.json")
    cache=[read_json(root/"cache"/split/"manifest.json") for split in ("train","validation","test","unknown")]
    chosen={(r["model"],float(r["horizon_s"])):float(r["ap_mean"]) for r in aggregate if r["split"]=="test"}
    unknown={r["model"]:r for r in aggregate if r["split"]=="unknown" and float(r["horizon_s"])==1.0}
    lines=[
      "# QuadWorld 阶段 03A 验收记录","",
      "本阶段完成 Random Forest 与 XGBoost 的传统分类基线，实验使用冻结的阶段 02 数据与本机 CPU。","",
      f"- 阶段 02 归档提交为 `{check['stage02_archive_main']}`，本地与远端 `main` 对齐。",
      f"- 训练及评估使用三个随机种子 {', '.join(map(str,config['seeds']))}。选择参数、各模型阈值及权重均已在测试前封存。",
      f"- 测试评价依据的冻结文件 SHA-256 为 `{check['freeze_sha256']}`，配置冻结时间为 {frozen['frozen_utc']}。",
      f"- 主时距 1.0 s 的同分布测试 AP 均值为 Random Forest **{chosen['rf',1.0]:.4f}**、XGBoost **{chosen['xgb',1.0]:.4f}**。",
      "","## 训练和选择口径","",
      "输入沿用 25 帧历史派生的 255 维统计特征，包括 42 个动态通道的六项统计和当前三维指令。缓存按轨迹批量派生特征并以 Float32 内存映射读取。训练用 1/5 间隔抽窗，抽样相位由轨迹 ID 固定。同一规模下使用全部选定轨迹。验证、测试及未知组合保持完整有效时间分辨率。特征保持物理单位。",
      "",
      "实测特征缓存记录数依次为 "+ "、".join(f'{row["split"]} {row["rows"]:,}' for row in cache)
      +"。训练与验证缓存分别耗时 "+ " 和 ".join(f'{row["elapsed_s"]:.2f} s' for row in cache[:2])
      +"，同一份缓存复用于各随机种子和模型。",
      "",
      "每个模型和时距在首个种子用全轨迹训练规模比较两个预设参数组合，按固定验证集 AP 选择。另两个种子使用同一组选中参数重训。每个时距及种子的分类阈值由验证集 F1 最大值确定，并列取较高阈值。两类样本权重均按各次拟合实际使用的训练有效标签计数，公式为总数除以两倍的对应类别样本数。切窗、权重、阈值和模型选择均沿用冻结划分。",
      "",
      "| 小规模试跑 | 训练轨迹 | 1.0 s 拟合时间 | 峰值 RSS | 验证 AP |",
      "| --- | ---: | ---: | ---: | ---: |",
    ]
    for row in trials:
        lines.append(f'| {MODEL_NAMES[row["model"]]} | {row["train_episode_count"]} | {float(row["fit_wall_s"]):.2f} s | '
                     f'{float(row["peak_rss_bytes"])/2**20:.1f} MiB | {float(row["ap"]):.4f} |')
    lines.extend(["","正式模型拟合耗时包含模型 fit，总体资源统计以每次训练的本地计时为准。峰值内存为每约 20 ms 采样的 RSS，包含进程和派生工作进程。峰值跨模型比较时保留运行顺序影响。","",
                  "| 正式拟合 | 运行次数 | 拟合耗时范围 | 最大采样峰值 RSS |","| --- | ---: | ---: | ---: |"])
    for name in MODEL_NAMES:
        selected=[row for row in val if row["model"]==name]
        times=[float(row["fit_wall_s"]) for row in selected]
        peak=max(float(row["peak_rss_bytes"]) for row in selected)/2**20
        lines.append(f"| {MODEL_NAMES[name]} | {len(selected)} | {min(times):.2f}–{max(times):.2f} s | {peak:.1f} MiB |")
    lines.extend(["","## 三时距分类结果","",
      "AP 使用 average_precision_score。下表为三个种子的均值 ± 样本标准差，分类指标用各自冻结阈值。按工况切片时，分母缺失的指标记为不适用。",
      "",
      "| 集合 | 模型 | 时距 | AP | Precision | Recall | F1 |","| --- | --- | ---: | ---: | ---: | ---: | ---: |"])
    for row in sorted(aggregate,key=lambda r:(("validation","test","unknown").index(r["split"]),r["horizon_s"],r["model"])):
        values=" | ".join(num(row,key) for key in ("ap","precision","recall","f1"))
        lines.append(f'| {row["split"]} | {MODEL_NAMES[row["model"]]} | {row["horizon_s"]} s | {values} |')
    lines.extend(["",f'未知组合在 1.0 s 的 AP 为 RF {float(unknown["rf"]["ap_mean"]):.4f}、'
                  f'XGBoost {float(unknown["xgb"]["ap_mean"]):.4f}。沿用验证阈值时，'
                  f'召回率均低于 1%，RF 为 {float(unknown["rf"]["recall_mean"]):.2%}，'
                  f'XGBoost 为 {float(unknown["xgb"]["recall_mean"]):.2%}。该结果属于本次未知外力与低摩擦组合的泛化检验。',
                  "","每个种子的混淆矩阵、PR 数据及有效逐窗分数均已保存。代表图的混淆矩阵采用种子 "
                  f"{config['seeds'][0]} 并显示真实行归一化百分比与原计数。 ",
                  "[逐种子指标](metrics_by_seed.csv) · [混淆矩阵](confusion_matrices.csv) · [测试 PR](figures/pr_test.png) · [未知组合 PR](figures/pr_unknown.png)",
                  "","## XGBoost 规模敏感性","",
                  "每个随机种子在训练集内按工况和事件状态分层排定同源组顺序，四档规模嵌套。每档使用相同模型参数与训练抽窗间隔，并用同一完整验证集评价。100% 直接复用正式模型。","",
                  "| 训练轨迹占比 | 轨迹数 | 平均独立事件 | 平均入模窗口数（1.0 s） | AP 0.2 s | AP 0.5 s | AP 1.0 s |",
                  "| ---: | ---: | ---: | ---: | ---: | ---: | ---: |"])
    for pct in config["scale_percent"]:
        group={float(r["horizon_s"]):r for r in scales if int(r["train_percent"])==pct}
        one=group[1.0]
        lines.append(f'| {pct}% | {float(one["train_episode_count_mean"]):,.0f} | {float(one["train_events_mean"]):.1f} '
                     f'| {float(one["train_rows_mean"]):,.0f} | '+ " | ".join(
                         num(group[h],"ap") for h in config["horizons_s"])+" |")
    lines.extend(["","[训练组清单](scale_membership.csv) · [逐种子曲线数据](scale_validation_metrics.csv) · [规模敏感性图](figures/scale_validation.png)",
                  "","## 工况和扰动切片","",
                  "扰动真值只用于求得分后的分组。扰动前用首个扰动的实际开始时间为界。未知组合的冲击方向来自外力向量，另以冲击开始时刻切分冲击前后。以下为 1.0 s 的 AP 示例；三时距及各分组的样本和独立事件计数在完整切片表中。",
                  "","| 集合 | 分组 | 有效窗口 | 正例 | RF AP | XGBoost AP |","| --- | --- | ---: | ---: | ---: | ---: |"])
    match=defaultdict(dict)
    for row in slices:
        if float(row["horizon_s"])==1 and row["split"] in ("test","unknown") and row["axis"] in (
                "condition","disturbance_phase","unknown_push_direction"):
            match[(row["split"],row["axis"],row["group"])][row["model"]]=row
    for (split,axis,group),both in sorted(match.items()):
        rows=both["rf"]
        lines.append(f'| {split} | {axis}/{group} | {float(rows["n_mean"]):,.0f} | '
                     f'{float(rows["positives_mean"]):,.0f} | {num(rows,"ap")} | {num(both["xgb"],"ap")} |')
    lines.extend(["","[切片汇总](slice_metrics_aggregate.csv) · [逐种子切片](slice_metrics_by_seed.csv) · [验证集置换诊断](validation_permutation_summary.csv)",
                  "",
                  "置换诊断使用固定抽样的 20,000 个有效验证锚点，对首个种子的 1.0 s 模型作三次置换。分组包含投影重力、角速度、关节位置、关节速度、上一策略动作及指令，另报告每个模型内部重要度靠前的八项。结果描述预测关系，不作因果解释。",
                  "","## 复现和验收","",
                  "在同一冻结数据工作区使用 Python 3.13.5。依赖清单为项目根目录的 `requirements-baseline.txt`。同时设置 OPENBLAS_NUM_THREADS 和 MKL_NUM_THREADS 为 1，模型原生并行配置见封存文件。若独立复跑，可给每条命令指定同一个新输出目录。","",
                  "```powershell",
                  "python -m quadworld.baseline_cache --out outputs/stage03a-reproduction",
                  "python -m quadworld.baseline03a --out outputs/stage03a-reproduction --trial",
                  "python -m quadworld.baseline03a --out outputs/stage03a-reproduction",
                  "python -m quadworld.evaluate03a --out outputs/stage03a-reproduction",
                  "python -m quadworld.report03a --out outputs/stage03a-reproduction",
                  "```","",
                  "[冻结模型配置与阈值](frozen.json) · [验证集参数搜索](validation_search.csv) · [训练与评估日志](run.jsonl) · [交付复核](delivery_checks.json)",
                  "",
                  "模型文件、已保存的验证分数与相应记录位于 validation 目录，正式测试和未知组合预测位于 evaluation 目录。分数文件的 row 对应同一集合的 prediction_index.npz 中的行号。索引中的 episode_index 对应冻结划分的 raw_index，control_frame 为 50 Hz 控制帧号。模型权重与实验输出仅本地保存。阶段 03A 等待人工验收。",""])
    (root/"阶段03A验证记录.md").write_text("\n".join(lines),encoding="utf-8")


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--out",type=Path,required=True)
    args=cli.parse_args()
    config=read_json(args.out/"experiment_config.json")
    frozen=read_json(args.out/"frozen.json")
    plots(args.out,config,frozen)
    audit(args.out,frozen)
    markdown(args.out,config,frozen)
    print("Stage 03A acceptance report, figures and delivery checks written.",flush=True)
