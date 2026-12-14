# 历史同案例观察层与CPU直接选择

## 集成方式

主launcher先将恢复的历史runtime置于sys.path，再导入本目录的`case_observer.install`。在创建原memory之前调用：

```python
handle = install(cache_path, metadata={
    "run_id": run_id,
    "benchmark_sha256": benchmark_sha256,
    "memory_sha256": memory_sha256,
    "checkpoint_sha256": checkpoint_sha256,
    "skillhub_sha256": skillhub_sha256,
})
try:
    run_original_launcher()
finally:
    handle.close()
```

默认仅包装已选历史runtime中的`agentic_model_selection.embedding_memory.DualEncoderCaseMemory.search`。也可在memory已经构造后传`memory=memory`，但两种模式不能同时使用。缓存必须是本次运行的新文件，观察层拒绝覆盖或追加旧缓存。

观察层以原参数对象调用原方法，并返回**同一个结果列表对象**，不复制结果用于下游、不改顺序、不改分数、不改元信息或提示。仅将历史案例快照写入旁路JSONL。原方法异常仍按同一个异常对象重新抛出；观察文件写入或序列化失败不会改变原search的返回，而会记录观察错误并使最终评分不完整。

launcher提供的四个资产SHA必须取自本次严格资产审计，不能填写夜间探索资产。建议另加原完整命令、runtime源码hash和policy字段，特别是Curator深度5、eval_batch_size8、guided_retrieval=false、elite_mode=false，以补充观察层不直接控制的运行设置。

## 观察范围与字段

缓存记录：query ID/file_name、query原48候选顺序、实际top_m/leave-one-out参数、3453记忆数量、embedding batch和dtype、Curator alpha、按原顺序完整20条返回案例、每案例全部历史候选排名和metrics、原全记忆base_rates、查询可观察输入的前后hash、案例序列化前后hash、原search耗时，以及原方法的module/qualname/文件路径。

原query时间序列和meta_features仅用于前后hash核验，缓存不写目标候选性能表；不调用query.ranked_candidates，不读取query.candidates的性能值。`query_candidate_scores_read=false`只表示这一点。原meta_features可能含anomaly_rate/type_value，观察层会读取它们计算一致性hash，**不能声称观察过程完全不读标签相关字段或采用无标签协议**。

`retrieval_score`始终是原search实际返回值。规则匹配时通常为Curator融合分数；无规则匹配时原代码直接返回余弦分数，观察层不改变或补做归一化。此实现只观察search返回，不额外重跑原始检索；因此不能仅凭该缓存得到重排前Top20。

关闭handle后写`<cache>.summary.json`。主流程异常中断或观察写入异常时，即使有部分行，也不得将其当完整基线缓存。

## CPU直接选择与评分

待主流程完成并关闭观察层后运行：

```bash
CUDA_VISIBLE_DEVICES='' python strict_history/rerun/score_same_cases.py \
  --cache PATH_TO_OBSERVED_CASES.jsonl \
  --output strict_history/rerun/same_case_cpu_results \
  --require-complete
```

默认使用冻结的`strict_history/audit/encoder_assets.json`与恢复的历史runtime。只读取案例缓存和原评估文件；不调用encoder、LLM或候选检测器。

固定输出五种基线，不根据结果挑选：

1. `curated_first_case_best`：Curator首例原历史排名前5。
2. `same20_mean_vus_pr`：同20条案例的历史VUS-PR均值。
3. `same20_weighted_vus_pr`：按max(returned_score,0)加权；全零时退回均值并显式计数。
4. `same20_original_aggregate_prior`：直接调用原memory的0.65排名效用+0.35 VUS-PR函数；保留其原零权重行为。
5. `same20_actor_visible_prior`：直接调用原`_model_prior_payload`，保留prior_lift四舍五入、复合排序和返回顺序。支持配置不足5项时，仅为辅助Top5指标按原候选顺序补齐并显式计数；Top1不变。

除直接使用原先验返回顺序外，新数值基线同分按query原候选顺序处理，不使用目标真实排名，也不改成字典序。

每个case必须提供完整唯一48候选、有限VUS-PR和有效local_rank，且query必须有唯一20case。任何缺失都不跳过case、不按可用子集重算、不用目标分数填补；五基线统一将该query记为undefined。缺少原base_rates则仅可见prior基线undefined，并说明原因。

选择阶段函数`choose`只接收cache记录。完成选择后才加载原目标性能进行评分。复用原`evaluate_one_result(...,top_k=5)`，保留`predicted_top1_vus_pr`、`oracle_top1_vus_pr`、`top1_vus_pr_regret`等原字段。这里regret是绝对性能差，非归一化比例。

报告保留全部1452query的分母。任一方法未完整定义时，其主宏平均为null；已定义子集的均值只放`defined_only_diagnostic`，不能当主结果。KDD21/N-MSL/N-SMP/SMD先各自取均值，再四组等权平均；全样本加权平均仅诊断。`--require-complete`对缺失、重复、观察异常或未知query返回退出码2，仍保存完整问题报告。

输出：`scored.jsonl`、`report.json`。同20案例不代表所有方法看到的信息完全相同：数值均值使用完整历史性能，LLM还使用目标描述、原规则提示及Reviewer；报告中已明确这一范围。

## 验证与冻结状态

- 观察层5项CPU合同测试通过：原返回对象identity、参数/输入/RNG不变、class/instance包装恢复、原异常identity、观察失败不改返回、拒绝覆盖缓存。
- 评分6项CPU测试通过：原排序/公式、统一缺失策略、零权重行为、原候选顺序破平局、缓存/配置检查、缺少base_rates。
- 空缓存全1452query集成检查通过：每方法0定义/1452未定义、主宏平均null、退出码2。

已冻结观察层：
- `case_observer.py` SHA-256：`d2954fc8e49a8b4925565de855965bb0ccbebb649099d28784f63f6f735b9bfa`
- `test_case_observer.py` SHA-256：`3ad013033ca3e105a1ee7eb1d07c1c6e54cd03567b4855a70027b6944ec3650f`

本目录未修改冻结历史源码。运行时及vLLM环境、完整主流程参数和历史对齐由父任务另行负责。
