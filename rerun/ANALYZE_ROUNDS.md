# 严格历史复跑的逐轮统计

## 用途与输入要求

`analyze_rounds.py` 是独立CPU脚本，只读取JSONL，不加载模型、PyTorch或CUDA。

每个指定运行必须完整覆盖原始1452条目标。可以将同一次运行的三个分片一起传入 `--run`。脚本先核对所有指定运行的ID、query_index、file_name、唯一性及完整覆盖，再计算结果；任意运行不完整、重复或错位都会退出，不输出部分运行的总体结论。

原始benchmark必须保留四个单变量数据组及每条目标的48个 `candidate_vus_pr`。重新评分直接使用该表，不信任records中缓存的性能或oracle排名。原始遗憾定义为完整48候选最高VUS-PR减去所选候选的VUS-PR。

## 原始记录的已知限制

6d42的 `_build_actor_critic_eval_record` 在中间result中创建了 `rounds`，但随后 `evaluate_one_result` 返回固定评分字典，未保留rounds或interactions。最终records更新字段也未补回rounds。因此原records.jsonl通常只有最终选择、末次状态与轮数；`--save_raw_actor_text`并不能使逐轮记录出现在最终records中。

没有真实trace时，本脚本会报告：

- final可重新评分；
- 首轮Actor和首轮Reviewer的总体指标为null，缺失目标数明确列出；
- fallback状态未知，未观察到的轮次不当作零fallback；
- 不从 `final_source` 推断fallback，因为该字段比较整个排序字典，可能受置信度等非候选ID字段影响。

## 支持的独立观察性trace

父运行器可以在不改变原调用和返回值的前提下，将原调用参数旁存为每目标一行：

```json
{
  "dataset_id": "原query.dataset_id",
  "query_index": 0,
  "rounds": [
    {
      "round": 1,
      "actor_top_k": [{"candidate_id": "配置ID", "rank": 1}],
      "critic_accepted_top_k": [{"candidate_id": "配置ID", "rank": 1}],
      "critic_confidence": 0.8,
      "actor_parse_error": null,
      "critic_parse_error": null
    }
  ],
  "actor_output": {},
  "critic_output": {}
}
```

脚本读取原flat rounds字段，不使用顶层最终actor_output/critic_output倒推首轮。这两个额外字段可以完整保留，脚本不会修改。`file_name`可以额外提供，若提供则也核对。

通过 `--trace RUN_NAME` 关联本次运行的三个 `rounds.observed.jsonl`。旁存trace可以不完整，但总体阶段指标只有所有目标均可评分时才输出；缺失数量和已观察轮次的统计会明确列出。若records与sidecar同时含rounds且不一致，脚本拒绝继续。

## 阶段和统计定义

- `actor_first`：真实第1轮Actor排序。
- `reviewer_first_effective`：按显式给定的历史配置，将第1轮Reviewer接受的排序按原规则去重、限制候选范围并从Actor补足后的有效排序；Reviewer空排序按原规则回退Actor。
- `final`：原records的 `predicted_top_k`，不从其他字段重建。
- `reviewer_first_proposal`：逐目标额外保留Reviewer自身的接受排序；空返回没有独立选择性能，不用0替代。

每轮报告Actor到有效Reviewer排序的性能改善、下降、不变、候选变化和排序变化；从第2轮开始，也报告上轮有效排序到下一轮Actor的变化。所有变化均为描述性统计，不作因果解释。

排名状态区分缺失、格式错误、空排名、未知候选、重复候选、合法但不足Top5、完整合法Top5。fallback区分明确发生、明确未发生、已观察轮内未知，以及没有观察到的轮次。

重算最后一轮merge后，脚本会与原final候选ID序列核对。若不一致，会报错，要求核查输入trace或显式策略，不能静默使用自定义合并结果替代原结果。

原flat trace未保存各轮完整raw text，因此原始JSON有效率不可由这些字段得出；解析错误字段只按实际记录统计，缺失字段不当作“没有错误”。

## 必须显式提供merge策略

脚本不猜测缺失策略。调用时明确传入实际历史运行使用的配置。当前原历史默认策略对应：

```text
--top-k 5
--critic-accepts-ranking
--critic-accept-confidence-threshold 0
--critic-rerank-within-actor-top-k 0
```

这不同于停止阈值0.7：`critic_accept_confidence_threshold`控制是否采用Reviewer排序，`critic_early_stop_confidence`控制是否继续下一轮，不能混用。

## 调用示例

下列大写路径名是占位符，应替换为真实分片文件路径。脚本无需读取运行环境配置，也不会启动GPU。

```bash
python rerun/analyze_rounds.py \
  --benchmark assets/data/lm_evaluation_data.jsonl \
  --run repeat1 R1_A_RECORDS R1_B_RECORDS R1_C_RECORDS \
  --run repeat2 R2_A_RECORDS R2_B_RECORDS R2_C_RECORDS \
  --run repeat3 R3_A_RECORDS R3_B_RECORDS R3_C_RECORDS \
  --trace repeat1 R1_A_TRACE R1_B_TRACE R1_C_TRACE \
  --trace repeat2 R2_A_TRACE R2_B_TRACE R2_C_TRACE \
  --trace repeat3 R3_A_TRACE R3_B_TRACE R3_C_TRACE \
  --top-k 5 --critic-accepts-ranking \
  --critic-accept-confidence-threshold 0 \
  --critic-rerank-within-actor-top-k 0 \
  --output ANALYSIS_JSON \
  --per-target PER_TARGET_JSONL
```

不传 `--output` 时在标准输出打印JSON。所有输入文件SHA-256会写入报告。`--per-target`可选，用于保留逐目标与逐轮评分细节。

## 三次独立进程复跑的一致性

脚本按相同dataset_id比较三个完整运行：每个阶段的首选候选一致数量、完整排序一致数量、VUS-PR最大绝对差值、轮数一致数量，以及每个目标在所有运行中出现多少种首选配置。

这是固定checkpoint、固定原seed下的独立进程greedy复跑，不是三个训练随机种子。同一目标重复出现三次仍然是同一目标，脚本不把重复进程当作独立样本做置信区间或显著性检验。

## 测试

`test_analyze_rounds.py` 已有10项契约测试，全部通过，包括：

- 原flat sidecar结构、首轮阶段评分与merge；
- 缺trace、缺accepted字段、缺confidence不作默认填充；
- 全覆盖、重复ID、query_index冲突；
- trace冲突、轮数冲突与最后merge不一致；
- 与从归档中单独提取的纯CPU `_final_top_k` 函数核对候选ID行为；
- 重复运行按同目标比较，不扩大独立样本数；
- 部分阶段缺失时不输出总体均值；
- 真实原1452条benchmark与历史records覆盖及最终VUS-PR宏平均0.3912822610331218核对。

运行测试：

```bash
cd strict_history/rerun
PYTHONDONTWRITEBYTECODE=1 python -m unittest -v test_analyze_rounds.py
```
