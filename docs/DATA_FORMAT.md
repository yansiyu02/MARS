# JSONL 数据格式

每行一个 JSON 对象；空行被忽略。可直接参考 `examples/demo_queries.jsonl` 和 `examples/demo_memory.jsonl`。

```json
{"sample_id":"query_001","file_name":"query_001.csv","time_series":[0.2,0.4,0.1],"meta_features":{"seasonal":false,"if_univariate":true},"candidates":["IsolationForest_{\"window_size\":16}","LOF_{\"window_size\":16}"],"candidate_ranks":{"IsolationForest_{\"window_size\":16}":1,"LOF_{\"window_size\":16}":2},"candidate_vus_pr":{"IsolationForest_{\"window_size\":16}":0.8,"LOF_{\"window_size\":16}":0.6}}
```

也支持 `candidate_metrics`，每个 candidate 的值包含 `local_rank` 和 `vus_pr`。兼容旧 `candidates_sorted_by_rank`/`input.time_series` 字段，但推荐无标签排序的 `candidates` 与顶层 `time_series`。

统一 CLI 的约束：
- 恢复实现仅支持有限数值的一维时间序列。二维多变量输入明确拒绝。
- 每行候选 ID 唯一，各查询/记忆记录的候选集合相同。TopK 不得超过候选数。
- 每个候选必须有有限的 `local_rank >= 1` 与 `vus_pr ∈ [0,1]`，这些是**离线评估标签**，不是 Actor 可用信息。
- `sample_id`（无则使用 `file_name`）经原 loader 标准化后不能冲突。
- 查询与训练记忆 sample ID 必须不重叠。不同 sample_id 不等于不同来源文件，请自己设计数据划分并审查来源泄漏。
- `meta_features` 必须是对象。历史规则入口可能读取 anomaly_rate 等标签相关字段，新演示不加入这些字段；是否无标签取决于你的真实输入，不能仅凭运行成功宣称无泄漏。

默认演示的指标数值是三角函数构造，**没有运行异常检测器**；保留 provenance 字段说明合成来源。24 条记忆和 4 条查询使用不同 ID，便于完整 Top20/Top5 流程检查。原 loader 不强制这些新检查，统一 CLI 的 doctor 会在执行前校验。
