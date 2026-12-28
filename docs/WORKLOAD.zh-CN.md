# 用实际请求验证改动

有些实现只有特定请求才执行。例如 V2 采样器只有在指定候选 token 时才打包自选 ID。如果 `hr try` 返回 `outcome=NOT_HIT`，先确认 `baseline_restored=true`，再换能触发目标代码的样本。不要把未命中当作等价更新。

```bash
cat > batch.json <<'JSON'
{
  "prompts": [[101,117,120,129,171,199], [123,177,167,109,127]],
  "max_tokens": 4,
  "logprob_token_ids": [11,27,51,101]
}
JSON
hr try --request-id sampling-v2 --workload batch.json --benchmark 3
```

查看 `coverage`、`workload.matched`、`canary_match`、`performance.verdict` 和 `baseline_restored`。只有 `TRIAL_RESTORED` 表示本次试验成功并恢复。若决定保留，使用返回的 `apply` 数组或 `hr reload --trial sampling-v2`。输入随计划冻结。复用试验时，工具重新检查基线，不能同时换一份输入。正式回滚用 `hr rollback`，自动复核发布前的输出。

## 区分固定自检和指定负载

如果 `coverage.calls=1`，进入函数的可能只有固定自检。对托管的 L0 Python 定义试跑，可以单独检查自己的批次。

```bash
hr try --workload batch.json --coverage phases --benchmark 0
```

例如 `coverage.by_phase` 返回 `{"status":"COMPLETE","canary":1,"workload":0}`，表示固定自检进入了函数，指定批次没有进入。可以为目标路径调整输入后重跑。入口命中也不能保证某条具体分支已执行。

一次替换多个接收对象时，简版还会给出 `coverage.by_phase.by_receiver`。例如调用方两阶段分别命中 3 次和 2 次，辅助函数分别命中 3 次和 0 次，合计为 6 次和 2 次。只看合计会误以为负载覆盖了辅助函数，应按目标路径查看各自的次数。

- 只在显式请求时，在自检和带探针负载之间对每个参与角色多读一次状态。没有额外推理。关闭时保留原路径。
- `--full` 下查看 `evidence.phase_coverage.rows`，组部署在 `evidence.engine` 下。每行按角色、rank 和 `receivers` 排列，`counts` 依次记录重建后、自检后和指定负载后的累计入口次数。对相邻向量逐项做差。简版合计所有接收对象的增量。
- `NOT_RUN` 表示负载尚未开始，`UNKNOWN` 表示没有完整证据。两者都不能当作 0。原有整段命中检查、输出验证和性能判定保持不变。
- 负载读数只对应关闸期间的 `instrumented` 批次。不能据此判断某一条 prompt 或后续无探针计时样本的执行路径。更换模式或输入时使用新的请求 ID。

## 命中采样惩罚路径

默认请求可能跳过惩罚计算。可在同一批次设置正数 `repetition_penalty`，或范围为 `[-2, 2]` 的 `frequency_penalty` 和 `presence_penalty`。数值随试验计划一起冻结。以下输入包含重复 token，并比较候选分值。

```json
{
  "prompts": [[101, 103, 109, 101]],
  "max_tokens": 4,
  "repetition_penalty": 1.1,
  "frequency_penalty": 0.2,
  "presence_penalty": 0.1,
  "logprobs": 3
}
```

## 数据与开销

- 每份文件或标准输入最多 16 KiB，整个请求另受本地 IPC 大小限制。一次可传 1 到 16 个非空 token 序列，单条最长 4096，`max_tokens` 为 1 到 256，单批总生成数不超过 1024。引擎在暂停接单前检查词表、上下文和 SamplingParams。只使用非敏感测试数据，完整输入和结果保存在本地实验记录中。
- 确定性贪心解码，忽略 EOS。可选 `logprobs` 为 0 到 32，或 `logprob_token_ids` 为 1 到 32 个不同的词表 ID，二选一。省略时只比较自定义批次的 token。原有固定 canary 和各 Worker 的 logits 对照仍执行。
- 每个本地 DP 副本收到整批输入。源码定义更新在保留探针时先执行自定义批次，再移除探针验证和计时。候选与原版的输出、指定位置的分值和排名须一致。请求量越大，验证期间暂停接单的时间越长。预演 `hr reload --dry-run --workload batch.json` 只检查计划，实际输入限制以试跑为准。
- `--benchmark 0` 仅验证。启用计时后，每阶段先预热一批，再重复指定次数。吞吐按整批生成 token 数除以最慢请求耗时计算，包含恢复执行，排除请求入队。TTFT 和 TPOT 取该批最慢值，首个响应合并多个 token 时无法报告 TTFT。单 token 请求没有 TPOT。计时只覆盖内部固定批次，不代表外部 HTTP 并发压测结果。
- 只有候选吞吐量范围与前后两组基线完全分离、中位数差异超过前后基线漂移，且基线漂移不超过 5% 时，才可能判为提升或退化。每阶段少于 5 个样本时，差异还要超过 1%。完整回执中的 `min_effect_pct` 给出本轮阈值。这是筛选规则，不能替代独立复测。
- `matches_before` 分开报告固定 canary 的 token、采样分值及排名、完整 logits。未计时的源码试跑在没有其他验证请求时复用刚刚移除探针后的结果，`reused_unwrapped=true`。回滚之后仍会重新推理。

## 与已有脚本配合

数据集脚本输出上面的 JSON 后，管道交给 `hr try --workload - --full`。完整结果中取 `evidence.engine`，若无此字段则取 `evidence`。其中 `workload.candidate.first_replica.token_ids` 按输入次序返回首个副本的生成 ID，供本地脚本评分。每个副本的输出摘要在 `workload.candidate.replicas`。该评分发生在试跑完成后，不会自动批准变更。在服务进程内不执行外部脚本。

可额外传入 `--logprob-ref stock.json`，使用 [独立 HTTP 服务采集的逐位置参考](MANAGED.md) 对照原版、候选和恢复结果。查看 `reference_checks`。同时传入多个文件时只有一个可以使用标准输入。

现阶段支持有分批入队能力的本地引擎。P/D 配对、纯 API 进程组和改变数值语义的冷启动授权走各自的验证流程。尚未把自定义工作负载合并到这些流程。任意并发到达时间、流量回放和外部任意脚本的事务内评分仍需扩展。
