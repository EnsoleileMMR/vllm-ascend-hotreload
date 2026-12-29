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

## 检查修改点和分支

```bash
hr try --workload batch.json --coverage diff --benchmark 0
```

例如在 `Sampler.get_logprobs_dims` 中只改了 `and` 右边的比较。函数每次都会进入，但如果左边为假，Python 会跳过右边。

```diff
-    if max_num_logprobs == NO_LOGPROBS and max_token_ids == 0:
+    if max_num_logprobs == NO_LOGPROBS and max_token_ids < 1:
         return None
```

单条请求设置 `logprobs=3` 时，`max_num_logprobs` 是 3，未请求分数的标记 `NO_LOGPROBS` 是 -1。`3 == -1` 为假，所以即使函数每步都调用，右侧也一次都不执行。若只指定四个 `logprob_token_ids`，左侧为真，右侧会计算 `4 < 1`，结果为假。两种请求都不进入 `return None`，但只有后者能验证新的比较。

在简版 `coverage.diff.points` 中按 `file`、`symbol` 和 `span` 找到右侧的 `role=change` 项，路径以 `.test.values[1]` 结尾。单条请求执行四步时，各组预期如下。

| Agent 负载 | 右侧 workload 的 start / truthy / falsy | 结论 |
| --- | --- | --- |
| 不请求分数 | 4 / 4 / 0 | HIT，四次都进入提前返回 |
| 请求 `logprobs=3` | 0 / 0 / 0 | MISS，四次都在左侧短路 |
| 仅指定四个 token ID | 4 / 0 / 4 | HIT，比较了四次，都继续执行后续代码 |

### 同一次修改可能需要不同的测试用例

```diff
-    if ready and (cached or is_prefetched()):
-        return 1
+    if ready and (cached and is_prefetched()):
+        return int(1)
     return 0
```

当 `ready=False` 时，两个修改点都被跳过。当 `ready=True, cached=False` 时，进入内层条件后立即得到假值。此时内层 `and` 已命中，`is_prefetched()` 和修改后的返回语句都没有执行。要验证第二个修改点，需要让三个条件都为真。

1. 对比进程中实际安装的父版本和本次候选的抽象语法树（AST）。连续热更新时以最近安装的版本为准。先配对语句和操作数，再递归比较字段，记录内层 `.test.values[1].op` 和返回值的变化。空行和注释不参与配对。
2. 只在验证窗口为可观测位置生成临时探针。每个 `change` 点的 `edits` 列出它代表的 AST 差异。无法独立观察的区域进入 `omitted`。父条件和未修改的操作数可作为 `context` 帮助定位短路原因，不能代替修改点。汇总时核对修改清单和采样证据。
3. 先检查 `coverage.diff.status` 和 `omitted`，再查看各点的 `precision` 及 `workload`。每项同时提供 `canary` 与 `workload`，只按后者的首个事件判定 HIT 或 MISS。自检命中不能替代 Agent 负载命中。

例如把原来的 `x = slow()` 放进新增的 `else`，并在 `if` 中加入 `x = fast()`。能唯一配对时，框架记录新的判断和快速路径，保留的 `x = slow()` 不会再算一处修改。若两个分支都复制了旧语句，无法唯一确定对应关系，报告会列出配对歧义。

### 结果能说明什么

| 位置或情况 | 可观察的事件与边界 |
| --- | --- |
| 赋值、返回、调用、抛出异常等普通语句 | `statement.reached` 表示到达语句。一条语句中多个算术或参数修改可共享一个点。例如 `return f(x), g(y)` 中若 `f` 抛异常，不能据此断言 `g` 已调用 |
| `if/elif` 和直接返回或赋值的条件表达式 | `decision` 记录 test / then / else。只改一个分支时，检查该分支的标记 |
| 条件中的嵌套 `and/or/not`、比较和 `while` 测试 | `condition` 记录 start / truthy / falsy。进入子表达式并不保证所有操作数都求值。发生异常时可能只有 start |
| 直接返回或赋值的短路表达式和条件表达式分支 | `operand.start` 只表示开始求值。保留 Python 返回的原对象，避免额外调用 `__bool__` |
| `for` 和 `while` | `loop` 记录进入循环、迭代次数和自然结束。`break` 不算自然结束。修改 `for` 迭代源时看 start，修改目标时看 `binding.bound`，空迭代不会绑定目标 |
| `try/except/else/finally`、`with`、`match/case` | 结构和头部未变时，递归分析内部语句。新增结构或修改异常类型、上下文管理器、模式及守卫等，整段保守标为 `UNSUPPORTED_REGION` |
| 嵌在调用或容器里的条件表达式、推导式、生成器表达式、链式比较 | 不把外层执行推断成内部命中。无法安全细分时记录 `INNER_EVALUATION` 或 `UNMAPPED_CHANGE` |
| 纯删除、新旧多段无法一一对齐、移动或重复歧义 | 分别记录 `OLD_ONLY`、`UNPAIRED_OLD_REGION`、`AMBIGUOUS_MOVE_OR_REPEAT`。不为已经删除的代码生成零次命中 |
| 文档字符串、无可执行值的注解等 | 记录 `DOCSTRING` 或 `NO_EXECUTABLE_VALUE`。不推断运行时效果 |

- `COMPLETE` 表示按所列粒度完成映射，允许同时包含 HIT 和 MISS。整体插入或替换的子树可作为一个差异区域，不保证给每个词法符号、子表达式或文本行单独计数。`PARTIAL` 表示存在无法判定的区域，仍可使用其他有证据的点。证据缺失、计数不一致或清单校验失败时为 `UNKNOWN`。验证未执行时为 `NOT_RUN`。后两种结果都不能当作零次命中。
- 单个参与方共享 96 个计数槽。每个定义的任一版本最多遍历 4096 个 AST 节点，单序列最多 512 项，最多记录 192 个差异字段和 96 个遗漏区域，路径最长 320 个字符。超限时整个相关定义放弃修改点插桩，报告 `LIMIT`，函数入口仍由原机制统计。
- 路径按候选函数计，旧侧删除范围使用父版本下标。`span=[起行,起列,止行,止列]` 来自冻结的候选源码，行从 1 起算，列为从 0 起算的 UTF-8 字节偏移，止列不含在内。同一定义的点合计全部参与 rank 和接收对象，完整回执 `diff_coverage.rows` 保留每个 rank 的三组向量。入口可按对象查看。
- 仅适用于仓库已准入、无需重新捕获或联合切换的 L0 Python 定义试跑。统计范围是指定负载的带探针验证窗口，无法区分同一批内的单条请求，也不证明设备算子执行或性能收益。封存后换回原候选字节码，沿用原有正确性、性能和恢复检查。需要归因时拆分修改，保持负载和运行配置一致，比较多轮无探针基准结果。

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
