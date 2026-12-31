# V3 的三类日志

操作完成后，保存 V3 返回的 `session`、`request_id`。在服务的管理目录所在机器上，用同一用户及相同的 `ASCEND_HOTRELOAD_HOME` 读取。日志不依赖运行中的模型。重启产生多个会话时用 `--session` 指明原会话。**下列命令使用请求 ID**，事务的 `tx_id`、证据的 `evidence_id`、决议的 `receipt_id` 用途不同。

| 想回答的问题 | 使用方式 | 数据来源 |
|---|---|---|
| 候选装上了吗，发布放行了吗，这次执行命中了什么 | `hr log verifier` | apply、commit、baseline、collect 回执和对应控制端决议 |
| 回到了哪个版本，两个 Rank 和受管状态是否恢复 | `hr log rollback` | abort、显式回滚、检查点恢复、异常恢复或超时终态 |
| 什么场景得出的收益，原始数据在哪，最后怎样处理 | `hr log optimization` | Agent 显式提供的用例、基线和候选测量，关联上述回执 |

## 推荐用法

```bash
# 以下变量来自同一个服务的 V3 回执。TARGET 是 hr serve --name 指定的名字。
hr log verifier --target "$TARGET" --session "$SESSION" --request-id "$APPLY"
hr log verifier --target "$TARGET" --session "$SESSION" --request-id "$COMMIT" --verify-id "$COLLECT"
hr log rollback --target "$TARGET" --session "$SESSION" --request-id "$ROLLBACK" --verify-id "$RECHECK"
hr log optimization --target "$TARGET" --session "$SESSION" --file case.json
hr log optimization --target "$TARGET" --session "$SESSION" --last
```

- `--verify-id` 可省略。单独查看一次观测时直接使用 `--request-id "$COLLECT"`。未取证的发布可显示 `UNVERIFIED`。回滚的结构恢复与回滚后的推理观测分开显示。
- `hr log verifier --last` 返回最近写入的观测或基线回执。`hr log rollback --last` 返回最近的恢复操作记录。两者按文件修改时间查找，可能扫描历史目录。推荐保留 ID 直接读。候选自然超时后，把原 apply 请求 ID 交给 `hr log rollback`，原安装回执仍可回查。
- `hr log optimization --file -` 从标准输入读一条 JSON。每次显式写入产生新的 `log_id`，可用 `--id` 回读。按 ID 查询会顺序扫描，`--last` 只读文件尾部。不要在写入结果不确定时盲目重发。
- `code=LOG` 表示已读取，`LOG_RECORDED` 表示已记一轮。两者均不评价算法收益。查询只返回历史事实，`live_now=NOT_QUERIED`。需要实时状态时另用 V3 status。

## 选择 JSON 视图

默认保留 `hr.log/1` 的原有 JSON 和退出码。三种日志共用互斥的可选参数。

| 参数 | SDK | 用途 |
|---|---|---|
| `--compact` | `compact=True` | 优先读取范围、异常、分卡差异和证据 ID。单次验证最多返回 16 条答案，保留优化记录中的所有指标。 |
| `--detail` | `detail=True` | 读取操作和观测的留存证据，包括逐 Rank 状态、图程序、实际参数、修改点、输出差异位置。优化记录按引用回查回执，原回执缺失时保留测量和独立的 `evidence.code`。 |

```bash
hr log verifier --target "$TARGET" --session "$SESSION" --request-id "$COMMIT" --verify-id "$COLLECT" --compact
hr log verifier --target "$TARGET" --session "$SESSION" --request-id "$COLLECT" --detail
hr log rollback --target "$TARGET" --session "$SESSION" --request-id "$ROLLBACK" \
  --verify-id "$DIRECT_CHECK" --verify-id "$GRAPH_CHECK" --detail
hr log optimization --target "$TARGET" --session "$SESSION" --id "$LOG_ID" --compact
```

- `omitted_answers` 统计精简视图省略的项。`omitted_exceptions` 统计其中有缺口、差异或其他需要关注的项。若非零，请按 ID 读明细。V3 本身截断或未采集的数据不能由日志补齐。
- `verification.evidence.events_retained` 表示回执中是否有原始事件。希望离线保留逐事件证据时，取证阶段就要显式调用 `collect(..., detail=True)`。仍在服务内保留的原报告可通过 `Verifier.recorded(evidence_id)` 查询。日志读取不调用该接口。
- 命令行只输出 JSON。旧的两个文本视图、仅供展示的轮次号及 SDK 文本渲染函数已移除。由 Agent 保存轮次和请求 ID 的对应关系，用已有 JSON 向人解释测试条件、观测事实、覆盖缺口及操作。无需为生成说明再跑一次推理。
- 回滚按 ID 读取时可显式关联 1～8 个不同的 collect 请求。SDK 使用字符串或列表。多次验证分别放在 `verifications` 中，默认视图的 `verification` 兼容字段为列表末项。精简视图避免重复末项。不同窗口的执行、参数和图证据不会拼成一次命中。
- 回滚 `--last` 在现有扫描中检查最近写入的最多 8 份带恢复引用的后续观测，仅自动关联 `restored_parent` 引用与已确认回滚的回执、发布 ID、实例和修订相符的记录。若扫描候选超出上限，返回 `following_truncated`。文件时间可能并列或改变，准确追溯用显式 ID。`recheck=NOT_LINKED` 只表示本次查询未关联，`LINKED` 也不能代替具体的输出或回放结果。

### case.json 示例

替换两个请求 ID 和实测数据。下列数字仅用于说明格式。

```json
{
  "operation_id": "commit_request_id",
  "verify_id": "collect_request_id",
  "case": {
    "name": "decode-128-32-c1", "tool": "AISBench", "model": "Qwen4-35B-A3B-FP8",
    "tp": 2, "mode": "FULL_DECODE_ONLY", "input_tokens": 128, "output_tokens": 32,
    "requests": 30, "concurrency": 1, "warmup": 5, "seed": 17, "temperature": 0,
    "aggregation": "median", "instrumented": false
  },
  "change": "hc BLOCK_SIZE 1024 -> 512",
  "bracket": {
    "before": {"tpot_ms": 9.9, "qps": 1.98, "p95_ms": 100},
    "after": {"tpot_ms": 10.1, "qps": 2.02, "p95_ms": 100}
  },
  "trial": {"tpot_ms": 9.8, "qps": 2.04, "p95_ms": 106},
  "baseline_source": {"ref": "run-AA/metrics.json", "samples": 60, "failures": 0},
  "trial_source": {"ref": "run-B/metrics.json", "samples": 30, "failures": 0},
  "decision": "样本少，保留数据，回滚后再决定"
}
```

只需提供 `operation_id`、`case`、`trial`。用例至少包含 `tool` 和一个工作负载标识（`name`、`workload`、`recipe`、`dataset` 或 `input_digest`）。各字段使用短字符串、布尔值或有限数。用指标名标明单位，基线与候选的键集合须相同。百分比按 `100*(trial-baseline)/abs(baseline)` 计算，基线为零返回 `null`，省略基线则不输出变化率。正负号表示数值变化方向。

记录的 `case_id` 是用例内容摘要。可在来源里提供 `case_digest`、`version`、`instance`、`sha256`、`failures`、`samples` 和 `ref`。若显式给出用例摘要或候选版本、实例，工具会校验对应关系。性能数据标记为 `CALLER_SUPPLIED`，调用者负责负载可比、样本真实性和文件留存。工具不打开来源指向的文件，不启动评测。日志中的推理观测可能使用了独立的小输入，不能用其 Token 一致性替代整个性能集的精度结论。

单对照沿用 `baseline`。也可提供 `bracket.before` 和 `bracket.after`，工具按指标取两侧算术均值为基线，并独立记录 `metrics.bracket.drift_pct`（后测相对前测）。若同时提供 `baseline`，其值须等于均值。示例的 QPS 增加 2%，P95 延迟增加 6%，日志不替 Agent 做取舍。`decision` 是调用方提供的意图。实际执行回滚须核对 Rollback Log。

### Python SDK

```python
from vllm_ascend_hotreload.tools import Verifier, Rollback, OptimizationLog

async def save_round(target, commit, collect, rollback, case, before, after):
    s = commit["session"]
    verify = Verifier(target, protocol=3, session=s)
    recover = Rollback(target, protocol=3, session=s)
    log = OptimizationLog(target, session=s)
    proof = await verify.log(commit["request_id"], verify_id=collect["request_id"])
    undo = await recover.log(rollback["request_id"])
    record = await log.record(
        operation_id=commit["request_id"], verify_id=collect["request_id"],
        case=case, baseline=before, trial=after, decision="恢复原版")
    return proof, undo, record
```

三个调用可独立使用。若只需写一轮结果，直接调用 `record` 即可。它复用回执校验逻辑，无需预先调用两种查询。常驻 Agent 可用 SDK 避免重复启动 Python。在提交、放弃或恢复接单后处理日志，避免占用候选租约。计时看 `elapsed_ns`，包含本地调度和读写，不包含 CLI 冷启动或终端打印。

### 回滚前预订，回滚后按需取证

以下是图模式恢复到原生 base 的可选示例。假设 `v` 和 `rb` 使用同一个 V3 服务与会话，`kernel` 是已登记的原始入口，`base` 为发布前的可信基线，`inputs` 与其一致。实际调用需核对各步返回码，操作状态不明时不得重复发起回滚。

```python
point = await rb.status()
ticket = await v.arm(on="rollback", point_id=point["point_id"], objects=[kernel],
                     graph="capture", parameters="BLOCK_SIZE,grid")
if ticket["code"] != "OBSERVER_ARMED":
    raise RuntimeError(ticket["code"])
undo = await rb.rollback(point_id=point["point_id"], observe_id=ticket["observe_id"])
if undo["code"] != "ROLLED_BACK":
    raise RuntimeError(undo["code"])
check = await v.collect(
    source="base", objects=[kernel], execution=True,
    parameters="BLOCK_SIZE,grid,capture.BLOCK_SIZE,capture.grid",
    graph="capture,replay,route", descriptors=["1"],
    inputs=inputs, output="tokens", baseline_id=base["baseline_id"], reuse=True, detail=True)
if check["code"] != "OBSERVED":
    raise RuntimeError(check["code"])
log = await rb.log(undo["request_id"], verify_id=check["request_id"], compact=True)
```

该组合要求服务支持 `base_graph_window`，直接发射与回放共享同一批输入。回滚到已发布的非原生父版使用对应活动入口。没有预订时仍可单独检查回放。只有同一窗口按对象、Rank、图规格、物理程序和重建代次核对过的捕获与回放关联，才能说明目标参与了已回放的图。只测规格 1 不代表已覆盖其余规格。Eager 模式可省略预订和图选项。

## 证据与边界

- `operation.state=INSTALLED` 只描述当时的隔离候选。`RELEASED` 需要控制端决议、版本和事务身份、各 Rank 切换、清理与放行记录一致。直接放弃候选等路径使用 `RECOVERY_RECEIPT`。遇到缺证或矛盾保留 `UNCONFIRMED`，不能据此重试写操作。
- `verification.scope.complete` 衡量所选范围的证据完整性。仍须核对各 `answers` 中的 `HIT`、`NOT_HIT`、`MATCH`、`OUTPUT_MISMATCH` 等。主机 Triton 发射不证明设备完成。图模式看按 Rank、图规格和代次关联的 `graph.joins`。捕图与直接发射分列。
- `link=CANDIDATE` 要求同一实例、版本、计划和事务。提交时还核对观测 ID 是否在该次事务中。`SAME_REVISION` 说明相同已发布修订，时间依据是回执写入顺序，不能证明两者之间没有其它请求。文件时间不是硬件计时。
- `rollback.restoration=CONFIRMED` 描述受管绑定、图和数据恢复。无受保护数据时该项是 `NOT_APPLICABLE`。结构恢复没有执行图回放或推理，另附的 `verification` 才能回答实际执行问题。工作区源码可能仍有编辑。
- `UNKNOWN_REQUEST`、`AMBIGUOUS_SESSION`、`WRONG_OPERATION`、`EVIDENCE_MISMATCH` 或 `NO_TERMINAL_RECEIPT` 表示指定数据不可用或无法关联。超时终态在释放管理锁后写入，可能尚未落盘。日志缺失时不要推断恢复成功。
- 两类回执视图按需读取，不新增逐请求日志或 Worker RPC。只有无调用者的租约到期恢复另存一份终态，失败不改变恢复结果。显式优化记录以用户私有权限追加到会话目录的 `optimization.jsonl`，每条最多 64 KiB，文件锁、校验和与落盘同步用于控制并发及识别损坏。部分尾行会阻止后续追加。校验和不抵御同一用户主动篡改。保留原会话目录以便追溯。
- 日志视图省略原始输入、完整 Token 向量与 Tensor。请勿在自填备注、工件引用或用例名中写入敏感信息。仅覆盖托管 V3 回执，旧命令及其默认协议保持原样。
