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

### 在 Agent Loop 中给人看

三个命令默认输出原 JSON。`--brief` 用一行中文说明发生了什么、测试看到了什么。`--human` 还会说明怎样验证、哪些地方缺少证据，以及服务当时是否已恢复接单。两种样式均由本地 Python 代码生成，只使用当前回执，不调用模型，不另查历史。

可选的 `--round-id G6` 只给人标记轮次，不写盘、不参与关联。没有轮次标签时，标题会在可用时显示事务短编号。回滚优先使用原发布编号。请保存原 JSON 中的完整请求 ID 或优化日志 ID 供回查。短编号和轮次标签均不能替代完整 ID。

```bash
hr log verifier --target "$TARGET" --session "$SESSION" --request-id "$COMMIT" --verify-id "$COLLECT" --brief --round-id G6
hr log rollback --target "$TARGET" --session "$SESSION" --request-id "$ROLLBACK" --verify-id "$RECHECK" --human --round-id G6
hr log optimization --target "$TARGET" --session "$SESSION" --file case.json --brief --round-id G6
# 已写过的优化记录用 --id 或 --last 回读，避免重新追加
hr log optimization --target "$TARGET" --session "$SESSION" --last --human
```

- 发布与回滚状态来自回执核对结果。查看执行证据时，使用 `--verify-id` 显式关联候选取证或恢复后同版本的取证。主机发射只证明下发，捕图与回放关联取自 `graph.provenance`。重建图覆盖数按 Rank 与图规格计数。Token 比对仅涵盖本次观测。
- 优化摘要按调用者提供的负载、样本及相对变化率，说明输出速度、首个 Token 等待时间和后续每个 Token 的生成时间怎样变化。没有基线时只给实测值，基线为零时不计算百分比。摘要不判断收益是否稳定。一次测量不能代替重复实验。
- 想解释算法意图时，可以在 `change` 中用一句话写清改动。`--human` 将这段文字标为调用方说明，不根据函数名推断算法。Agent 的决策、完整请求 ID、各进程的原始字段等保留在 JSON 中。要确认回滚发生过，请查恢复记录。
- 显示不补测、不修改验证结果，不更改退出码。命令成功表示日志读写成功，仍可能看到未命中、证据缺口或输出不一致。文本有长度限制，自动化判断请用原 JSON。

### 如何读多进程的结果

Python 函数被调用、修改点被执行和输出正确是三项独立事实。调用者选取了修改点覆盖检查时，两个计算进程可能产生这样的摘要。

```text
【验证】本次只查看测试结果。2 个进程都调用了目标函数 run。进程 0 执行了全部 2 处修改，进程 1 执行了 2 处修改中的 1 处。
```

- 每个进程单独计数。两个进程各执行 1 处时，不能推断它们合起来执行了 2 处。没有命中、无法跟踪和进程缺报会分别说明。执行到某个修改点也不能证明函数正常返回。
- 同一检查的共有字段与 `by_rank` 中的差异按进程编号合并。Triton 的实测参数、图回放规格、输出比对等若存在进程差异，会列出对应进程。进程编号沿用回执，未必等同于物理卡号。
- V3 最多保留 16 个进程的差异明细。简报最多展开 4 组不同结果。原始回执已截断时，显示层无法补全未记录的证据。

### 扩展说明和指标

可在调用 `render_log` 的 Python 进程初始化时按需注册。下面是三种独立的示例。

```python
from vllm_ascend_hotreload.tools.log_semantics import register, register_metric

register("config.effective", semantic="comparison", name="缓存大小")
register_metric("cache_hit_rate", "缓存命中率", unit="%")

@register("cache.lookup")
def describe_lookup(row):
    return "本次查到了缓存" if row.get("result") == "HIT" else "未能确认缓存命中"
```

| 通用语义 | 描述依据 |
|---|---|
| `execution` | 调用或下发情况，使用 `hit`、`hits` 与 `expected_count`。名称填写肯定动作，如“调用了新模块”。 |
| `coverage` | 使用 `mapped`、`hit_points`、`missed_points`、`omitted` 描述覆盖范围。 |
| `comparison` | 使用 `result`、`actual` 与 `reference` 描述取值及差异。 |
| `observation` | 仅描述记录中已有的观测状态。 |
| `recovery` | 描述恢复记录中已核对的项目，不触发回滚。 |
| `register_metric` | 按指标名和单位显示测量值，使用已记录的变化率。百分数指标的相对变化与百分点之差含义不同。 |

注册只改变当前进程的文字表达。已经注册的名字不能覆盖。独立 CLI 进程使用仓库内置注册表。若希望 CLI 也支持新项，将同样的注册写入 `tools/log_semantics.py`。自定义函数只接收当前证据的副本，需保持轻量、无副作用，框架不从日志加载代码。新字段仍需由取证工具提供并经 V3 日志字段白名单投影。注册不会扩展采集权限。未知项或自定义函数异常时显示已有状态，自动化判断仍应读取 JSON。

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
  "baseline": {"tpot_ms": 10.0, "qps": 2.0},
  "trial": {"tpot_ms": 9.8, "qps": 2.04},
  "baseline_source": {"ref": "run-A/metrics.json", "samples": 30},
  "trial_source": {"ref": "run-B/metrics.json", "samples": 30},
  "decision": "样本少，保留数据，回滚后再决定"
}
```

只需提供 `operation_id`、`case`、`trial`。用例至少包含 `tool` 和一个工作负载标识（`name`、`workload`、`recipe`、`dataset` 或 `input_digest`）。各字段使用短字符串、布尔值或有限数。用指标名标明单位，基线与候选的键集合须相同。百分比按 `100*(trial-baseline)/abs(baseline)` 计算，基线为零返回 `null`，省略基线则不输出变化率。正负号表示数值变化方向。

记录的 `case_id` 是用例内容摘要。可在来源里提供 `case_digest`、`version`、`instance`、`sha256`、`failures`、`samples` 和 `ref`。若显式给出用例摘要或候选版本、实例，工具会校验对应关系。性能数据标记为 `CALLER_SUPPLIED`，调用者负责负载可比、样本真实性和文件留存。工具不打开来源指向的文件，不启动评测。日志中的推理观测可能使用了独立的小输入，不能用其 Token 一致性替代整个性能集的精度结论。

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

```python
from vllm_ascend_hotreload.tools import render_log

# 使用已有结果，不重新查询或写入
for result in (proof, record, undo):
    print(render_log(result, style="brief", round_id="G6"))
print(render_log(proof))  # 默认 human
print(render_log(collect, style="brief"))  # 也可直接渲染 collect / baseline 的原始结果
```

`render_log` 是同步纯格式化函数，只返回字符串。直接渲染观测结果不会推断是否已发布。要核对控制端决议、各 Rank 和放行状态，请传 `Verifier.log()` 或 `Rollback.log()` 返回的投影，不能只传 commit 或 rollback 的原始应答。

## 证据与边界

- `operation.state=INSTALLED` 只描述当时的隔离候选。`RELEASED` 需要控制端决议、版本和事务身份、各 Rank 切换、清理与放行记录一致。直接放弃候选等路径使用 `RECOVERY_RECEIPT`。遇到缺证或矛盾保留 `UNCONFIRMED`，不能据此重试写操作。
- `verification.scope.complete` 衡量所选范围的证据完整性。仍须核对各 `answers` 中的 `HIT`、`NOT_HIT`、`MATCH`、`OUTPUT_MISMATCH` 等。主机 Triton 发射不证明设备完成。图模式看按 Rank、图规格和代次关联的 `graph.joins`。捕图与直接发射分列。
- `link=CANDIDATE` 要求同一实例、版本、计划和事务。提交时还核对观测 ID 是否在该次事务中。`SAME_REVISION` 说明相同已发布修订，时间依据是回执写入顺序，不能证明两者之间没有其它请求。文件时间不是硬件计时。
- `rollback.restoration=CONFIRMED` 描述受管绑定、图和数据恢复。无受保护数据时该项是 `NOT_APPLICABLE`。结构恢复没有执行图回放或推理，另附的 `verification` 才能回答实际执行问题。工作区源码可能仍有编辑。
- `UNKNOWN_REQUEST`、`AMBIGUOUS_SESSION`、`WRONG_OPERATION`、`EVIDENCE_MISMATCH` 或 `NO_TERMINAL_RECEIPT` 表示指定数据不可用或无法关联。超时终态在释放管理锁后写入，可能尚未落盘。日志缺失时不要推断恢复成功。
- 两类回执视图按需读取，不新增逐请求日志或 Worker RPC。只有无调用者的租约到期恢复另存一份终态，失败不改变恢复结果。显式优化记录以用户私有权限追加到会话目录的 `optimization.jsonl`，每条最多 64 KiB，文件锁、校验和与落盘同步用于控制并发及识别损坏。部分尾行会阻止后续追加。校验和不抵御同一用户主动篡改。保留原会话目录以便追溯。
- 日志视图省略原始输入、完整 Token 向量与 Tensor。请勿在自填备注、工件引用或用例名中写入敏感信息。仅覆盖托管 V3 回执，旧命令及其默认协议保持原样。
