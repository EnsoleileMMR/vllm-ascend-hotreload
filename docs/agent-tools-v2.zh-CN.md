# Agent 工具协议 V2 · LIGHT 试用说明

本构建在独立受管推理实例中试用。请使用包内同一版本的服务与客户端。此版本不包含新的 FULL 验收、Agent 决策器或 Skill。首次安装插件需以该版本启动服务。此后的分步调用在同一进程内完成。

## 安装与发现

在 Linux vLLM-Ascend 环境的独立插件源码根目录执行。保留自己的模型路径、TP 和原有服务参数。服务启动前，登记的编辑目录应为与已安装 vLLM 或 vLLM-Ascend 源码匹配的干净 Git 仓库。启动后才在该目录修改受支持的 Python 或 Triton 源码。

```bash
python -m pip install --no-deps -e .
hr serve --name dev --workspace /path/to/clean/vllm-ascend -- vllm serve /path/to/model --tensor-parallel-size 2 --enforce-eager
```

另一终端使用同一 Unix 用户、管理目录和环境。图模式依照该版本 vLLM 的配置启动，A5 重捕要求启动前设置 `TASK_QUEUE_ENABLE=0`。例如用 `-cc '{"mode":0,"cudagraph_mode":"FULL_DECODE_ONLY","cudagraph_capture_sizes":[1,2,4,8]}'` 替换 Eager 开关。首版面向单受管 API、独立单机 TP、默认单级历史、Worker L0/L1 和关联 L2。非受管服务、跨进程角色组合、P/D、未受保护状态或需要离线验证的计划将被拒绝。

```bash
hr status --target dev
hr verify --binding --ranks --resources --target dev
hr verify --last --protocol 2 --target dev
hr rollback --status --target dev
hr rollback --info --target dev
hr rollback --dry-run --target dev
```

`--last` 不申请执行窗口。状态和历史查询不续租。静态查询不发推理请求。未安装过更新时，绑定检查可返回 NOT_INSTALLED。无父版时预检和执行返回 NO_HISTORY。

## 一次可选的调用示例

以下示例展示调用者如何指定输入和证据，并在最后主动放弃候选。各工具无内置的实验顺序。希望发布时由调用者自行决定是否把末行替换成 `hr commit --tx "$tx" --target dev`。请把候选期间的调用放在同一脚本内快速执行，勿在关闸期间等待人工确认。

```bash
set -eu
export ASCEND_HOTRELOAD_CLIENT=experiment01
diff=$(hr diff --target dev | jq -er '.diff_id')
plan=$(hr resolve --diff "$diff" --target dev)
p=$(printf '%s' "$plan" | jq -er '.plan_id')
printf '%s' "$plan" | python -c '
import json, sys
sizes = json.load(sys.stdin)["layout"]["required_decode_sizes"] or [1]
print(json.dumps({"schema":"hr.input/1","sampling":{"temperature":0,"seed":17,"ignore_eos":True},
 "waves":[{"prompts":[[101,103,109,117,131,146,158,167,188,190,212,195+i] for i in range(n)],
           "count":3} for n in sizes]}))' > request.json
b=$(hr verify --baseline --plan "$p" --input request.json --target dev | jq -er '.baseline_id')
tx=$(hr apply --plan "$p" --baseline-id "$b" --lease-ms 10000 --target dev | jq -er '.tx_id')
hr verify --tx "$tx" --binding --execution --kernel --graph --ranks --output --input request.json --baseline-id "$b" --target dev
hr abort --tx "$tx" --target dev
```

- `request.json` 的 prompts 是 Token ID 数组。每个 wave 的 count 取 1 到 3。图中 decode 至少生成 2 个 Token，实际是否回放看每个 Rank、每张图的回执。示例输入无法保证命中特定业务分支。按实际模型和算子选输入。
- `--baseline` 显式采集当前可信父版的参考。其有效范围绑定服务、模型、版本、进程、图、调度和输入。首次部署的相对基线不证明与原生 vLLM 等价。默认存放 32 项，最长 600 秒。独立采样在关闸内完成。apply 没有可用恢复参考时拒绝安装。
- 连续发布时，调用者可以选择 `hr verify --baseline --reuse --plan "$p" --input request.json --target dev`。Python 调用为 `await verifier.baseline(plan_id, inputs, reuse=True)`。只复用当前 V2 正式发布时真实核对过的父版短 Token。返回 `BASELINE_REUSED`、`source_tx`、`proof_id` 和绑定新计划的 `baseline_id`。不关闸、不发推理、不改变 `--last`，不替代新候选的执行、参数或输出取证。
- 复用时重新核对当前实例、调度、Rank、绑定、图、完整输入和发布回执。链式复用不会延长最初的 600 秒有效期。首次启动、过期、恢复点变化、已回退或受保护的可变状态均不能直接使用该路径。缺少可信凭据会返回 `NO_BASELINE`、`STALE_EVIDENCE`、`EVIDENCE_MISSING` 或 `UNSUPPORTED_STATE`。是否另行采集基线由调用者决定。参与者实际状态无法确认时仍保持隔离。
- `apply` 完成安装、必要重捕及临时观察清理后保持隔离，不做验证推理。默认单段空闲 5 秒，最长 10 秒，累计空闲 10 秒。总时限另受服务队列和恢复预算限制。客户端退出或超时会由服务端撤销未提交写入并复验。安全状态未知时保持隔离。诊断实例应与生产流量隔离。
- `--object ID` 与 `--descriptor ID` 可重复选择。动态检查仅执行明确指定的输入，组合项共享一批推理。可在同一候选中独立调用多次。纯图回放不会被描述为本次 JIT 发射。实测参数见 kernel 行的 launches 和 capture 字段。图检查见 program、generation、capture、replay_hits 与 terminal_hits。
- 正式准入只认可与该计划固定父版输入完全一致的服务端取证。多次调用可覆盖不同目标。任意其他输入仍可用于实验。按约束提交时若要求 unwrapped，需由调用者明确发起只含 `--output --input request.json --baseline-id B --tx T` 的干净输出采集。缺证、矛盾时均不会自行发布或撤回。清理、设备或 Rank 身份不明确时隔离优先。
- `hr verify --recorded --evidence-id E --output --target dev` 只投影已记录的观测。读历史不会形成新证明。用 `hr status --tx T` 查看当前或最近事务，用 `hr status --request-id R` 查已持久化的操作回执。需要重试的命令应显式给出稳定的 `--request-id R`，不同请求使用不同 ID。多个 Agent 共用 Unix 用户时分别设置不同的 ASCEND_HOTRELOAD_CLIENT。同一 Unix 账户不是相互不信任的安全边界。
- `hr rollback --parent-id P --target dev` 只回退已经发布的版本。P 从 `--info` 读取。先检查唯一恢复点再执行逆操作，恢复后的必要短请求、逐 Rank 回执和图证据在 integrity 中单列。回退成功会消费该恢复点，重复回退被拒绝。磁盘编辑保留。当前运行版本与一个直接父版本是唯一可执行回退范围，审计回执不具备回退权。
- L0 保留上游的生命周期与数据保护。CPU 暂存字段仅在能确认所有权、别名、预算和可恢复性的受支持场景启用，依赖启动版单 Worker Eager。无法证明安全的可变容器、外部副作用及修改模型权重不在无损恢复保证内。TP2 不放宽该限制。设备丢失、未知决议、无法确认数据恢复时保持隔离。

## Python 调用

```python
from vllm_ascend_hotreload.tools import Diff, Resolver, Executor, Verifier, Rollback

async def observe(target):
    v = Verifier(target)
    r = Rollback(target)
    facts = await v.collect(["binding", "ranks", "resources"])
    previous = await v.last(detail=True)
    point = await r.info()
    return facts, previous, point
```

各类均为异步接口，参数名称与 JSON 一致。另有 Diff.inspect、Resolver.resolve、Executor.apply/commit/abort、Verifier.baseline/collect/recorded/last、Rollback.status/info/preflight/rollback。输入文件对应 Python 字典。可显式传 session、expected_revision、owner 锁定部署与所有者。请勿在日志输出 owner。

## 哪些数据可以恢复

TP2 下支持可逆的 Python 和 Triton 绑定、关联的图以及已有运行版本的恢复。若计划要求额外保护 Runner 中的可变数组，当前只允许初始版本、同步 Eager、TP1 的独立 L0 更新。只接管签名计划允许的 CPU 数组、张量镜像及符合约束的零长度张量。具体条件见 [L0 试跑状态恢复](TRIAL-STATE.zh-CN.md)。TP2、计算图、异步生产者、别名不明和未受支持的写入不能使用这条数据恢复路径。

验证前先排空请求，重新核对字段所有者、布局和绑定，按当时的实际内容创建临时检查点。每批验证从相同的值开始。提交仅保留字段路径与弱引用等绑定信息，接单前释放数据副本。后续 V2 主动取证或显式回退时重新保存该操作开始前的值，保留两次操作之间正常业务产生的变化。不会把旧版本发布前的缓冲内容覆盖到新请求上。

受保护的更新可以查看 `checkpoint_verified`、`cleanup.checkpoint_verified` 或回退的 `integrity.checkpoint`。`hr rollback --info` 报告字段和字节数，`--dry-run` 可以报告 `CHECKPOINT_BINDING_CHANGED`。执行时如果绑定变化或缺少恢复回执，框架会保持隔离。该机制不提供模型权重、KV Cache、文件、外部服务或任意用户对象的快照。

## 判读和兼容性

当提交或回退失败且成功恢复到操作前版本时，Worker 保留关闭的接单入口，控制端先核验恢复回执并持久化，再确认放行。`RESTORED_AFTER_ERROR` 表示本次操作未生效，原版已经复验，原有单级退路保留。若决议未确认，入口保持关闭并进入故障处理。

客户端在发送提交或回退命令之后丢失应答，也可能收到 `COMMIT_UNKNOWN`。此时 `isolated: null` 和 `gate_open: null` 表示客户端无法据此确认服务状态。服务端有可能已经完成操作。可用 `hr status --target dev --session "$session" --request-id "$request_id"` 读取原操作的回执，再用 `hr status --protocol 2 --target dev` 核对当前状态。不要用新 ID 盲目重发或执行反向操作。仅在提交前的服务发现阶段失联返回 `UNAVAILABLE`。

JSON 的 schema 为 `hr.agent/2`。code 表示操作状态，complete 表示证据是否完整，observations 每行描述一个事实。OBSERVED 可同时包含 NOT_HIT、OUTPUT_MISMATCH 等结果。退出码 0 仅表示工具调用完成。2 表示输入或协议错误，3 表示前置条件未满足，4 表示执行或恢复错误，5 表示需要隔离或无法确认。出现不可确定的结果时保留原实例并查询回执，不能盲目提交。

保留原有 `hr try`、`hr reload`、不带检查项的 `hr verify`、`hr verify --last` 和 `hr rollback`。显式 `--protocol 2` 选择新契约，旧服务不会自动接收新 apply。V2 的 verify 要求选择检查项或明确的基线、历史模式。正常推理不安装常驻验证探针。
