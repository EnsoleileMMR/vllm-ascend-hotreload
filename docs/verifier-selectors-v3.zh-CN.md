# Verifier 精简接口 · V3

用于独立开发实例。接口版本为 `hr.agent/3`，精简视图 `view_version=1`。通过 `status.features` 确认服务能力。模型初次运行可能触发冷编译，建议在稳定版先用普通请求预热。若验证超时，先确认当前事务和清理状态。

## 1　安装与入口

在已具备项目依赖的 Linux vLLM-Ascend 环境中解压源码，进入包含 pyproject.toml 的目录。已有 Git 仓库也可以从上述基准的干净分支执行 `git apply --check /path/to/patch`，确认无冲突后再执行 `git apply /path/to/patch`。两种方式选其一。客户端、控制端和所有 Worker 应来自同一份源码，安装后以新实例启动。

```bash
python -m pip install --no-deps --no-build-isolation -e .
export ASCEND_HOTRELOAD_HOME=/tmp/hr-select-demo
export ASCEND_HOTRELOAD_CLIENT=loop01
export ASCEND_HOTRELOAD_HISTORY=single
export TASK_QUEUE_ENABLE=0
export EDIT=/path/to/new-edit-tree
export MODEL=/path/to/Qwen4-35B-A3B-FP8
hr serve --name dev --workspace "$EDIT" -- \
  vllm serve "$MODEL" --tensor-parallel-size 2 --enforce-eager
```

使用已分配的设备、独立编辑目录和实际模型路径。完整解码图实例可将最后的 `--enforce-eager` 替换为镜像支持的 `-cc '{"mode":0,"cudagraph_mode":"FULL_DECODE_ONLY","cudagraph_capture_sizes":[1,2,4,8]}'`。若需持久化稳定检查点，沿用源码包 `docs/agent-tools-v3.zh-CN.md` 中的 `--store` 配置。不要混用不同协议的写历史。

管理终端使用相同 Unix 用户、HOME 和 CLIENT。以下示例使用 Bash 与 jq，两个终端共享同一组环境变量。将 q.json 放在编辑目录外。

```bash
set -euo pipefail
h() { hr --protocol 3 "$@" --target dev; }
h status | jq '.features'
cat > q.json <<'JSON'
{"schema":"hr.input/2","sampling":{"temperature":0,"seed":17,"ignore_eos":true},"waves":[{"id":"batch1","prompts":[[6105,5983,2438,13358]],"count":2}]}
JSON
```

先检查 `features.view_version` 和 `features.verify_selectors`。旧调用 `h verify --check triton.params --object "$K" --tx "$T" --input q.json` 保留。新旧写法在同一次请求中互斥。Python 要显式传 `protocol=3`。空调用不触发默认推理。

## 2　八类选择器

|想知道的事实|CLI|Python collect 关键字|请求成本|
|---|---|---|---|
|实际受管绑定、对象摘要|--binding|binding=True|0|
|入口、Python 修改点、旧 Triton 入口组|--execution 或 --execution coverage 或 --execution retired|execution=True 或 "coverage" 或 "retired"|N|
|实际参数、网格、编译产物、Python 实参|--parameters BLOCK_SIZE,grid,artifact 或 arg.NAME 或 capture.BLOCK_SIZE|parameters="BLOCK_SIZE" 或字符串列表|直接观测 N，读取捕获 0|
|图清单、绑定、捕获、回放、路径|--graph inventory,binding,capture,replay,route|graph=["capture","replay"]|前三项 0，回放及路径 N|
|Token 或指定 Logits 切片|--output tokens,logits|output=["tokens","logits"]|N|
|取证波次或已结束的事务时间|--performance wave 或 --performance reload,pause --from-request R|performance="wave" 或 performance=["reload","pause"], from_request=R|波次 N，回执 0|
|RSS、PSS、显存、图与历史信息|--resources|resources=True|0|
|撤销、回滚或恢复后的结构回执|--recovery binding,state,graph --from-request R|recovery=["binding","state","graph"], from_request=R|0|

N 是显式输入的全部 prompt 数。同一窗口内的兼容项共享 N 条请求。表中 0 表示不发验证推理，现场盘点仍有管理开销。查询回执不访问 Worker。静态项单查不传输入。历史、回执与现场观察分开调用。多值字段使用逗号列表。按需重复 `--object`、`--rank` 和 `--descriptor` 指定范围。默认用受管槽的实际作用域，具名参数有多个候选时显式选对象。源码方法名可按当前冻结计划映射到登记的接收槽。多卡选择不改变 TP 协同和清理确认。

## 3　一个可直接编排的试跑

先在受管编辑目录写入一版真实、可安装的 Triton 参数修改。准备输入、选择要执行的段落后再 apply。下例选择观察并撤销，Agent 可以改为自行提交。安装前采集上一个稳定版的输出可选。

```bash
K=vllm_ascend.ops.triton.qwen4_exp.hc._hc_combine_final_kernel
D=$(h diff | jq -er 'select(.code=="DIFF_READY") | .diff_id')
P=$(h resolve --diff "$D" --hints | jq -er 'select(.code=="PLANNED") | .plan_id')
B=$(h verify --baseline --plan "$P" --input q.json | jq -er 'select(.code=="BASELINE_RECORDED") | .baseline_id')
T=$(h apply --plan "$P" --lease-ms 10000 | jq -er 'select(.code=="CANDIDATE_INSTALLED") | .tx_id')
h verify --tx "$T" --object "$K" --parameters BLOCK_SIZE,grid,artifact \
  --output tokens --baseline-id "$B" --input q.json
h abort --tx "$T"
```

K 是 Qwen4 的示例对象，实际使用时检查 resolve 返回的 objects。只查参数可省略基线、--output 和 --baseline-id。若只查绑定，用 `h verify --tx "$T" --binding`。也可完全省略两次 verify，直接 diff、resolve、apply、commit。此时没有验证推理或验证探针，未取证的事务报告 UNVERIFIED。必要的图重建和受管状态恢复照常执行。

默认闲置租约 5 秒，单次上限 10 秒，累计空等上限 10 秒。候选隔离时普通外部请求无法测到候选。不要把人工等待或 AISBench 放进候选窗口。建议预先写好自动化调用。若中断，先核实状态。已知仍由当前 Agent 持有的候选可显式 abort，超时由框架恢复。遇到 COMMIT_UNKNOWN、RECOVERY_REQUIRED 或 QUARANTINED 时先查询原请求，禁止盲目重试或执行反向操作。

### 图模式

取新的计划 P，在安装前预订。G 使用本轮 layout 给出的真实描述符。若目标是图解码，输入应至少产生一个解码步骤并满足该图的触发条件。

```bash
G=1
O=$(h verify --arm --plan "$P" --object "$K" --descriptor "$G" \
    --graph capture --parameters BLOCK_SIZE | jq -er 'select(.code=="OBSERVER_ARMED") | .observe_id')
T=$(h apply --plan "$P" --observe-id "$O" --lease-ms 10000 | jq -er 'select(.code=="CANDIDATE_INSTALLED") | .tx_id')
h verify --tx "$T" --object "$K" --descriptor "$G" --input q.json \
  --graph capture,replay,route --parameters capture.BLOCK_SIZE --output tokens
h abort --tx "$T"
```

`--arm` 只创建票据，单次有效 60 秒，最多保留 32 张。纯回放观察无需票据。缺少捕获证据不会自动重捕。还可用 `--arm --on abort --tx T`、`--on rollback --point-id U` 或 `--on restore --checkpoint-id C` 配合观察项预订，再把 observe_id 交给对应的写操作。

`summary.graph.joins` 分别关联各 Rank、描述符、程序、代次及所属事务。看 `selected` 和 `rebuilt` 两组分母。一个描述符在两卡都回放，只能证明对应两格。Replay 不证明本轮直接 JIT 发射。路由缺少实际前向上下文时返回缺口，不能从未回放推断 fallback。

## 4　Python 接口

```python
import json
from pathlib import Path
from vllm_ascend_hotreload.tools import Verifier

v = Verifier("dev", protocol=3)
q = json.loads(Path("q.json").read_text())

async def measure(tx, kernel, baseline_id=None):
    return await v.collect(
        tx_id=tx, objects=[kernel], inputs=q,
        parameters=["BLOCK_SIZE", "grid", "artifact"],
        output="tokens", baseline_id=baseline_id,
    )

async def inspect_python(tx, site):
    return await v.collect(
        tx_id=tx, objects=[site], inputs=q, execution="coverage",
        parameters=["arg.num_tokens", "arg.hidden_states"], detail=True,
    )
```

|用途|异步调用|
|---|---|
|观察稳定版的已登记 Python 入口|await v.collect(source="base", objects=[site], binding=True) 仅用于未打补丁的 V0|
|采集或请求显式复用|await v.baseline(plan_id=P, inputs=q, reuse=False)|
|导入检查点样本|await v.import_reference(C, B)|
|预订|await v.arm(plan_id=P, graph="capture", parameters="BLOCK_SIZE", objects=[K])|
|现有底层接口|await v.collect(["triton.params"], tx_id=T, inputs=q, objects=[K])|
|读取最近报告|await v.last()|
|取明细或对比|await v.recorded(E, detail=True) 或 await v.recorded(E2, compare_to=E1)|
|查看历史恢复状态|await v.collect(recovery=["binding","graph"], from_request=R)|

Logits 仅支持单 wave、单 prompt、固定长度、无推测解码且可归因完整词表。基线和观察须传相同的 `positions=[0,1], vocab_ids=[10,12,17], max_bytes=4096` 等坐标与预算，CLI 使用重复的 `--positions` 和 `--vocab-ids`。默认 64 KiB，最多 256 KiB。Token 精确比较，Logits 数值偏差交给 Agent 处理。基线复用仍须满足原 V3 的版本、输入、部署、物理身份和时效条件。显式 reuse 只接受符合条件的无探针对照样本，失效不自动重采。

## 5　查询与判断

```bash
h verify --last
h verify --recorded --evidence-id "$E" --full
h verify --recorded --evidence-id "$E2" --compare-to "$E1"
h verify --recorded --evidence-id "$E2" --compare-to "$E1" --parameters GROUP_DIM
h verify --performance reload,pause --from-request "$RID"
h verify --recovery binding,state,graph --from-request "$UNDO_RID"
```

支持 `answer_version=1` 的服务在命名取证结果和历史投影中提供 `answers[]`，最近一次报告在 `last.report` 下。八类选择器保持不变。先看调用状态和清理，再读所需行的 `measured / expected`、`unit`、`hit`、`comparison` 和 `gaps`。完整观测可以得出零命中或不一致。缺 Rank 时不推断全体未命中。实际图规格见 `actual_descriptors`。

`recorded` 的 `comparison.rows` 保留原始观测比较。判断所选字段请读 `answers` 中 `check=parameters` 的行。上下文变化另见 `context_changed`。显式缩小范围时双方必须都记录过该字段，使用 `capture.NAME` 指定捕图来源。多变体不能配对时返回 `NOT_COMPARABLE`。提交回执的 `verification.evidence_index` 只索引最近 32 个命名窗口，不延长原始报告存活期。计时的空值代表缺测。

回滚前 `h rollback --dry-run` 的 `observable` 只列能力。需要重捕证据时显式 `verify --arm --on rollback --point-id "$POINT" --object "$K" --graph capture --parameters BLOCK_SIZE`，将票据传给 `rollback --observe-id`。回退后用 `--parameters capture.BLOCK_SIZE --graph replay` 查重捕与回放。稳定 V0 上的 `source=base` 限已登记原入口。未登记、不能可靠拦截、身份失配、已证实不存在分别见 `NOT_MANAGED / UNOBSERVABLE / STALE_TARGET / NOT_INSTALLED`。

```bash
h verify --source base --object "$K" --execution --parameters BLOCK_SIZE \
  --output tokens --input request.json --baseline-id "$B" --reuse
h diff
```

对应 `await v.collect(source="base", objects=[kernel], execution=True, parameters=["BLOCK_SIZE"], inputs=q, output="tokens", baseline_id=b, reuse=True)`。此处 `reuse` 只引用本实例最近一次已释放的直接父版恢复证明，不续期、不补采、不转移回滚权。要求原样本未受保护、未过期，输入与部署、参与者、受管状态和图布局对应。原有 `baseline --reuse` 语义不变。工作区始终保留，下一次 `diff` 按文件报告 `REAPPLY_RISK / EDITED_SINCE / ALIGNED`。

显式 `resolve --hints` 可获取 `coverage_hints` 冻结源码预估。运行时通过 `execution=coverage` 查看唯一可映射的短路操作数、调用和返回点。到达调用指令不证明调用正常返回。重复或无法定位的表达式继续报告缺口。

- E 是取证返回的 evidence_id。RID 是原写请求的 request_id，可在写入时用 --request-id 指定。已完成提交用 RID 查时长，撤销、显式回滚或检查点恢复用对应请求 ID 查恢复证据。不能传 tx_id 或决议摘要 receipt_id。状态不明时用 `h status --request-id "$RID"`。回执表示当时的状态。
- `code=OBSERVED` 表示取证操作完成。命名查询优先读 `requested.complete`、`requested.missing`、`answers`、`cleanup.confirmed` 和 `cost.requests`。原始行仍看顶层 `complete` 和 `comparison.complete`，原采集范围见 `evidence`。完整证据可以报告 OUTPUT_MISMATCH。无参考输出仅为 OBSERVED。完整监听得到零次为 NOT_HIT，实际参数仍缺证。缺少观测、未预订和过期分别看 NOT_OBSERVED、NOT_RECORDED、STALE_EVIDENCE。
- `--full` 只显示现有明细。历史记录不能追溯采集遗漏字段。跨版本比较遇到输入、选择器、进程、路由或特化条件不对应时检查 comparison 的范围及原因。
- `resolve --hints` 显式开启请求提示。前后两轮均应开启。仅同一调用者、实例、父版本、布局匹配且以前确实命中过时返回，不自动发送。输入配方只在控制进程内短期保留，最多 8 份，每份最多 32 KiB，有效期至多 600 秒。原始请求重放不从磁盘还原提示。
- Python 修改点使用 CPython 3.12+ 的局部监测。行号相对安装时的函数体。只要有映射点命中，修改点总体可显示 HIT，所有分支是否覆盖需查看逐点和边计数。无法归因会报告缺口。3.10/3.11 支持受管 Definitions 的有限入参回退，不能据此声明修改分支已命中。参数只读受支持标量及有限 Tensor 形状、类型。
- Triton 的参数来源分开记录终端实参、已知编译元数据和编译缓存路径。grid 为动态函数时不重新求值。编译句柄摘要不能证明发生了重新编译。主机下发不能证明设备端执行完成。旧入口不可监听时不报告零次。
- `abort` 放弃候选，`rollback` 回退已发布版本，检查点恢复指定稳定版本。恢复结构回执不证明输出精度。没有受管数据合同时 state 显示 NOT_APPLICABLE。需要时由 Agent 再调用输出、图或其他检查。框架不自动补测、发布或按业务结果主动回滚。

## 6　同一次请求检查 Python 与 Triton

以下示例要求两个对象都在计划内。图模式的捕获证据需要在 apply 前预订。示例中的 `q` 是上面的确定性短输入，`b` 是可比的基线 ID。

```python
fields = ["BLOCK_SIZE", "grid", "artifact"]
opts = {}
if graph:
    opts = dict(graph=["capture", "replay", "route"], descriptors=["1"])
    fields += ["capture." + name for name in fields]
result = await v.collect(
    tx_id=tx, objects=[python_site, kernel], inputs=q, execution="coverage",
    parameters=["arg.input_ids", "arg.positions", *fields],
    output="tokens", baseline_id=b, performance="wave", detail=True, **opts,
)
```

当一个选择同时覆盖两类已登记对象时，Python 入参和修改点只在 Python 对象上查询，Kernel 字段只在 Triton 对象上查询。图捕获及关联保留两类对象。未知对象、缺失的字段及单独请求错误类型仍会报告缺口。跨快照比较直接发射时保留两个完整 site，只有受管接收对象集合、固定标识、Rank、进程、输入、选择字段和终端调用路径等均匹配时才配对。可用 `await v.recorded(new_id, compare_to=old_id, objects=[kernel])` 过滤对象。

`recovery.state` 仅适用于同步 Eager TP1 受支持的 CPU 暂存区。回执能明确排除数据保护合同时，该项为 `NOT_APPLICABLE`，列在 `not_applicable`，不计入观测数、分母或缺口。需要恢复数据却缺少凭据时仍返回 `NOT_RECORDED` 或 `INCOMPLETE`。只选不适用项时 `requested.applicable=false`，测量数为零。

## 7　一次对比拿到可读结论

```python
pair = await v.recorded(
    new_id, compare_to=old_id, objects=[kernel],
    parameters=["BLOCK_SIZE", "HAS_INJECTION", "grid"], compact=True,
)
if pair["code"] == "RECORDED":
    print(pair["requested"])  # expected、compared、complete、missing
    for row in pair["answers"]:
        print(row.get("field"), row.get("comparison"), row.get("reason"))
else:
    print(pair["code"], pair.get("reason"), pair.get("retention"))
```

```bash
h verify --recorded --evidence-id "$E2" --compare-to "$E1" --object "$K" \
  --parameters BLOCK_SIZE,HAS_INJECTION,grid --compact > comparison.json
```

|Agent 的问题|看哪个字段|证据边界|
|---|---|---|
|我的问题都答到了吗|`requested` 逐对象、来源、字段、Rank 和适用的描述符计数。`missing_count` 是缺口总数，`missing` 最多列前 8 项|同一比较中 `MATCH` 和 `DIFFERENT` 都算已比较。`NOT_COMPARABLE` 计为缺口。字段限定为直接下发时，另一份报告额外的捕图行不影响这个分母|
|参数真正取了什么值|`answers` 中的 `actual`、`value_source` 和 `by_rank`。显式选中的终端 JIT 布尔参数保留 JSON 类型|`false`、`0` 和缺证分开处理。多值时看 `value_counts`、`distinct_values` 和 `values_truncated`。比较歧义时看 `current_values` 和 `reference_values`。最多显示 8 种值，计数不能代替逐调用对应关系|
|原版和候选能否跨行号对齐|直接下发行里的 `paired_by=ENROLLED_COLD_BINDING` 及 `callsite`，保留双方原始位置|仅从 V0 首次安装登记的绑定可跨越原版边界。要求同实例、对象、Rank、进程、受管存储、输入和唯一的同一全局调用函数。多处引用、编译缓存绕过、缺少绑定或调用点凭据时不猜配。历史旧记录不会被补造身份|
|回滚会动什么|`rollback --dry-run` 的 `affected_objects`、`observable.affected_base_kernels`、`parameter_changes`。已确认的回退看 `restored_objects`|`observable.base_kernels` 仍是可观测全集。影响范围包含本次重新绑定的依赖。`parameter_source=DECLARATION` 表示安装声明，动态参数要另取证。`summary.recovery.graph` 提供每卡库存模式、代次变化与当前重建描述符数，实际回放仍需 `graph=replay`|
|报告失效或对象过滤后如何追查|`retention`、`unavailable_side`、`graph_context` 和 `reference_graph_context`|本进程按写入顺序最多保留 64 份或 8 MiB。最近 128 个淘汰 ID 只保留原因 `REPORT_LIMIT` 或 `BYTE_LIMIT`。更早或未知 ID 返回 `UNKNOWN_OR_EXPIRED`。图事件只关联同一报告中身份和计数匹配的 provenance，标为 `GRAPH_ONLY`，不增加对象下发数|
|失败原因和成本在哪里|输入超限看 `budget`，冷启动阻塞看 `blockers`，编译看 `cost.triton_compilation` 或回执 `summary.performance.reload.triton_compilation`|不自动拆请求、改参数、安装计时器或重试。只投影有界的原因码、相对路径和符号，缺少明确信息时不推断|

例如两卡都能比较分块和布尔参数，网格在两卡上都有多种无法逐次配对的值。此时 `requested.expected=6`、`compared=4`、`complete=false`。只问前两项可得到 4/4。比较结果是否符合实验目标由调用方决定。

`--compact` 仅用于 V3 命名 `recorded`，与 `--full` 互斥。可在淘汰前保存 `record`、`answers`、`requested` 和关联图事件。`record.answers_digest` 是记录头、范围和回答的内容摘要。文件仅供离线审计，不能导入为可信基线、恢复点或发布凭据。读取不续期，不开探针，不发推理。旧客户端可继续不带新参数调用，跨版本使用前检查 `status.features.requested_coverage` 和 `compact_record`。

输入文件最多读 128 KiB，规范编码后的输入本身限 22,528 字节，完整的管理消息也受协议上限约束。CLI 仍返回 `INVALID_INPUT`，SDK 本地异常可读 `exc.budget`。`encoded_bytes`、`max_bytes` 和 `wave_ranges` 仅反映字节预算。`[[0,2],[2,3]]` 表示按从零开始的左闭右开区间分成两次，保留每波并发。`oversized_waves` 中的单波须由调用方调整。

编译时间复用服务端显式启用的 `ASCEND_HOTRELOAD_TIMINGS=1` 监听窗口，包含窗口内首次推理触发的编译。`through` 标明统计截止阶段。每卡累计缓存未命中事件耗时，所有 Rank 都有实测记录才将各卡累计值的最大值放入 `triton_compile_ns`。缓存命中另列，只命中缓存、无事件、监听不可用或 Rank 不全时总值为 `null`。编译、重捕、推理和暂停可能重叠，不能相加推导总时间。

## 8　何时产生额外工作

V3 保留八类选择器。可以直接执行 `diff → resolve → apply → commit`。未选验证时，`verification.state=UNVERIFIED`。恢复点仍只有直接父版，验证报告不进入恢复凭据。

|入口|处理位置和成本|
|---|---|
|普通安装及提交|继续使用既有 V0 弱引用登记和 Worker 状态。不为配对写入补丁字段，不逐阶段遍历 Rank 汇总编译时间，不在建图或发布时计算回滚影响范围|
|显式查询绑定、Triton 参数或发射|Verifier 在本次窗口读取受管模块、原入口弱引用和当前补丁的撤销槽。只查绑定不发起推理。终端调用位置只在请求相应探针时采集，无法确认同一入口时保留缺口|
|`recorded`、`last`、`--from-request`|分别查询已保存的报告、最近一次报告或历史回执，不调用 Worker，不关闸。紧凑记录仅供审计|
|回滚预检及执行|Rollback 复用关闸前已有的预检 RPC，按需带回直接父版参数声明。已有发布版本取自身声明，只有原版对应的声明才来自安装配方的原值。只在收到释放确认后列出恢复对象。缺证或 Rank 互相矛盾时 `scope_complete=false`，空列表不能解释为没有受影响对象|
|放弃候选与恢复图|放弃候选不消耗父版回退权。用已校验的最终 Worker 回复记录图库存，不改版本指纹，不从图数量推测回放。预检和确认恢复对象属于显式回滚，不能将撤销回执当作预检报告|
|错误与计时|V3 验证输入单独检查字节预算，普通 spec 的上限不变。冷启动阻塞摘要只在拒绝时生成。默认关闭编译计时，保留 `triton_compile_ns=null`。开启计时后仅利用已有监听器，在相关回复中附加有界统计，不增加 RPC 或设备同步|

回滚范围属于诊断信息。回滚点身份、受管数据恢复、各 Rank 物理状态、清理、持久化决议与接单放行仍由原有事务检查保证。诊断信息不能用于签发、重放或替换恢复凭据。

## 9　测试边界

源码包含 `tests/test_requested_v3.py`、`tests/test_select_*.py` 及原 V3 回归。Linux 上推荐 CPython 3.12 或 3.13，准备项目测试依赖及 CPU 版 torch。在源码根目录执行 `python -m unittest tests.test_requested_v3 tests.test_select_readonly tests.test_select_answers` 可快速复核对比与回执语义。功能验证不包含 AISBench、长稳或内存专项，未涉及 Skill 和开发期 FULL。
