# V3 轻量取证、单级回退与稳定检查点

适用于独立开发实例，基于上游 `main@67759b46537c`。本版保留原有入口。**新工具显式使用 `--protocol 3` 或 `protocol=3`**，响应版本为 `hr.agent/3`。未指定协议的旧命令仍走原有路径。请在新的独立实例中使用 V3 写操作，不在同一服务混用不同协议的发布历史。

## 1　安装和启动

在 A5 兼容的 vLLM-Ascend 环境内安装。解压源码 ZIP 后进入有 `pyproject.toml` 的目录。已有依赖的镜像可用下列示例，端口、卡和模型路径由调用者指定。

```bash
python -m pip install --no-deps --no-build-isolation -e .
export ASCEND_HOTRELOAD_HOME=/tmp/hr-v3-demo
export ASCEND_HOTRELOAD_CLIENT=experiment01
export ASCEND_HOTRELOAD_HISTORY=single
export TASK_QUEUE_ENABLE=0
export MODEL=/path/to/Qwen4-35B-A3B-FP8
export STORE=/path/to/private-checkpoints
export EDIT=/path/to/new-edit-tree
hr serve --name dev --workspace "$EDIT" --store "$STORE" -- \
  vllm serve "$MODEL" --tensor-parallel-size 2 --enforce-eager
```

- `EDIT` 应是独立的受管 Python Git 源码目录。给出一个尚未使用的目录时，`hr serve` 将从安装包初始化它。不要在编辑目录中启动服务。安装插件的源码目录与编辑目录用途不同。
- `STORE` 是绝对路径，父目录需存在。由当前 Unix 用户独占，权限 0700，置于编辑目录外，建议挂载持久盘。也可在服务启动前设置 `ASCEND_HOTRELOAD_CHECKPOINT_STORE`。省略时默认在部署的管理目录下，容器重建可能丢失。跨实例使用同一个受信任库。
- 图模式将 `--enforce-eager` 换为镜像支持的完整解码图参数，例如 `-cc '{"mode":0,"cudagraph_mode":"FULL_DECODE_ONLY","cudagraph_capture_sizes":[1,2,4,8]}'`。启动前确认模型、设备和重捕额度，图重建和恢复都要消耗额度。
- 第二个终端使用同一 Unix 账户、`ASCEND_HOTRELOAD_HOME` 和 `ASCEND_HOTRELOAD_CLIENT`。多个 Agent 分配不同的 client 名。权限边界是受信任的本地 Unix 账户，同一账户的不同 client 仅用于区分事务归属。
- 单机、单个受管 API、TP、默认单级历史。面向受管的 Worker Python 函数、Triton 定义和调用参数、关联图。未实现任意外部状态的进程快照。无 FULL 或 Skill 依赖。

## 2　最短发布路径

先在编辑目录里做真实、可逆的改动。下列例子使用 Bash、jq，均在管理终端运行。每条命令输出一份 JSON，先检查退出码和 `code` 再使用字段。

```bash
set -euo pipefail
h() { hr --protocol 3 "$@" --target dev; }
h status
D=$(h diff | jq -er 'select(.code=="DIFF_READY") | .diff_id')
P=$(h resolve --diff "$D" | jq -er 'select(.code=="PLANNED") | .plan_id')
T=$(h apply --plan "$P" --lease-ms 10000 | jq -er 'select(.code=="CANDIDATE_INSTALLED") | .tx_id')
h commit --tx "$T"
```

这条路径不采集基线、不装验证探针、不发验证推理。涉及 L2 时仍会执行更新所需的重捕。成功返回 `COMMITTED`、新 revision 和 `verification.state=UNVERIFIED`。协议只证明事务及受管资源的结构状态，精度与性能由调用者判断。若本轮只做试跑，用 `h abort --tx "$T"` 结束候选。V3 中试跑由调用者组合 apply、可选观察与 abort，旧版 `hr try` 仍保留原行为。

候选存在时实际驻留版本见 `resident`，已发布版本见 `published`，正常请求不能访问候选。默认闲置租约 5 秒，单次最多 10 秒，累计 Agent 空等最多 10 秒，另有总时限及恢复预留。准备好输入和后续命令后再 apply。查询状态不会续租。超时自动撤销候选，无法确认结构恢复时保持隔离。请勿把候选交给普通外部压测。

## 3　按需取证

```bash
cat > request.json <<'JSON'
{"schema":"hr.input/2","sampling":{"temperature":0,"seed":17,"ignore_eos":true},
 "waves":[{"id":"one","prompts":[[101,103,109]],"count":3}]}
JSON
h verify --check ranks --check resources --check cleanup
B=$(h verify --baseline --input request.json | jq -er '.baseline_id')
```

未打补丁的启动版本以及已撤销回到该版本的服务，可显式检查某个已登记的 Python 接收实例。将 `SITE` 设为实际路径，例如在对应的 Qwen4 模型上使用 `model.language_model.model.forward`。

```bash
h verify --source base --object "$SITE" --check python.binding
h verify --source base --object "$SITE" --check python.execution --check output.tokens --input request.json
```

绑定结果为 `OBSERVED`，标注 `origin=LIVE_BASE` 和 `patch_installed=false`。可用同一进程、同一 Rank 的前后 identity 比对物理恢复，结合实际命中和输出另行判断效果。未登记的名称不会得到命中证明。此选择不能用于候选或已有补丁的运行版。

下例由调用者选择。先准备新的 `D`、`P`，在 resolve 结果的 `objects` 选对象，`layout.ranks[].descriptors` 选图。每个 wave 按原样提交一次，不因未命中重试。选择 Rank 仅限制取证和报告，TP 推理仍由必要参与方协同执行。

```bash
T=$(h apply --plan "$P" --lease-ms 10000 | jq -er '.tx_id')
h verify --tx "$T" --check binding --check cleanup
h verify --tx "$T" --check python.execution --check output.tokens \
  --input request.json --baseline-id "$B"
h abort --tx "$T"
h verify --last
```

Triton 与图的示例适用于确实需要重捕的计划。把 `K`、`G` 换为该计划的实际对象和图描述符。只有需要记录捕获时才预订观察票据。

```bash
O=$(h verify --arm --plan "$P" --check graph.capture --check triton.params \
  --object "$K" --descriptor "$G" | jq -er '.observe_id')
T=$(h apply --plan "$P" --observe-id "$O" --lease-ms 10000 | jq -er '.tx_id')
h verify --tx "$T" --source capture --check graph.capture --check triton.params \
  --object "$K" --descriptor "$G"
h verify --tx "$T" --check triton.launch --check triton.params --check triton.artifact \
  --check graph.replay --check output.tokens --input request.json --baseline-id "$B"
h abort --tx "$T"
```

|检查|证据和成本|
|---|---|
|`binding`、`python.binding`、`triton.binding`|读取已安装的受管槽、实际接收实例和可执行对象的身份摘要。无推理|
|`python.execution`|临时观察函数与接收实例。只在显式输入的窗口计数|
|`triton.launch`、`triton.params`、`triton.artifact`、`triton.retired`|真实直接提交、可识别特化实参、二进制指纹、可观察旧入口。排除预热。旧入口的组级计数不代表逐对象归因，提交回执也不证明单次设备执行完成|
|`graph.binding`、`graph.capture`、`graph.replay`|静态图身份、预订捕获事实、显式输入的 dispatch 与实际程序回放。按 Rank、描述符和图代次分别记录。未预订时缺少捕获记录，回放不能倒推出新的 JIT 发射|
|`output.tokens`|实际 ID、长度、可选比较与首差位置。没有基线时仅展示实际输出|
|`output.logits`|配合 `--positions 0 --vocab-ids 10 --vocab-ids 12 --max-bytes 4096`。零起点位置，单请求、固定输出长度、无推测解码、可归因的完整词表输出。只将明确选中的 FP32 切片传回 CPU。形状或步数不清晰时不出具比较结论|
|`ranks`、`resources`、`cleanup`|管理面读取进程、版本、可用的内存及图指标、单级历史与探针清理状态。缺项显式标记|
|`timing`|管理窗口内各 wave 的耗时。单独调用不装执行探针。该耗时不代表外部服务吞吐或 TTFT|

- 输入支持 `hr.input/1` 和 `hr.input/2`。V2 输入格式单 wave 生成上限为 128 个 Token，实际受请求数、调度、上下文、词表、消息大小和时限限制。只接受可隔离的贪心采样，拒绝不支持的随机配置。位置和词表 ID 可重复传相应选项来选择多个不同值。
- 票据仅可使用一次，有效期 60 秒。恢复期捕获可用 `h verify --arm --on abort --tx T --check graph.capture` 或 `h verify --arm --on rollback --point-id U --check graph.capture`，随后显式把 `--observe-id O` 传给对应写命令。
- `h verify --baseline --input request.json --reuse` 仅复用本服务已放行、具有显式可比 Token 记录且身份和期限均有效的样本。要求来自无探针、无受保护可变状态的匹配窗口。失败不会退回自动采样。未验证的提交不会产生可信样本。
- `--last` 与 `h verify --recorded --evidence-id E --check output.tokens` 只读已保存的报告，不关闸、不调用 Worker。核对 `still_applicable`。加 `--full` 表示显示已采集的详细证据。
- `OBSERVED` 表示取证操作完成。分别看 `complete`、`missing`、`observations[].result`。未安装、未命中、参数偏差、输出差异、历史缺失分别返回不同事实。未命中及业务差异本身不会自动补测、提交、否决提交或触发回退。

## 4　放弃候选、回滚与稳定检查点

```bash
h rollback --status
h rollback --info
U=$(h rollback --dry-run | jq -er 'select(.available) | .point_id')
h rollback --point-id "$U"
```

`abort` 撤销未发布候选，保留之前的直接父版。显式 rollback 消耗唯一回退点，连续第二次返回 `NO_HISTORY`。失败后若已证明恢复当前版，原回退权仍可用。成功恢复的结构结果与精度验证独立，Agent 可以再次主动调用 Verifier。受保护的可变数据仅覆盖已有的同步 Eager、TP1、受支持的 CPU 暂存区域，使用本次关闸时的最新字节，不承诺恢复任意 Python 对象、权重、跨进程副作用或外部服务。

若计划要求暂存区保护，独立基线、已发布版本上的动态观测、提交、放弃和回滚完成时会返回 `data_recovery`。检查 `confirmed`、`released` 及逐字段 `bytes`、`saved`、`post` 和 `changed_restores`。非空字段使用 SHA-256，`binding_only` 标记仅需保护绑定的空字段。候选内的观测只返回本次是否重置暂存区的 `cleanup.data_restored`，最终操作才会释放保护。静态查询不重置数据。回执中的 `data_recovery.checkpoint_id` 是本次恢复记录摘要，不能用于持久化恢复。

稳定检查点独立于上述直接父版，按需保存。示例先在 V0 创建名为 baseline 的检查点，中间发布 V1 至 V5 时无需做验证或管理检查点。

```bash
C0=$(h checkpoint create --name baseline | jq -er '.checkpoint_id')
h checkpoint list
h checkpoint info --id "$C0"
# 由 Agent 完成 V1 至 V5 的真实发布
h checkpoint restore --id "$C0" --dry-run
# 仅在预检已返回 ONLINE_READY 并决定恢复时执行
h checkpoint restore --id "$C0"
```

恢复产生新 revision，内容回到 V0，唯一直接退路变为 V5。名称 baseline 保持不变，工作区仍保留未发布的编辑。查看 `workspace_diverged`，下一次发布前重新 diff、resolve。若目标与当前内容相同，返回 `NO_CHANGE`，不消耗回退点。

需要取得恢复阶段的捕图证据时，可以用下面的调用替代上面的实际恢复。使用只读预检确认 `recapture=true`，再按不可变的检查点 ID 申请一次性票据。票据绑定所有者、版本和操作类型，不能传给普通 apply、abort 或 rollback。Eager 不使用捕图票据。传入错误票据会拒绝操作。省略票据则按普通方式恢复，不安装观测探针。

```bash
O=$(h verify --arm --on restore --checkpoint-id "$C0" --check graph.capture | jq -er '.observe_id')
h checkpoint restore --name baseline --if-current "$C0" --observe-id "$O"
h verify --source capture --check graph.capture
# Agent 另行决定是否发起回放或输出取证
h verify --check graph.replay --check output.tokens --input request.json
```

```bash
# 显式附带当前版本的可选参考。B 必须仍属于当前稳定运行版
C=$(h checkpoint create --name measured --reference-id "$B" | jq -er '.checkpoint_id')
R=$(h verify --baseline --from-checkpoint "$C" --reference-id "$B" | jq -er '.baseline_id')
h verify --check output.tokens --input request.json --baseline-id "$R"
# 下面的管理命令彼此独立，更新需要原 ID 作为前置条件
C1=$(h checkpoint update --name baseline --if-current "$C0" --keep-old | jq -er '.checkpoint_id')
h checkpoint release --id "$C0" --dry-run
h checkpoint release --id "$C0"
h checkpoint release --name baseline --if-current "$C1"
```

检查点库保存已核验的受管 Git 基树 Python 文件与实际发布的完整覆盖、依赖和启动标识、图配置及选定参考。库以内容摘要去重、私有密钥认证、SQLite 事务更新名称。数据页可复用，逻辑释放不保证物理文件立即缩小。不要将库或密钥放入代码仓库。导入样本包含请求和输出，勿附加敏感请求。首次保存或新进程恢复需要读取本地模型、权重、配置和 tokenizer 文件做摘要，耗时随数据量而变。不会复制权重、Tensor、ACLGraph 或图池。必须保留兼容的本地模型和软件栈。可在部署时显式提供 `ASCEND_HOTRELOAD_IMAGE_DIGEST`、`ASCEND_HOTRELOAD_RUNTIME_PROFILE` 以绑定镜像和环境标识，容器内不能独立证明宿主镜像来源。

释放预检、实际释放和更新时若需回收共享源码，会在独占锁下逐份核对其余签名清单与引用索引。发现不一致则拒绝回收，保留原名称和数据。缩短管理操作耗时可通过减少未使用的检查点实现。常规发布和推理不扫描检查点库。

若在线恢复返回 `RESTART_REQUIRED`，先检查启动约束。只有在已有匹配依赖、足够资源并明确决定新建实例时，才使用新的部署名和空闲端口启动。原实例不会被自动停止或切流。

```bash
h checkpoint startup --id "$C0"
hr serve --name restored --store "$STORE" --from-checkpoint "$C0" -- \
  vllm serve "$MODEL" --tensor-parallel-size 2 --enforce-eager --port 8101
hr --protocol 3 status --target restored
```

冷启动示例对应 Eager 的 C0，图模式需沿用保存时的配置。新进程回退深度为零。启动时核对实际载入目录、各 Rank、运行参数和图配置。不可在线撤销的注册、原生扩展、未受管副作用、不同模型或已更换的依赖可能需要另行处理。认证或内容校验失败时禁止执行该检查点的代码。

## 5　Python 接口

```python
import asyncio
from vllm_ascend_hotreload.tools import Diff, Resolver, Executor, Verifier, Rollback

async def inspect_service():
    opts = dict(target="dev", protocol=3)
    diff, resolver, executor = Diff(**opts), Resolver(**opts), Executor(**opts)
    verifier, rollback = Verifier(**opts), Rollback(**opts)
    print(await executor.status())
    print(await verifier.collect(["ranks", "cleanup"]))
    print(await rollback.status())
    print(await rollback.checkpoints.list())
    change = await diff.inspect()
    if change["code"] == "DIFF_READY":
        print(await resolver.resolve(change["diff_id"]))

asyncio.run(inspect_service())
```

其它调用包括 `executor.apply(plan_id)`、`executor.commit(tx_id, dry_run=True)`、`executor.abort(tx_id)`、`verifier.arm(checks, plan_id=...)`、`verifier.collect(checks, tx_id=..., inputs=...)`、`verifier.baseline(inputs=...)`、`verifier.last()`、`rollback.preflight()`、`rollback.rollback(point_id=...)` 以及 `rollback.checkpoints.create/update/list/info/preflight/restore/startup_spec/release`。每个方法都是可独立调用的异步工具。无内置优化策略。

## 6　耗时和请求计数

V3 的时间字段以纳秒为单位。部分阶段重叠，不能相加作为总耗时。

- `cost.management_ns` 覆盖控制端处理本次 diff、resolve、apply、commit、abort、rollback 或 restore 的时间。它包含相应的 `freeze_ns`、`source_targets_ns` 和 `runtime_plan_ns`，不含调用端启动、实例发现及外层回执读写。完整 Loop 应由调用端从开始准备变更到收到最终应答单独计时。
- `cost.transaction_phases_ns` 与 `timings_ns` 给出本事务累计的排空、准备、安装、构图及决议等阶段。apply 与后续 commit/abort 会重复显示已发生的阶段。终态 `admission_closed_ns` 包含等待 Agent 选择下一步的时间。关闸中的 apply 不提前报告最终暂停时长。
- `cost.rank_recapture_ns` 按阶段列出 Worker Rank 顺序的重捕时间，包含图退役与同步，已计入对应阶段。各 Rank 并行。Eager 没有重捕时返回空对象。不能独立分离的 Triton 编译时间以 `triton_compile_ns: null` 表示。
- `cost.requests` 只计算本次工具主动提交的推理，`verification.inference_requests` 汇总本候选内的取证请求。取证另列实际输入与生成 Token 数、探针开关、请求和证据整理耗时。读取旧报告或复用样本不重复计入。各项均来自现有管理面操作，不为统计发起额外推理或设备同步。

## 7　故障与恢复

写操作可显式传 `--request-id`，不同操作使用不同 ID。跨命令可绑定 `--session` 和 `--expected-revision`。丢失应答先使用 `h status --request-id R` 和 `h status --tx T` 查询事实。相同请求 ID 的幂等回执是历史结果，不代表当前版本仍相同。遇到 `COMMIT_UNKNOWN`、`RECOVERY_REQUIRED`、`QUARANTINED` 或身份无法确认时，不盲目重试写入、反向切换或强制打开入口。保持隔离并核查控制端持久决议、实例身份和各 Rank 状态。

控制端先持久化请求意图。提交和回退还需单独持久化事务决议，核对各 Rank 的版本、受管数据、恢复和清理结果后才允许恢复接单。决议不能落盘、证据冲突或放行应答不明时，返回 `COMMIT_UNKNOWN`，并尝试隔离。只有 `isolated=true` 表示已收到隔离确认。

若最后写入客户端回执时磁盘报错，响应附带 `receipt_durable=false` 及 `receipt_warning=REPLY_PERSISTENCE_UNCONFIRMED`。此时保留已经确认的操作结果或隔离结果，按原请求 ID 查询可能仍为 `IN_PROGRESS`。保存原始响应，再用事务 ID 和当前版本核对，切勿用新请求 ID 重放写操作。

CPU 核心回归可在 Linux 和仓库测试依赖环境执行。

```bash
python -B -m unittest -v tests.test_atomic_v3 tests.test_atomic_kernel \
  tests.test_agent_tools tests.test_agent_parent_reuse tests.test_agent_state tests.test_trial_state
```

本说明对应源码功能初版。CPU 测试使用真实 Python 代码替换、Git、Unix 套接字、磁盘库和模拟 Worker、图与 JIT，不能据此宣称 A5 上精度、性能、资源增长和长期稳定性通过。逐项结果请配合对应构建的测试记录阅读。
