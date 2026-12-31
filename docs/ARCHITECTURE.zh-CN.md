# 昇腾热加载的控制流程

先读[架构演进与已知问题](EVOLUTION.zh-CN.md)了解为何拆出控制进程、如何定位运行时依赖，以及各类资源如何恢复。产品目标与验收标准见[核心设计理念](PRINCIPLES.zh-CN.md)。

如果希望更新后的推理结果与重新启动新版引擎一致，请先阅读[整份工作区、函数引用和冷启动验证](RESTART_EQUIVALENCE.zh-CN.md)。它说明了何时保留原函数对象、何时需要全新进程，以及如何核对 V1、热更新 V2 和冷启动 V2 三者的结果。

这条实验分支以 `b0691f8` 为起点。目标是在保留原有 `vllm serve` 参数的前提下，用一组可重复调用的命令完成定位、验证、发布和回滚。当前适合隔离的开发服务。

## 从进程看一次更新

以单机 DP2、TP4、两个 API 进程为例。原有 API、DP 协调器、EngineCore 和 Worker 仍由 vLLM 启动。托管命令额外保留一个独立控制进程。业务流量直接进入原来的端口。

| 位置 | 谁负责 | 要做的事 |
|---|---|---|
| 控制进程 | [serve.py](../vllm_ascend_hotreload/managed/serve.py) 和 [controller.py](../vllm_ascend_hotreload/managed/controller.py) | 持有部署名、计划和版本，落盘操作意图与回执，拒绝重复提交 |
| 每个 API 进程 | [endpoint.py](../vllm_ascend_hotreload/managed/endpoint.py) 和 [frontends.py](../vllm_ascend_hotreload/managed/frontends.py) | 通过私有 Unix 套接字注册，统计请求，统一关闭和开放入口 |
| 选出的一个 API 进程 | [engine_group.py](../vllm_ascend_hotreload/managed/engine_group.py) | 持有引擎侧事务，避免每个 API 进程都向同一批 Worker 发起更新 |
| 每个 EngineCore | [collectives.py](../vllm_ascend_hotreload/managed/collectives.py) 和 [live_scheduler.py](../vllm_ascend_hotreload/live_scheduler.py) | 核对核心身份、排空状态及调度上限，收集本组 Worker 回执 |
| 每个 Worker | [worker.py](../vllm_ascend_hotreload/live/worker.py) | 在本进程准备新绑定，按需重捕图，验证调用、输出及资源，失败后恢复 |

DP 场景使用 `call_utility_all_async` 收集每个核心的结果。控制器核对核心编号、实例、Worker 集合和本次调用编号。只拿到 DP0 的成功回执无法发布。每轮验证都显式向不同的 DP 副本投递请求。

如果已有 `--worker-extension-cls` 或通过 `--config`、`-c` 传入配置，启动器原样传递原生命令。插件只在这个托管会话中给 `WorkerWrapperBase` 增加一个独立命名的管理方法。热加载状态保存在包装对象上，实际修改仍落在目标 Worker。原扩展的初始化、销毁和同名业务方法继续由 vLLM 调用。如果管理方法已被占用，插件保留原方法，禁用这个适配器。实现见 [worker_rpc.py](../vllm_ascend_hotreload/managed/worker_rpc.py)。

## 让 Agent 操作

显式使用 `hr --protocol 3` 时，取证和发布可独立调用。V3 的 Verifier、Rollback、兼容层和事务分工见[源码边界](V3-BOUNDARIES.zh-CN.md)。以下默认命令继续沿用开发分支原有流程。

第一次使用从 [四个短命令](../README.md#先跑通一轮) 开始。日常开发中只需修改 `hr` 列出的目录，再运行 `hr try`。下文保留完整 CLI，用来设置独立冷启动验证、显式选点或检查详细回执。

### 从修改内容决定更新路径

1. 控制器锁定本次服务会话，读取 Git 基线和完整差异。请求使用 `--spec` 时只处理明确提交的配置或制品。
2. 对于 Python 函数，按符号在各进程中查找对象、引用和依赖。对于 Triton 定义，查找已支持的调用者并重建受影响的内联链。禁止跳过不支持的改动后发布剩余部分。
3. 各 Worker 在本地验证候选和当前状态。控制器按实际部署汇总结果，要求重捕图时检查图形状与回放。试跑会恢复原状态。发布与撤销都要求服务会话和版本匹配。
4. JSON 中的 `apply` 和 `undo` 是参数数组。标记 `replayed` 的结果来自历史回执。若 `current_revision` 已变化，不会返回过期的执行命令。写操作丢失应答时用 `receipt` 数组查询原操作。遇到 `RECOVERY_REQUIRED` 停止写入并核对状态。

### 需要细粒度控制时

`hr serve` 与 `ascend-hotreload serve` 共用启动参数。可传入 `--pd-peer`、`--restart-profile`、`--restart-ref`、`--limits-profile` 和 `--limits-pin`。使用 `--boot-worktree` 时直接启动冷参考实例。P/D 的配对验证范围取决于具体连接器，多机部署仍须独立联调。

在运行 vLLM 的 Python 环境里安装插件。下列示例中的模型路径、TP 和 DP 按实际服务填写。启动命令分隔符之后保留原生参数。

```bash
python -m pip install -e . --no-deps --no-build-isolation
ascend-hotreload serve --name dev --workspace /work/vllm-ascend -- \
  vllm serve "$MODEL" --tensor-parallel-size "$TP" --data-parallel-size "$DP"
```

`--workspace` 仅用于信任本机开发者代码的实验。服务应从单独安装的基线版本导入 vLLM-Ascend。编辑区应是与该基线一致的独立 Git 仓库，避免延迟导入提前加载候选。只试内置变体时可以省略此参数。

如果容器中只有安装好的包，启动服务**之前**可以先运行 `ascend-hotreload init-workspace --dest /work/vllm-ascend --json`。该目录必须尚不存在。默认只复制 `vllm_ascend` 的 Python 模块，并创建一个本地 Git 基线。加上 `--package vllm_ascend --package vllm` 可同时纳入两个包。在本次镜像中两个包分别有 1106、3746 个 Python 文件。命令不复制权重、二进制算子和符号链接，也不会向远端推送。检查返回的 `packages` 和 `base_commit`，确认来源符合预期。从编辑区之外启动服务，不要将编辑区加入服务的 `PYTHONPATH`。

在另一个终端进入登记过的代码仓库。先查服务状态和可用调用点，然后修改一个方法或已登记的 JIT 实现。

```bash
cd /work/vllm-ascend
ascend-hotreload list --json
hr=(ascend-hotreload --target dev)
"${hr[@]}" status --json
"${hr[@]}" sites --prefix runner. --json
"${hr[@]}" plan --worktree . --max-level L4 --json
```

默认扫描整个工作区，只允许一个已跟踪文件的一个定义发生变化。如果 Agent 同时修改了测试或笔记，可以用 `plan --worktree . --file vllm_ascend/worker/v2/model_runner.py --json` 指定相对仓库根目录的文件。显式指定文件会选中其中**所有改动的方法体**。单方法计划请核对 `source.path` 和 `source.excluded_files`。工作区其他文件的改动不会跟随发布。

使用返回的 `plan_id` 和 `base_revision`。同一逻辑操作的重试应复用同一个请求 ID。下列示例假定起始版本为 0。

```bash
"${hr[@]}" trial --plan "$PLAN_ID" --request-id dev-t1 --json
"${hr[@]}" receipt --request-id dev-t1 --json
"${hr[@]}" apply --trial dev-t1 --expected-revision 0 --request-id dev-a1 --json
"${hr[@]}" rollback --to 0 --expected-revision 1 --request-id dev-u1 --json
```

试运行必须先恢复基线才会返回 `TRIAL_RESTORED`。正式发布后版本变成 1，回滚原版内容后版本变成 2。操作超时时先用 `receipt` 查询。返回 `IN_PROGRESS` 时再看 `status --json` 的 `operation`，其中有请求 ID、阶段、当前步骤和耗时。概率验证还会报告第几条输入。该字段只供排障，不能据此判定提交成功。失败回执会尽可能记录 `evidence.failure_at` 及其 `first_error`。遇到 `RECOVERY_REQUIRED` 时保留日志，停止自动提交。不能用新的请求 ID 重试状态未知的写入。

### 从现场配置生成计划

`list --json` 只检查本机同一管理目录下当前用户的私有控制套接字。按 `next_after` 传 `--after` 翻页。返回 `UNAVAILABLE` 的条目可能是失效套接字或超时，不能自动选为发布目标。明确选择 `target`，再从 `status` 保存 `session`、`revision` 和 `spec`。

可以直接把目标 JSON 从标准输入传给 `plan --spec -`。例如在 TP2 上调整并发上限，并要求 TP 保持 2。

```bash
echo '{"settings":{"tensor_parallel_size":2,"max_num_seqs":4}}' | "${hr[@]}" plan --spec - --json
```

只比较已提供的字段。与现场相同的值自动跳过，整份配置一致时返回 `NOOP`。`spec.settings` 中的拓扑、启动参数和缓存设置来自前端已解析配置，`auto` 表示配置值，不代表已从设备读取了实际数据类型。

| 返回值 | 对这次变更的处理 |
|---|---|
| `UNSUPPORTED_L4` | 需要重建物理 KV 池，例如调整缓存类型。当前只有逻辑块配额 |
| `REQUIRES_L5` | 涉及最大模型长度、图执行开关等启动设置。需要另行启动，托管路径尚未接入驻留权重复用 |
| `REQUIRES_L6` | 需要改变并行布局。停止提交并单独规划拓扑 |
| `COLD_START_REQUIRED` | 模型身份、权重类型或量化格式需要独立冷启动 |

多个设置同时受阻时，`blocked_settings` 列出阻塞项、分类和是否读到了原值。整个计划被拒绝，能单独执行的项目也不会被提交。调高 `--max-level` 不能启用尚未实现的操作。

### Agent 如何防止把旧指令提交到新服务

部署名可以复用，版本号也会在新服务中从 0 开始。首次读 `status` 时保存 `session`，后续命令都可以在子命令前传同一个 `--session`。这是可选的启动身份校验。它优先于请求 ID 重放、版本检查和变更计划。

```bash
SESSION=$(ascend-hotreload --target dev status --json | python -c 'import json,sys;print(json.load(sys.stdin)["session"])')
hr=(ascend-hotreload --target dev --session "$SESSION")
"${hr[@]}" plan --worktree . --json
"${hr[@]}" receipt --request-id dev-a1 --json
# 控制服务已经退出时，从该会话的私有目录读取原始记录
"${hr[@]}" receipt --request-id dev-a1 --archived --json
```

收到 `STALE_SESSION` 后重新发现服务并规划变更。离线查询不会连接当前服务，也不会创建或恢复引擎。若磁盘记录完整，外层返回 `ARCHIVED_RECEIPT`，内层 `receipt.code` 说明当时的结果。若只有开始或决策记录，返回 `RECOVERY_REQUIRED`。旧会话的成功记录不能说明当前进程已加载同一个实现。

### 改一个方法，作用到多层模型

一个 `MLP.forward` 可能对应几十个实例。直接执行 `plan --worktree .` 会返回 `AMBIGUOUS_OWNER`，并列出匹配路径。要只试一层，可以从列表中取一个名字传给 `--site`。要修改所有匹配层，可以生成一份批量计划。

```bash
"${hr[@]}" plan --worktree . --all-matches --json
"${hr[@]}" trial --plan "$PLAN_ID" --request-id layers-t1 --json
```

请检查 `spec.targets`，再将上一步返回的 `plan_id` 赋给 `PLAN_ID`。当前允许每个 Worker 上相同的 2～128 个独立模型实例，路径合计不超过 8 KiB。存在共享别名的对象不进入候选列表。签名绑定具体路径集合。每个 Worker 对每个改动的方法体只编译一次，分别绑定原对象。Eager 验证要求每层执行。完整图在一轮重捕中检查每个形状的每层。任何一层失败都会触发整组恢复，恢复确认缺失时隔离服务。

显式选择 `--all-matches` 时，相邻的多个模型 `forward` 定义可以组成一个签名包。每个方法分别保存原始代码摘要与完整的接收对象列表。各 Worker 重查每个定义的目标集合，并验证各集合不重叠、并集与计划一致，然后完成所有绑定，只重捕一次图。前后穿插的 API 或调度器步骤保留原顺序。Triton 或原生算子的改动仍各有独立的图重捕约束。

| 状态 | Agent 可以做什么 |
|---|---|
| `READY` | 单引擎控制器已连接，可查询具体方案 |
| `GROUP_READY` | 已发现多入口或多核心适配器，具体操作还需逐个核心核对 |
| `API_ONLY` | 仅尝试 API 进程拥有的方法 |
| `READ_ONLY` | 查看受限原因，保留用户已有部署参数 |
| `NOOP` | 目标状态已满足，无须提交 |
| `STALE_PLAN`、`STALE_REVISION` | 重新读取现场并生成计划 |
| `BUSY` | 默认退避。允许等待时显式使用 `--on-busy drain` |

### 一起修改多个源文件

可以用一次 `--file` 选中同一文件的多个方法，也可以重复传入多个文件。按文件参数顺序、文件内定义顺序处理，总共最多八个定义。一个模块中多个 JIT 内核可能共享调用方，目前只允许改动其中一个。下面的单引擎例子假定 API 的请求编号方法和 Qwen4 的解码层都已经修改。

```bash
"${hr[@]}" plan --worktree . --file vllm/v1/engine/input_processor.py \
  --file vllm/models/qwen4_exp/amd/model.py --all-matches --max-level L0 --json
```

两项共用一次入口暂停和一个版本号。`--all-matches` 只展开模型的 `forward`，其余方法都要唯一定位。请核对 `source.paths` 的去重文件列表、`source.files` 中逐个定义的记录、`source.excluded_files` 和 `spec.changes`。若某个文件只有注释变化、某项没有匹配对象或与另一项涉及同一对象，则拒绝整批。不能用 `--site` 跳过同一文件的其他改动。试验或发布时，如后续步骤失败，已完成的步骤按相反顺序恢复。无从确认恢复结果时服务停止接单。

### 增加冷启动参考检查

同样的输出 token 可能对应不同的概率。准备一份公开测试用的 token 序列，用原生服务给每个位置打分。第一项没有前文，因此从第二个 token 开始比较。下面的容差仅演示参数用法，实际值应根据重复运行的波动和可接受误差确定。

```bash
echo '[[101,103,109,117,131],[146,158,167,188,190]]' > /tmp/probe-ids.json
ascend-hotreload reference --base-url http://127.0.0.1:8000 --model "$MODEL" \
  --tokens /tmp/probe-ids.json --rounds 3 --atol 0.001 --max-bias 0.0002 --json > /tmp/stock.json
"${hr[@]}" plan --worktree . --logprob-ref /tmp/stock.json --json
```

请先确认原生服务支持 prompt logprobs。启用昇腾细粒度 LM-head TP、快速 KV 共享预填充或禁用 logprobs 时，托管服务会通过 `features.prompt_scoring_blocker` 说明原因，仅拒绝附带概率参考的操作。普通 TP 不触发 LM-head TP 限制。

把测试文件放在已登记的 Git 仓库之外。首次采集使用 `/v1/completions`，要求原生服务返回相同的 `prompt_token_ids` 和每个位置指定 token 的 `prompt_logprobs`。模型名是采集标签，请确认原生服务和托管服务的权重、词表与设置一致。测试数据会进入计划及回执，请勿使用真实用户请求。

每个 DP 副本单独计算最大绝对误差和有符号平均偏差的绝对值。试运行检查 A、B、恢复后的 A。发布 B 前再次验证。基线不匹配时不安装，候选不匹配时自动恢复，恢复验证失败时保持隔离。此检查是额外条件，不会放宽原有输出和命中检查。

### L4 调度上限与独立冷启动结果

将活跃请求数从 8 调到 4 可能改变批处理方式。即使最终 token 相同，概率或排名也可能变化。默认策略会拒绝这种变化并验证恢复。只有需要认可目标配置自身的数值变化时，才使用下方的独立参考。全程使用隔离测试流量。

当实际调度探针和参考结果不同时，查看引擎回执的 `limit_difference`。字段 `baseline` 为 `pre_change` 时对比修改前的结果，回滚时用 `startup` 对比保存的原始基线。即使已批准目标配置，回执也保留差异。

| 差异码 | 含义 |
|---|---|
| `TOKENS_CHANGED` | 至少一条序列的生成 token 改变。用 `changed_token_sequences` 和 `compared_requests` 查看数量。前八个例子的 `wave`、`dp`、`request` 分别为从 0 开始的请求批次、副本和副本内序号 |
| `SCORES_OR_RANKS_CHANGED` | 所有生成 token 摘要相同，包含概率和排名的完整结果不同 |
| `UNCLASSIFIED` | 缺少逐请求记录或记录结构不一致。不能据此推断只有浮点误差 |

1. 为这一套权重、词表、镜像、插件、设备和启动参数选定一个唯一标识。在相同环境单独冷启动**目标**配置，保持预分配上限 8，只把有效并发设成 4。示例中 `COMMON` 是用户原有的参数数组，不包含示例列出的上限。

```bash
PROFILE=qwen4-build42-tp2-bf16
ascend-hotreload serve --name cold --limits-profile "$PROFILE" -- \
  vllm serve "$MODEL" "${COMMON[@]}" --max-num-seqs 8 --max-num-active-seqs 4 --max-num-batched-tokens 2048
```

2. 在另一个终端首次执行验证。上限参数填写原服务的实际值。控制器暂停接入，执行两次相同的压力请求，核对调度器观测和完整输出摘要。成功时返回 `REFERENCE`、`pin` 和两轮记录，服务版本仍为 0。重复查询请复用同一个请求 ID。

```bash
ascend-hotreload --target cold limits-reference --request-id cold-8-to-4 \
  --prior-max-num-active-reqs 8 --prior-max-num-scheduled-tokens 2048 --json > cold.json
```

3. 人工确认 `cold.json` 中的模型和版本、`prior`、`desired`、输出以及调度峰值，按需批准顶层 `pin`。结束冷启动服务，再为**原始**配置的独立启动提供这个摘要。控制器不会从试验结果自动学习或批准摘要。

```bash
ascend-hotreload serve --name dev --limits-profile "$PROFILE" --limits-pin "$APPROVED_PIN" -- \
  vllm serve "$MODEL" "${COMMON[@]}" --max-num-seqs 8 --max-num-active-seqs 8 --max-num-batched-tokens 2048
# 在另一终端生成计划，继续使用前面的 trial、apply、rollback 流程
ascend-hotreload --target dev plan --kind scheduler --max-num-active-reqs 4 --json
```

只有上述配置及结果逐项匹配才会在回执中看到 `policy=approved-cold-target`。回滚仍要匹配变更前的原始基线。冷启动引用仅供单入口、独立本机引擎使用，不能用于 P/D 或多引擎批准。部署标识由操作者维护，不会自动校验权重内容。不能沿用旧标识批准另一套权重。

### 每步总预算和长输入切分阈值

两个参数的实际作用不同。以本次 TP2、Eager、关闭异步调度与前缀缓存的 Qwen4-35B-A3B 为例。起始最大并发为 8，每步总预算为 2048，单条长输入阈值为 0。下面两条命令分别生成独立计划。每次先完成试验、发布和回滚，再生成下一个计划。

```bash
"${hr[@]}" plan --kind scheduler --max-num-scheduled-tokens 1152 --max-level L4 --json
"${hr[@]}" plan --kind scheduler --long-prefill-token-threshold 1152 --max-level L4 --json
```

| 改动 | 压力请求 | 实际观测 | 试运行 / 发布 / 回滚 |
|---|---|---|---|
| 每步总预算 2048 → 1152 | 1 条，输入长 1377 | 每步总量峰值 1377 → 1152 → 1377，生成 token 变化 1 条 | 3.81 / 2.06 / 1.75 秒 |
| 长输入阈值 0 → 1152 | 2 条，每条输入长 1377 | 竞争时单条峰值 1377 → 1152 → 1377，每步总量峰值仍为 2048，生成 token 变化 1 条 | 4.13 / 2.28 / 1.90 秒 |

两次变更在默认严格模式下都被拒绝并恢复。对两个目标分别冷启动，额外传入对应的 `--max-num-scheduled-tokens 1152` 或 `--long-prefill-token-threshold 1152`，其余参数保持原值。给 `limits-reference` 传入 `--prior-max-num-active-reqs 8 --prior-max-num-scheduled-tokens 2048 --prior-long-prefill-token-threshold 0`。两轮结果均复现了各自热切换后的完整输出。上表是实验服务显式登记这两个参考后测得的单次耗时。两次发布的重复提交原样返回回执，版本依次为 1、回滚到版本 2、发布为版本 3、回滚到版本 4。回滚恢复的内容都与原始基线相同。

改用 1024 时两份参考均不匹配。总预算变化只改变了分数或排名，单条阈值变化改变了两条序列中的一条。两项均被拒绝。短输入的固定概率探针在这些实验里没有出现差异，因此只验证短输入不能发现长输入切分带来的变化。

## 支持范围与证据

| 等级 | 这版可以验证的操作 | 仍需专门适配的情况 |
|---|---|---|
| L0 | API 方法、已登记的 Worker 对象方法、单引擎调度观察，检查实际调用次数 | 任意闭包、类布局、初始化副作用、外部提前缓存的引用 |
| L1 | 登记的 Triton 入口和同模块内唯一的直接内联调用链，私有命名空间重建 JIT 对象 | 跨模块内联、多条调用路径、任意 autotune 包装 |
| L2 | 已支持的完整解码图重捕获与按形状回放检查 | 分段图恢复、通用 torch.compile 失效与重新编译 |
| L3 | 已批准的 Ascend C 制品和声明过的调用 ABI | 任意共享库替换、改权重布局、运行中卸载未知二进制 |
| L4 | 多核心调度上限、单引擎逻辑 KV 配额 | 物理显存重分配、KV 数据类型切换、跨 P/D 协调 |
| L5、L6 | 标记需要重启或拓扑变更的请求 | 自动复用驻留权重、自动重分片和安全切流 |

源码模式保留实例方法的接收对象、原始全局变量和默认参数，也支持普通 `@staticmethod`。使用 `super()` 时复用已有的类引用。针对 V2 的 `NPUModelRunner.sample_tokens`，先核对运行时守卫的代码和闭包，再用同一份守卫代码包装候选方法。其他装饰器需要单独适配。Triton 支持保留现有 `do_not_specialize` 字面量参数名列表，不能在改函数体时顺便改装饰器。

托管启动不会强制调整 P/D、PCP、EP、LoRA、推测解码或图模式。能启动原服务和能安全热改某个位置需要分别确认。多 API 入口可统一关闭接入。多引擎路径支持一次提交一组 Worker 变更与调度上限，暂时不允许在同一批中混入 API 方法、调度器代码或 KV 配额。本机多引擎可在已发布变更上继续叠加独立的引擎变更，先撤回最后一次发布。所有入口保存同一份有序记录，发起引擎事务的入口还要核对引擎内部的发布历史。目标重叠或需要再次重捕已有图时仍会拒绝。多入口的 API 方法更新和双端 P/D 协同暂时只保留一个活动版本。

托管模式按实际并发上限和单步 token 预算生成解码验证批次，要求每个受影响的完整图形状都出现回放证据。若既有图形状超出当前可验证容量，本次写入会被拒绝。原来的 HTTP 实验入口仍沿用 16 条的验证上限。

## 如何复核

用指定镜像中的 Python 环境，在仓库根目录运行以下命令。先完成本地安装以注册 vLLM 插件。

```bash
export TORCH_DEVICE_BACKEND_AUTOLOAD=0
python3 -B -m unittest discover -v
python3 -B -m benchmarks.managed_plugin
python3 -B -m benchmarks.managed_contract
python3 -B -m benchmarks.managed_barrier
```

| 检查 | 本次验证结果 | 证据边界 |
|---|---|---|
| CPU 回归 | 基线 298 项，本轮 540 项通过 | 包括真实进程与套接字，Worker 计算、图回放及 P/D 传输使用模拟输入 |
| 插件加载 | 镜像中的 vLLM 成功注册两种 EngineCore 工具，未增加业务路由，退出后无残留套接字 | 使用元数据客户端 |
| 协议与调度 | 真实 vLLM 返回对象中的三个 token 概率一致，成功和失败的模拟接收分别记为 128 和 0 | 使用真实调度器回调，未读取或传输真实 KV 数据 |
| 进程同步 | 4 个 Gloo 进程模拟 DP2、TP2，故意延迟一个进程，3 轮均无提前返回 | 仅验证 CPU 进程同步 |

镜像中的 Triton 3.6.0 也已验证三层 JIT 对象重建及参数保留。以上环境变量仅用于 CPU 验证，启动 NPU 服务前请恢复正常运行环境。

### Qwen4 实机记录

在镜像 `aa3c8b28c555` 和两张 Ascend 950DT 上，用 Qwen4-35B-A3B 做 TP2 实验。第一轮为 Eager、BF16、纯文本，最大上下文 4096，并发上限 8，调度 token 上限 2048，关闭前缀缓存和异步调度。这些只是本轮对照参数。卡的可见性、设备张量运算和双卡通信分别验证。容器中驱动的 URMA 路径及 HCCL 拓扑与宿主机对齐。

| 操作 | 结果 |
|---|---|
| 改动 V2 `sample_tokens` 的 Python 函数体，保留原有运行时守卫 | 两名 Worker 验证时各命中 3 次。试运行恢复、正式提交、相同请求 ID 重试和回滚均通过。版本依次为 0、1、1、2 |
| 将一项参考 logprob 减 1，容差设为 0.001 | 在安装前拒绝，版本保持 2，服务继续推理 |
| 将 `qwen4.hc_combine_final` 换成 Triton `tile256` | 两名 Worker 验证时各命中 240 次。提交和回滚分别到版本 3 和 4，参考概率最大绝对误差为 0 |
| 直接改 `vllm_ascend/ops/triton/qwen4_exp/hc.py` 里的一个 Triton 内核 | 另一处 Python 改动仍保留在编辑区，计划用 `--file` 限定范围。每个 Worker 各命中 160 次，发布、重复提交和回滚通过 |
| 把活跃请求上限从 8 降到 4，使用默认严格检查 | 调度峰值确实降为 4。生成 token 的摘要一致，但包含概率和排名的摘要发生变化。试验被拒绝，恢复后峰值和完整输出摘要均与基线一致 |
| 独立冷启动有效并发为 4 的实例，另启并发为 8 的实例并批准前者的精确摘要 | 冷启动两轮的峰值均为 4，完整摘要和上次被拒绝的候选相同。新服务使用 `approved-cold-target` 策略完成 8 → 4 → 8，重复提交不增加版本，回滚后完整输出摘要与原始基线一致 |
| 逻辑 KV 配额从 3863 调到 3799 | 在 3864 个物理块中保留 1 个空块和 64 个暂不分配的块。超额申请被拒绝，发布、重复提交和回滚通过。回滚后可分配量恢复至 3863，没有归还物理显存 |
| 旧版 Ascend C `hc256` | 遇到过正式发布后概率请求超时和另一轮候选验证超时，控制器隔离待恢复实例。仅释放 Python GIL 的实验也在恢复后超时 |
| 修改异步回调后，交替使用 `hc256` 和 `hc512` | 8 轮依次完成试运行、发布、重复提交、真实生成、回滚和再次生成。24 次事务，版本从 0 到 16，API、EngineCore 和两个 Worker 身份不变。每次发布每个 Worker 各记录 240 次调用，输出与 logits 摘要一致 |
| 对 `hc256` 额外执行 `trial --benchmark 7` | 单流吞吐相对前后基线降低 2.77%，基线漂移 1.51%。`apply --require-gain` 返回 `GAIN_NOT_PROVEN`，版本与事务数不变 |

本次 L3 复测在默认 `TASK_QUEUE_ENABLE=1` 下进行。原生回调现在只捕获裸指针、流和尺寸，提交端将输入输出记录到 NPU 分配器的当前流，同时释放 GIL。测试用 Worker 临时加入延时堆栈采集，未加入发布包。8 次成功不能证明所有异步异常已解决。使用本版的原生改动时，应离线重编库并重新登记内容摘要。原有库不会被自动替换。

上述 L0 和 L1 操作没有改变 API、EngineCore 或 Worker 进程身份。验证固定概率时由独立原生进程提供两条输入，三次采样共核对 8 个位置。该检查独立于代码切换前后的完整 logits 哈希检查。对于改变批处理方式的调度上限，比较每个请求的生成 token、排名和概率。

可按 [未修改源码时的性能对照](MANAGED.md#verifying-a-fresh-service) 复测。原生、托管、再次原生按顺序单独启动，客户端每组预热 2 轮，计时 7 轮。下表是每轮输出 token/s 的中位数。每个服务使用同一套工作负载。

| 并发和长度 | 原生 A | 托管 B | 原生 A′ | 判断 |
|---|---:|---:|---:|---|
| 单并发，每轮 20 条，输入 32、输出 8 | 10.436 | 10.333 | 10.349 | 140 条计时请求的输出全部相同，TPOT P95 未稳定满足 2% 容差，总体证据不足 |
| 4 个独立 HTTP 请求并发，每轮 24 条，输入 64、输出 16 | 38.191 | 38.386 | 38.373 | 两次原生的 7 轮输出摘要均有差异，无法判定等价 |
| 每组 4 条提示合并进同个 HTTP 请求，每轮 24 条，输入 64、输出 16 | 38.235 | 37.658 | 38.235 | 168 条中，两次原生有 14 条不同。两次原生一致的 154 条中，托管有 6 条不同，无法判定等价 |

评估时不能只用吞吐中位数。用 `--packed` 可以把同组提示放进一个请求并保存每条输出的哈希，区分两次原生都一致的样本和波动样本。具体调度批次仍由 vLLM 决定。以上结果无法覆盖其他部署方式或跨节点 P/D。

### TP2 同时开启异步调度和前缀缓存

同一模型、同一镜像的原生服务打开这两个开关后，短提示的输出与关闭两项时不同。因此另行采集了 3 轮相同配置的参考，8 个固定 token 位置的 logprob 在重复运行间保持一致。

| 变更 | 实测结果 |
|---|---|
| 修改 `Qwen4ExpDecoderLayer.forward` 的返回语句，等价改写 | 发现 40 层。使用 `--all-matches` 后，两张卡上每层各记录 3 次调用。提交耗时 1.67 秒，绑定步骤约 0.69 毫秒 |
| 等价改写 `InputProcessor.assign_request_id` 静态方法 | 只修改 API 进程。提交耗时 1.37 秒，Worker 未换绑 |
| 同一份声明同时更新以上两处 | 4.18 秒完成试运行和恢复。正式提交用 2.39 秒，版本从 4 到 5，再次规划同一配置返回 `NOOP`。回滚后版本为 6 |
| 故意把 40 层返回的隐藏状态清零 | 输出与 logits 变化，拒绝候选。单独试验时成功恢复，和 API 修改一起试验时也撤销了已安装的 API 方法 |

整个过程中入口、引擎和两名 Worker 的进程身份保持不变。各项正确变更与原生参考的最大绝对 logprob 误差为 0。耗时是这几次单独操作的观测值。

后续使用相同配置再次启动，直接用两个 `--file` 参数选择这两个文件。试运行耗时 4.14 秒，正式发布耗时 2.36 秒，回滚耗时 1.80 秒。与手写目标配置的结果一致。

这一版 `AsyncScheduler` 将执行流水化，继承的 `schedule()` 仍是同步方法。插件核对正在使用的实例、基类和原方法，仅在适配成功时允许绑定观察逻辑。它禁止候选重排调度结果，保留原有队列和 KV 所有权。将 API 方法、调度器观察、40 层模型方法、采样观察以及 HC Triton `tile256` 组合为一个版本，分别命中 1、5、每卡 120、每卡 3 和每卡 240 次。调度器原方法调用 5 次，没有回退。该组合试运行含恢复耗时 14.66 秒，正式发布 4.77 秒，回滚 4.11 秒。

用 1,220 个输入 token 连续请求两次，观察到 `vllm:prefix_cache_hits_total` 分别增加 0 和 1,152。试运行 `runner.sample_tokens` 并恢复后，再次发送相同请求，命中增量依次为 0 和 1,152。四次输出摘要一致，说明这次切换清理了原有前缀，之后能够重新利用缓存。管理套接字权限为 0600，业务端口上的 `/v1/admin/engine` 返回 404。

还用原生 YAML 配置指定了一个自定义 Worker 扩展，故意让它使用同名的 `live_reload_action` 方法和 `_live_participant` 属性。在保留前缀缓存和异步调度的情况下，两卡成功试运行、发布、重复提交及回滚编辑区的采样方法。两名 Worker 均命中 3 次，提交耗时 1.41 秒，回滚 1.09 秒。原扩展在初始化和销毁时分别记录自己的返回值，两次的进程号、扩展类和私有值逐卡一致。

### 完整解码图的热更新

第二组实验在同一镜像、模型和 TP2 上把 Eager 改为 `--compilation-config '{"mode":0,"cudagraph_mode":"FULL_DECODE_ONLY","cudagraph_capture_sizes":[1,2,4,8]}'`，单独设置 `TASK_QUEUE_ENABLE=0`。其余模型参数一致。三项依次在同一组进程上执行。

| 变更 | 规划等级 | 试运行含恢复 | 正式发布 | 回滚 |
|---|---|---:|---:|---:|
| Triton `tile256` | L1、L2 | 14.69 秒 | 5.25 秒 | 4.78 秒 |
| Ascend C `hc512` | L3、L2 | 9.86 秒 | 5.21 秒 | 4.73 秒 |
| Python `model.forward` 增加调用观测 | L2 | 9.61 秒 | 5.07 秒 | 4.98 秒 |

表中是引擎事务的耗时，包含验证。试运行和恢复各重建一次，随后发布和回滚各重建一次。每名 Worker 共重建 12 次、退役 48 个旧图对象，最后每个形状各回放两次。每次重复提交都返回已有回执，最终版本 6。将 Python 变更限定在 L0 时，在规划阶段返回 `LEVEL_EXCEEDED`。

再用独立的原生完整图服务采集三轮概率，随后在相同配置的托管实例上试验编辑区的 40 层解码方法。试运行含恢复 9.20 秒，正式发布 5.19 秒，回滚 4.82 秒。两卡的 40 层各执行 12 次，每个形状各捕获 40 次，验证时每个形状回放两次。重复请求没有再次重建图。各阶段与原生参考的最大绝对 logprob 误差为 0。

修改上游 `Qwen4ExpModel.forward` 时返回 `NO_LIVE_TARGET`。本次模型中实例直接绑定的是 `AscendQwen4ExpModel.forward`，可从 `sites --prefix model.language_model.` 的 `model.language_model.model.forward` 条目核对。子类内部仍可能通过 `super()` 调用父类方法。实例级适配器无法单独替换这条父类调用，整批拒绝，避免误改子类。

Agent 收到 `NO_LIVE_TARGET` 时，可以查看可选字段 `diagnostics`。所有 Worker 的记录一致时，`OVERRIDDEN_METHOD` 会指出实际绑定的子类方法，`BASELINE_NOT_VERIFIED` 表示同名方法未能通过原始代码校验。若源码归属可以确认，`source_path` 给出相对包路径。请复核后再选择文件。捕获时未命中会在失败回执中显示形状、漏掉的对象数量和第一个对象路径。`failure_at.first_error.step` 保存最早出错的步骤，避免被后续恢复动作覆盖。

一次独立实测中，修改被覆盖的父类方法返回了子类的正确相对路径 `vllm_ascend/models/qwen4_exp/model.py`，没有开始事务。第二次测试命中不到 `model.language_model.forward`，两卡在 `rebuild` 阶段均报告形状 8 漏掉该对象。第三次故意将输出清零，拒绝发生在 `verify_candidate`。后两次恢复后，输出、logits、概率与参考一致，每种形状在两卡各回放两次，最终版本保持 0。

同一个双卡服务上做了以下三组试验。每组都开启 `--all-matches`，并按同一套原生完整图参考验证。

| 修改的定义 | 每卡涉及的对象 | 结果 |
|---|---:|---|
| 解码层和 `Qwen4ExpForCausalLM.forward` | 41 | 该路径绕过 `language_model.forward`，捕获证据不足，试运行拒绝。恢复后输出和 logits 摘要一致，版本 0 |
| 同一文件的解码层和 `Qwen4ExpForConditionalGeneration.forward` | 41 | 试运行含恢复 10.05 秒，提交 5.35 秒，回滚 4.70 秒 |
| 在上一组基础上加上另一个文件中的 `AscendQwen4ExpModel.forward` | 42 | 试运行含恢复 9.95 秒，提交 5.27 秒，回滚 4.69 秒 |

最后一组在每个形状上都记录到 42 个对象的捕获，每个对象在验证期共命中 12 次，每卡合计 504 次。两项成功试验的重复提交都未增加图重建次数，最终版本为 4。

```bash
"${hr[@]}" plan --worktree . --all-matches --max-level L2 --json \
  --file vllm/models/qwen4_exp/amd/model.py \
  --file vllm_ascend/models/qwen4_exp/model.py
```

所有变更都和各自模式的基线比较。本次一条真实生成请求在 Eager 和完整解码图下的续写不同。两者的 prompt 概率样本相同。不能由此推出跨模式的输出等价。异步队列开启时的重捕获仍需处理历史上的[双卡阻塞风险](failure-notes.md)。插件不替用户更改启动配置。

另在两张卡空闲时对新版原生库做了独立设备测试。三种张量算子反复切换 100 轮后，预热后已分配的设备字节数稳定。两个 HC 变体分别拒绝了 24 个非法 ABI 用例，并检测到人为替换的错误输出。两个增益为 1 的实现分别在非默认流上通过了 20 轮数值检查。

### 单机 DP2 的真实进程和带流量验证

保持 Eager 组的模型、镜像和长度，改成 TP1、DP2，使用 vLLM 默认的两个 API Server。观测到一个启动主进程、一个 DP Coordinator、两个 API Server、两个 EngineCore 和两个 Worker，另有托管控制进程。每个 DP 副本在验证时使用同一套独立采集的原生 DP2 概率参考。

| 操作 | 每个 Worker 的命中次数 | 结果 |
|---|---:|---|
| 从编辑区替换 `runner.sample_tokens` | 3 | 发布到版本 1，回滚到 2 |
| 从编辑区替换 HC Triton 内核 | 1280 | 发布到版本 3，回滚到 4 |
| 在两个核心上同时调整并发上限 | 调度器观测 | 两个峰值均为 8 → 4 → 8。候选 token 有变化，试验被拒绝，原始摘要恢复，仍是版本 4 |
| 替换 HC 原生实现为 `hc512` | 1360 | 发布到版本 5，回滚到 6 |

三次代码发布均重复提交同一个请求 ID。两个核心的概率最大绝对误差均为 0。12 次有效事务完成后，服务处于 `GROUP_READY`，API、EngineCore 和 Worker 进程身份不变。

另一次相同配置下，用 `--file` 选中 V2 采样方法和 HC Triton 内核两个文件，两项一起发布。各卡分别记录 3 和 1,280 次调用。试运行与恢复共 17.55 秒，提交 9.40 秒，回滚 8.85 秒。随后把采样方法与并发上限 4 一起试验。两个引擎的并发峰值都出现 8 → 4 → 8。候选改变了输出，系统拒绝这批变更，同时恢复调度上限和采样方法，版本保持 2。

**启用插件但未发布时的开销。** 用相同启动参数依次跑原生、托管、原生，每组预热 2 轮，测量 7 轮。每轮 20 条序列，每次请求合并两条，输入 32、输出 6 个 token。三组 140 条输出摘要逐条一致。中位吞吐分别是 15.952、15.982 和 15.938 token/s。吞吐、首 token 时间 P50 和后续每 token 时间 P50 均通过预先设定的 2% 容差。两项 P95 各有一轮超出 2%，结论为 `INCONCLUSIVE`。本轮数据只能支持此负载下的吞吐判断，不能承诺零开销。

**开启专家并行。** 增加 `--enable-expert-parallel`，两个入口均报告 `ep=true`。另做一组同样的启用开销对照，三组的中位吞吐分别为 16.462、16.716、16.937 token/s，140 个输出摘要逐条相同。原生前后两次吞吐漂移约 2.88%。按轮比较的吞吐和两项 P50 均通过 2% 容差，两项 P95 仍不能确定。

同一托管实例随后先发布编辑区中的采样方法，每个 Worker 命中 3 次。保留该版本，继续发布 Triton `tile256`，每个 Worker 命中 1,360 次。两个入口都保留两条发布记录。跨过最近一次发布直接回退到初始版本时返回 `UNSUPPORTED_REVISION`。按顺序撤回 Triton 和采样方法后，两个入口均为版本 4，活动记录清空。全过程与独立原生 EP 参考的最大绝对 logprob 误差均为 0，进程身份保持不变。

用 `trial --benchmark 5` 单独测试采样观察逻辑。每轮向两个副本各发送一个请求，按两端总输出量除以整轮耗时计算吞吐。改动前、候选和恢复后的中位吞吐为 19.506、19.721、19.623 token/s，输出摘要逐副本一致。候选比两端基线平均值高 0.80%，但样本范围重叠，判定为 `INCONCLUSIVE`。`apply --require-gain` 返回 `GAIN_NOT_PROVEN`，未改变版本和事务数。这组数据衡量候选变更，不能替代启用插件本身的开销对照。

带流量的试运行先看到一条生成中的请求，待两个入口关闭后再提交新请求。一次只有一条排队请求，首 token 约等了 10.95 秒，输出与切换前及恢复后一致。另一轮有 4 条排队请求，两个入口分别记录 1 和 3 条。4 条均返回完整结果，无拒绝或过期，首 token 等待约 12.3～12.4 秒。前后两组普通并发请求的 4 条输出摘要全部发生变化，不能确认该并发下的输出等价。

独立实验可先生成一个计划，再用下面的命令运行**一次试验**。测试程序不发布候选。要求有排队容量并使用未占用的请求 ID。已有测试输出文件不会覆盖。

```bash
python -m benchmarks.managed_traffic --target dev --base-url http://127.0.0.1:8000 \
  --model "$MODEL" --plan "$PLAN_ID" --request-id queue-t1 --queued 4 --tokens 16 --output queue.json
```

### DP2、专家并行和完整解码图同时开启

在同一镜像中保留两个 API 入口和两个引擎。采用 TP1、DP2、`--enable-expert-parallel`、`FULL_DECODE_ONLY`、形状 1、2、4、8 和 `TASK_QUEUE_ENABLE=0`。先独立启动原生服务采集概率，再在托管实例上逐项验证。

| 改动 | 涉及等级 | 试运行含恢复 | 正式发布 | 回滚 |
|---|---|---:|---:|---:|
| V2 `runner.execute_model` 的等价改写 | L0 | 6.88 秒 | 3.66 秒 | 3.22 秒 |
| 两个文件的三个模型方法，共 42 个对象 | L2 | 11.24 秒 | 6.33 秒 | 5.63 秒 |
| HC Triton `tile256` | L1 和 L2 | 17.28 秒 | 6.29 秒 | 5.73 秒 |
| HC 原生 `hc512` | L3 和 L2 | 11.83 秒 | 6.18 秒 | 5.67 秒 |
| 同文件的 `execute_model` 和 `prepare_inputs` | L0 | 12.53 秒 | 6.50 秒 | 6.08 秒 |

第一项修改 Host 端的 Python 方法，每名 Worker 命中 69 次，没有重建图。新函数保留 `torch.inference_mode()`、`runtime_guard_step` 和原来的 `super()`。只有装饰器、闭包、所属模块及原方法均通过核对时才可更换方法体。用 `sites --prefix runner.` 还能查看是否存在 `prepare_inputs` 和 `_prepare_inputs_impl`。这类改动需要保持输入布局、调用顺序和运行状态兼容。

第二项在两个 Worker、四个图形状上分别捕获 42 个对象，每卡合计验证调用 504 次。两次算子更新都在每卡记录到 644 次调用。DP 引擎为同步步进可能执行额外空批，形状 1 的回放次数可以多于其他形状。验证以每个形状实际发生回放为准。前四项完成后，每卡累计重建 12 次，退役 48 个图。两入口均为版本 8，重复提交没有再次重建。

最后一项只选中一个 `model_runner.py`，自动识别两个改动的定义。两个副本在各自的验证步骤中分别命中执行入口 69 次、输入准备 12 次。发布为版本 9，重复提交重放原回执，随后先撤回输入准备，再恢复执行入口，版本变为 10。图重建累计次数维持在 12。所有五项操作前后两组 Worker 进程号均保持不变，每个副本与原生参考的概率误差为 0。

**只启用插件时的开销。** 在上述组合下，另做原生前测、托管运行、原生后测，均不发布候选。三组的中位吞吐依次为 49.843、49.055、49.037 token/s。每组 140 条序列，输出摘要逐条相同。按轮比较，吞吐损失的中位数为 0.81%。吞吐、两项 P50 和后续每 token 时间 P95 通过了 2% 容差。首 token 时间 P95 有两轮超出容差，因此总体仍为 `INCONCLUSIVE`。

**单独测入口。** 在源码目录运行以下命令可排除网络和模型耗时。对每次请求分别发送 1、32 和 128 个数据片段，入口额外耗时的中位数分别为 0.47、0.49、0.44 微秒。检查同时确认接收和发送回调原样传入，未逐片段包装。此结果只说明该环境下的 ASGI 入口开销。

```bash
python3 -B -m benchmarks.managed_admission --rounds 11 --iterations 16000 --chunks 1 32 128
```

## P/D 分离时先检查 KV 格式

在两个节点分别查询各自的托管服务。两份 JSON 可以在同一台机器上离线比较。

```bash
ascend-hotreload --target prefill kv-format --json > p.json
ascend-hotreload --target decode kv-format --json > d.json
ascend-hotreload pair --prefill p.json --decode d.json --json
```

只有显式请求 `kv-format` 才会收集 Worker 的元数据。采集不会读出 KV 张量、连接器地址和密钥。对照项包括模型结构摘要、模型和缓存类型、注意力后端、布局、逻辑块大小和 Kernel 块大小。P 节点 PCP4 与 D 节点 DP4 可以有相同的格式。拓扑数值本身不要求相等。

| 结果 | 含义 |
|---|---|
| `KV_MATCH` | 采集到了全部预期 Worker，已比较的字段相同。仍要验证实际传输和两端输出 |
| `KV_MISMATCH` | 角色相反、模型结构或数据类型存在直接冲突 |
| `KV_UNVERIFIED` | 只有配置、缺少 Worker、布局信息不全，或需要连接器确认块大小转换 |

这是只读预检。见到 `KV_MATCH` 也不能推断权重内容相同，不能单独授权跨节点热更新。

### 可选的 Mooncake 双端验证

实验路径一次修改一侧，另一侧负责配合验证。两个服务要显式互相指定对端。下面假设可访问同一私有套接字目录，两个 shell 数组分别包含原有 P、D 启动参数，包括 KV 连接器配置、模型、端口和并行参数。不要在示例中使用生产请求。

```bash
# P 端
ascend-hotreload serve --name prefill --pd-peer decode -- vllm serve "${P_ARGS[@]}"
# D 端
ascend-hotreload serve --name decode --pd-peer prefill -- vllm serve "${D_ARGS[@]}"
```

分属两台主机时，`--pd-peer` 可以填写事先安全转发到本机的对端 `control.sock` 绝对路径。只允许同一可信管理员控制的私有通道，父目录权限为 0700。该通道有完整管理权限，不要将其公开到业务网络。插件不会自动建立隧道。

1. 在待修改端执行普通的 `plan`。检查 `runtime.pair` 中的对端版本、DP 数量与格式指纹。计划会核对两边全部 Worker 的 KV 格式。
2. 试运行时两端所有 API 进程先暂停接入，再检查调度队列、等待传输的请求和延迟释放的块。每次验证用固定请求先经过 P，再由 D 接收 KV。每个 DP 副本都要被覆盖。
3. D 侧在验证期间临时观察远端接收回调，确认请求身份、实际加载量和错误状态。P、D 输出、概率摘要及远端加载量必须与基线一致。回执的 `evidence.engine.pd` 保留阶段摘要，不落盘交接地址或块 ID。
4. 存在未撤回的变更时，另一侧暂时不能发布。遇到 `RECOVERY_REQUIRED` 需核对两端状态，无法确认时重建受影响服务。套接字断开不会自动解除已建立的暂停。

已通过 P 端 PCP4、D 端 DP4 的 CPU 模拟，尚未用真实 NPU 和 Mooncake 传输验证。当前适配 `MooncakeConnectorV1` 的独立 `kv_producer` 和 `kv_consumer`、单侧本机全核心管理、格式不变的 Worker 变更及调度上限。其他连接器、多机单引擎、同时改变两侧 KV 布局仍需要适配。未开启时保留原有 P/D 启动模式，只做只读检查。

## 设计依据

分层、统一入口和验证目标来自 [vLLM RFC 73184](https://github.com/vllm-project/vllm/issues/73184)。计划层参考 [RSInfer 的依赖规划](https://github.com/open-agent-infra/RSInfer/blob/96e74decdb603de9a6fb595290f4c46247418f84/engine/core/deps/planner.py)，候选试验参考 [RedRSI-Serve](https://github.com/redai-studio/RedRSI-Serve/blob/3fe886c99e183d4bc37497876c088717d0f8f9e3/redrsi_serve/runtime/hotswap.py)。对运行中对象的定位参考 [Ascend hotswap](https://github.com/grandolantow/vllm-ascend-hotswap/blob/06c0f62bff5695b75687656b4654861ae265a229/orsi_vllm_worker.py)，入口暂停和互斥参考 [SGLang](https://github.com/sgl-project/sglang/blob/main/python/sglang/srt/managers/tokenizer_manager.py)。
