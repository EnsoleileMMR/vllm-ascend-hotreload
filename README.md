# vLLM-Ascend Hot Reload

**让 Agent 和开发者在已加载模型的推理服务中验证源码改动。** HR 是独立插件。对可在线更新的改动，它复用运行中的 Worker 和模型权重，按需替换 Python 入口、更新 Triton 或 Ascend C 算子、重捕计算图，试验结束后默认恢复基线。

**v0.2 试用分支 `dev/v0.2-test`** · 适用于隔离的 Linux 研发环境。建议先用 Strict 跑通一次，再决定是否需要 Agent 自主选择更新范围。

[快速开始](#最短路径) · [Strict 与 Agent](#严格模式与自主模式) · [图模式](#full_decode_only-试用) · [支持矩阵](#能力总览) · [真机结果与限制](#第-43-轮真机结果) · [代码入口](#代码入口)

### [三组独立 Agent 试用结果 · 2026-12-31](docs/experiments/2026-12-31/README.md)

Qwen4-35B-A3B-FP8，单卡 TP1 / DP1，FULL_DECODE_ONLY，并发 32。三个 Agent 各有 60 分钟独立优化。点击组名查看各自的优化过程、失败记录和测量数据。

| 实验组 | 完成双负载测评的候选 | 其中通过热更新验证 | 修改至结论中位耗时 | 最终方案吞吐增幅 4K / 2K | 16K / 1K |
|---|---:|---:|---:|---:|---:|
| [Native](docs/experiments/2026-12-31/groups/Native/) | 7 | — | 419.7 秒 | +10.11% | +13.37% |
| [Strict](docs/experiments/2026-12-31/groups/Strict/) | 7 | 5 | 213.8 秒 | +9.84% | +4.54% |
| [Agent](docs/experiments/2026-12-31/groups/Agent/) | 9 | 8 | 264.4 秒 | +7.14% | +11.77% |

Strict 组取得结论最快，但两项候选因规划受阻转为重启。Agent 组完成的候选最多，组合布局仍需重启，期间还发生过一次服务不可用并恢复。各组使用不同补丁，增幅相对各组自身基线。实测快照早于 #16 和 #18，尚未完成同卡交叉复测。

**读表方法**　每组前四行按相同优化方向对齐，①～④ 对应独立实现，补丁和参照版本可能不同。4K 为 4096 输入、2048 输出，16K 为 16384 输入、1024 输出。每行收益相对该行「参照」计算，不能直接相加。首页总表采用最终方案相对各组原始基线的三波测量。

耗时单位为秒。Strict 的「依赖」记录 HR 规划时间，其他两组记录自主分析时间。编程按操作区间估算，独立思考时间未知。Agent 的「热更新」取 Worker Action 回执，Strict 取受管更新事务。「改完至结论」含排队和检查，各阶段可能重叠。— 表示不适用或未记录。

#### Native｜7 个候选均通过重启验证

| 编号 | 优化内容 | 参照 | 依赖 | 编程 | 热更新 | 重启 | 测评 | 改完至结论 | 4K 收益 | 16K 收益 |
|---|---|---|---|---|---|---|---|---|---|---|
| E4 | ① QSA 元数据 Triton 融合 | E1 | 31 | 46 | — | 172.52 | 158.05 | 334.67 | +4.77% | +3.23% |
| E3 | ② MoE 路由累计计数 | E1 | 14 | 10 | — | 155.6 | 162.43 | 510.2 | -0.20% | -0.05% |
| E6 | ③ QSA 跨层元数据复用 | E5 | 18 | 23 | — | 172.49 | 153.16 | 419.73 | +1.23% | +0.83% |
| E7 | ④ PLE 历史 Token 融合 | E6 | 15 | 22 | — | 171.1 | 153.14 | 328.27 | +0.85% | -0.70% |
| E1 | PLE/GDN 块表共享 | 原版 | 35 | 17 | — | 181.16 | 162.46 | 582.49 | -0.79% | +6.85% |
| E2 | GDN 串行投影 | E1 | 12 | 16 | — | 168.68 | 162.42 | 326.97 | -0.09% | -0.55% |
| E5 | KV 页内追加快速路径 | E4 | 44 | 39 | — | 157.07 | 154.38 | 430.97 | +3.51% | +1.63% |

**讲解要点**

① E4 与 ③ E6 在两种负载下均有提升。② E3 两项略降。④ E7 仅提升了 4K 吞吐，最终恢复 E6。

**淘汰两个负收益候选花了多久？** E2 与 E3 合计重启 324.3 秒、测评 324.9 秒。从改完到取得结论，两次合计等待 837.2 秒。

#### HR Strict｜5 个热更新，2 个重启

| 编号 | 优化内容 | 参照 | 依赖 | 编程 | 热更新 | 重启 | 测评 | 改完至结论 | 4K 收益 | 16K 收益 |
|---|---|---|---|---|---|---|---|---|---|---|
| Q4 | ① QSA 元数据 Triton 融合 | 原版 | 0.208 | 43 | — | 180.69 | 165.54 | 392.07 | +3.97% | +1.98% |
| C1 | ② MoE 路由累计计数 | Q4 | 3.137 | 10 | 16.357 | — | 165.29 | 332.6 | +0.93% | -0.21% |
| A2 | ③ QSA 跨层元数据复用 | M4 | 0.992 | 16 | — | 179.25 | 160.57 | 349.19 | +2.26% | +1.22% |
| N1 | ④ PLE 历史 Token 融合 | 未测 | 0.875 | 21 | — | — | — | 规划拒绝 | — | — |
| H2 | HC Gate 分块 | C1 | 1.585 | 12 | 26.846 | — | 166.07 | 213.76 | -1.03% | -0.50% |
| M3 | 共享专家并行 | C1 | 0.964 | 9 | 18.395 | — | 163.28 | 193.84 | +0.37% | +1.33% |
| S1 | 精简贪心采样 | M3 | 1.7 | 12 | 23.083 | — | 163.5 | 196.47 | +0.21% | -0.08% |
| M4 | 扩大共享专家并行范围 | M3 | 0.926 | 16 | 19.187 | — | 162.85 | 187.41 | +1.14% | -0.31% |

**讲解要点**

① Q4 遇到模块结构变化，③ A2 无法确认完整 Worker 作用域，两者改用重启完成验证。② C1 成功热更新。④ N1 编程约 21 秒，改完约 1.31 秒后收到规划拒绝，未取得吞吐结果。表中 0.875 秒仅为规划耗时。

**共享专家并行如何绕过阻塞？** M1 遇到管理器异常，M2 因结构变化被拒，M3 改用已有执行入口后热更新成功。相对 C1，M3 的 4K 和 16K 吞吐分别提高 0.37% 和 1.33%。M4 继续扩大并行范围，16K 相对 M3 回落 0.31%。

#### HR Agent｜8 个热更新，1 个重启

| 编号 | 优化内容 | 参照 | 依赖 | 编程 | 热更新 | 重启 | 测评 | 改完至结论 | 4K 收益 | 16K 收益 |
|---|---|---|---|---|---|---|---|---|---|---|
| META | ① QSA 元数据 Triton 融合 | 原版 | 30 | 67 | 0.984 | — | 164.59 | 262.09 | +5.61% | +3.15% |
| — | ② MoE 路由累计计数 | 未单测 | — | — | — | — | — | — | — | — |
| DEDUP | ③ QSA 跨层元数据复用 | COMBO | 32 | 35 | 0.069 | — | 158.69 | 379.59 | +2.42% | +1.01% |
| NG | ④ PLE 历史 Token 融合 | DEDUP | — | 40 | 0.553 | — | 158.93 | 283.58 | -0.35% | +0.38% |
| HC1 | HC 分段计算 | 原版 | — | 27 | 0.068 | — | 171.14 | 193.92 | -3.07% | +1.50% |
| NZ | GDN 权重 NZ 布局 | 原版 | 36 | 24 | 4.141 | — | 167.14 | 175.64 | +2.66% | +0.69% |
| COMBO | NZ、索引与块表组合 | 原版 | — | — | — | 202.11 | 160.89 | 367.6 | +5.56% | +10.13% |
| MORE | 扩大 NZ 转换 | DEDUP | 18 | 21 | 3.824 | — | 159.98 | 173.35 | -1.73% | -0.13% |
| FAST | 精简索引计算 | DEDUP | 12 | 20 | 0.059 | — | 159.17 | 264.37 | -0.60% | -0.42% |
| ROPE | RoPE 计划复用 | DEDUP | 8 | 20 | 0.068 | — | 158.46 | 374.07 | +0.35% | +0.09% |

**讲解要点**

① META、③ DEDUP、④ NG 均通过 Worker Action 安装并实际命中。DEDUP 基于此前已重启的 COMBO。② MoE 路由累计计数缺少可独立归因的候选。COMBO 编程耗时未知，HC1 的 4K 测量包含首次 JIT。

**为什么撤回 NG？** 26 个真实批次的数值比对全部通过，但 4K 吞吐下降 0.35%，16K 仅提高 0.38%。该组恢复到 DEDUP。此次热更新和执行均已成功，撤回原因是两种负载的收益方向不一致。

[实际测试 Prompt](docs/experiments/2026-12-31/prompt.md) · [核对全部 72 条记录](docs/experiments/2026-12-31/attempts.csv) · [查看收益口径与限制](docs/experiments/2026-12-31/README.md#不同收益口径)

### 运行命令

| 想完成的操作 | 命令 | 结束后的状态 |
|---|---|---|
| 沿用原有参数启动 | `hr serve -- vllm serve MODEL ...` | 建立可编辑的工作区和运行基线 |
| 验证改动 | `hr try` | 默认试验后恢复，编辑文件保留 |
| 让候选继续运行 | `hr reload` | 成功时保留新版本，后续请求使用它 |
| 撤销已发布版本 | `hr rollback` | 恢复服务版本，工作区文件不变 |
| 追溯 V3 取证、恢复和优化用例 | [`hr log`](docs/light-logs.zh-CN.md) | 读取历史回执，按需记录一轮测量 |

## 最高原则 · 更新与验证分开判定

**热加载成功的判定依据，是运行时执行环境是否已按照新源码正确更新。测试负载是否覆盖修改路径，应当作为独立的执行验证结果。**

目标是与同一份源码冷启动后的执行语义一致。冷启动可以延迟导入、按需编译和按输入选择分支。热加载也应允许这些状态，前提是未来首次触发时会解析到新版，旧绑定、旧执行对象和旧图不能绕过切换。未调用的分支保持未验证，不能用另一个分支的命中替它背书。

| 回执 | 含义 |
|---|---|
| `experiment.runtime_update` | `ACCEPTED` 表示事务曾接受该代次，`UNCONFIRMED` 表示缺少接受证据。另看 `restored` 和最终状态判断当前运行版本 |
| `experiment.execution`、`unexercised` | 区分部分覆盖、未命中和观察范围。托管试验或发布只说明观察阶段 |
| `experiment.output_check` | 与基线或指定冷启动参考的样本比较。完整冷启动等价性仍需独立证明 |
| `experiment.performance` | 由测评方判断负载代表性和性能收益。外部命令正常退出不会自动证明提速 |
| `graph_replay.candidate`、`graph_replay.restored` | 内置校验期间各 Worker 的图重放次数，按捕图档位列出。缺少记录时省略。图重放不能证明指定算子命中，也不代表外部测评的流量 |

HR 负责版本切换、旧路径失效、必要的安全检查、恢复和运行证据。测评工具负责选择负载、补足覆盖、精度与性能判定。Strict 目前仍有部分路径依赖运行命中才能证明旧实现已失效，这些限制需要继续消除。

### 算子更新和图恢复如何选择

默认使用 `hr try`。Strict 在联合更新中检查同一已注册入口直接发射的同模块 Triton 核。旧入口已经持有的同组核可随修改一起重建，以便对照不同分支。多处修改保留各自的显式操作。该策略不清空全局编译缓存，也不保证能重建任意模块或原生执行器。

在 Eager 下，未改动的 Python 入口若有可核对的 JIT 绑定和唯一直接调用位置，HR 可以在分支未被选中时接受更新。所有 Worker 必须对未选中路径达成一致。已选中却未发射、旧绑定仍在执行、捕图代次错误仍会阻止更新。查看 `experiment.execution` 和 `unexercised` 判断是否需要更换测试输入。设备边界对照不计为图内命中。

以 `hr serve --policy agent -- vllm serve ...` 启动后，可以为单次内部试验独立选择以下选项。

| 操作 | 效果 |
|---|---|
| `hr try --joint` | 直接走联合解析，覆盖本次改动和可确认的实时调用方 |
| `hr try --graph-scope rebuild` | 计划需要重捕时放弃保留基线图，恢复时再次捕图。Eager 不因此开启图模式 |
| `hr try --joint --graph-scope rebuild --benchmark 0` | 两项组合，只验证切换与恢复，跳过性能测量 |

默认 `--graph-scope auto` 会在所有 Worker 都满足条件时保留基线图。简版回执的 `update_scope` 展示计划采用的算子策略及图路线，最终是否成功仍以事务状态为准。图恢复选项仅供内部 `hr try` 使用，不能与外部测评命令组合。

**改完源码，用一次 `hr try` 检查新版有没有执行、结果是否正确、性能是否改善，以及服务能否恢复。**

这是面向 Agent 和推理优化开发者的 vLLM / vLLM-Ascend 热加载工具。它把同一次优化涉及的 Python 调用方、Triton 内核、Ascend C 扩展和 ACLGraph 放进同一个更新计划，尽量复用已加载的模型和设备资源。

> 当前面向隔离的 Linux 研发服务。候选代码在推理进程内执行，只使用可信源码和制品。更新期间会暂停接单。需要先用 `hr serve` 启动服务。

## 最短路径

先确认原生 vLLM、vLLM-Ascend 与模型可正常运行。已有本分支源码可跳过前两行。将 `MODEL ...` 换成原来的模型及启动参数。

```bash
git clone --branch dev/v0.2-test --single-branch https://github.com/EnsoleileMMR/vllm-ascend-hotreload.git
cd vllm-ascend-hotreload
python -m pip install -e . --no-deps --no-build-isolation
hr serve -- vllm serve MODEL ...
# 在相同环境的另一终端执行 hr，修改返回的 workspace 中的源码
hr
hr try
```

`hr try` 默认试跑后恢复。先看 `code`、`baseline_restored` 和 `experiment.execution`。若为 `partial`，先补覆盖再判断整体收益。决定保留当前编辑时用 `hr reload`，仅保留已验证的那一版可执行回执中的 `apply` 数组。用 `hr rollback` 撤销发布，编辑区不变。

已有独立测评工具时，`hr try -- python evaluate.py` 在候选生效后测评，随后恢复。`hr try --keep-on-success -- python evaluate.py` 仅在脚本退出码为 0 时保留。非零退出或超时会尝试恢复。脚本自行判断精度与收益，确认状态看 `evaluation.phase` 和 `code`。遇到 `RECOVERY_REQUIRED` 应停止试跑，先执行 `hr` 和回执中的 `receipt` 查询恢复状态。

## FULL_DECODE_ONLY 试用

保留原有启动参数和捕图档位。例如，已使用 V2 的单卡实验服务可以在原命令后加上 `--compilation-config '{"mode":0,"cudagraph_mode":"FULL_DECODE_ONLY","cudagraph_capture_sizes":[1,2,4,8]}'`。已有编译配置时合并字段，避免重复传参。服务的最大并发数应覆盖测试档位。

1. 修改工作区后执行 `hr try --benchmark 0 --full`。查看 `graph_replay` 下每个 Worker 的档位。对照 `evidence` 内的 `workers[].graph`、`recordings` 和 `active.stats.joint` 核对捕获代次和实际发射。Prefill 需另查图外执行证据。
2. 检查 `baseline_restored`。内部试验若保留基线图，候选阶段的 `retained_baseline` 应与恢复阶段的 `restored_baseline` 一致。Agent 可用 `hr try --joint --graph-scope rebuild --benchmark 0` 对照整组重捕。单独执行 `hr rollback` 时检查 `ROLLED_BACK` 及恢复档位。
3. 外部测评用 `hr try --full -- python evaluate.py`。这条路线先临时发布再回滚，测评方单独记录自身请求和输出。核对 `evaluation.exit_code`、`evaluation.phase` 与恢复证据。测评进程退出非零仍可能已成功恢复。禁止把测评失败直接计入热加载失败。

## 严格模式与自主模式

同一个安装包，启动时二选一。省略开关默认使用 `strict`。执行 `hr` 查看每个服务的 `policy` 和 `session`。客户端不能通过本次请求把严格服务切成自主模式。

```bash
hr serve --policy strict -- vllm serve MODEL
hr serve --policy agent  -- vllm serve MODEL
```

两种模式共享同一套安装、捕图、校验和恢复机制。Strict 在直接查找没有定位完整入口时，可使用同一份冻结源码尝试联合解析。若仍无可验证的方案，返回 `PLAN_UNRESOLVED`。Agent 模式下此时返回 `AGENT_DECISION_REQUIRED`，保留原始规划结果。用 `--full` 检查实际发现的进程、绑定、原始错误和回执。查找没有结果不能证明框架不支持更新。HR 不自动重启。

| Agent 的选择 | 示例 |
|---|---|
| 只查看自动计划 | `hr reload --dry-run --full` |
| 对照补充分支的数值差异，结束后必须恢复 | `hr try --compare-only --full` |
| 指定单个已匹配入口 | `hr try --file vllm_ascend/model.py --site SITE` |
| 选择多个文件的全部匹配模型入口 | `hr try --file a.py --file b.py --all-matches` |
| 跳过源码推断，直接提交运行时变更 | `hr reload --runtime-spec change.json` |
| 自行决定更新方法和范围 | `hr reload --agent-action update -- python my_update.py` |
| 在已运行的 Worker 内自行操作任意对象，无需指定入口 | `hr reload --worker-action action.py` |
| 自行决定重启哪些组件 | `hr reload --agent-action restart -- python my_restart.py` |

文件名、入口及脚本均为示例。`--file` 复用已有的定向更新能力，支持 1～8 个已跟踪 Python 文件。`--all-matches` 用于模型 forward。`--runtime-spec` 接收执行器原生 JSON（例如已有站点的 kind、site、variant）。这些路线仍由运行时核验并执行。多服务时用 `--target NAME` 指定目标，可用 `--session ID --expected-revision N` 核对当前版本。

**仅比较的试验**适用于单个本地引擎组、完整工作树、以运行基线作参照的 Worker 定义更新。它允许补充分支的 A 与 B 输出不同，仍要求主校验通过，安装探针和拆除探针后的 B 一致，恢复后的 A 与原始 A 一致。试验期间保持请求隔离。可与 `--joint` 和 `--graph-scope rebuild` 组合，不接受性能测量、外部测评命令或自定义负载，不产生可发布的 trial_id。如果没有补充分支，仍只做普通主校验和恢复。

例如回执中 `runtime_update=ACCEPTED`、`output_check=MISMATCH`、`restoration=CONFIRMED` 可以同时成立。它们分别表示候选已通过安装和执行环境检查、样本输出存在差异、基线已恢复。差异是否可接受由测评方判定。若最外层状态为 `RECOVERY_REQUIRED`，请以该状态为准，不要将内层进程曾经返回的成功当作恢复证明。

**外部操作由 Agent 自己负责。** `--agent-action` 在 CLI 本机以调用者权限执行 `--` 后的命令。Agent 提供自己的部署脚本，通过 `json.loads(os.environ["HR_CONTEXT"])` 读取 target、session、revision、workspace、native_pid、action。脚本自行安排排空请求、应用工作区源码、重启、验证和恢复。HR 只在启动脚本前检查目标，不持有事务锁，不自动重试或回滚。命令输出转到 stderr，stdout 的 JSON 返回退出状态。`EXTERNAL_EXITED` 仅说明命令退出码为 0，`verified=false`。应另行确认服务就绪和新实现命中，独立统计外部更新与重启耗时。

| 我想做什么 | 从这里开始 |
|---|---|
| 跑通一次优化 | [四个核心操作](#四个核心操作) → [先跑通一轮](#先跑通一轮) → [判断试验结果](#agent-如何判断试验结果) |
| 确认改动能否热加载 | [能力总览](#能力总览) · [L0 Python](#l0-python) · [L1 Triton](#l1-triton) · [L2 ACLGraph](#l2-aclgraph) · [L3 Ascend C](#l3-ascend-c) |
| 参与开发 | [设计理念](#设计理念) → [架构演进](#架构演进) → [当前在建能力](#当前在建能力) → [共建指南](#共建指南) |
| 验证或回退 | [Verifier 使用与故障处理](docs/VERIFIER.zh-CN.md) · [A5 验收配置](benchmarks/acceptance/a5.json) |
| 核对证据 | [联合实测](#联合实测) · [代码入口](#代码入口) · [本地复核](#本地复核) |
| 一次替换整层算子 | [从 60 个算子融合到 5 个](docs/LAYER-REPLACEMENT.zh-CN.md) · [设备程序与资源预算](docs/DEVICE-PROGRAMS.zh-CN.md) · [图恢复和实测边界](docs/RUNTIME-RELOAD.zh-CN.md) |

### Agent 自主控制 Worker（本地试用）

启动时仍然二选一。Strict 默认不接受脚本。用 `hr serve --policy agent -- vllm serve MODEL` 启动可信实验环境后，可自行选择以下工具。

| 目标 | 命令 | 恢复责任 |
| --- | --- | --- |
| 自动规划、更新、验证 | `hr try` | HR |
| 替换一个已知入口 | `hr try --worker-hook candidate.py --site model.forward` | HR 恢复绑定和图 |
| 直接操作 Worker，自行决定范围和重捕策略 | `hr reload --worker-action action.py` | Agent 编写恢复脚本 |
| 在 CLI 所在机器执行部署命令或重启 | `hr reload --agent-action restart -- python restart.py` | Agent |

**权限与范围**　仅对可信脚本使用自主模式。脚本以 Worker 权限运行，无沙箱。所有 Worker 需要共享当前私有会话目录。只冻结指定脚本，外部导入和工作区其他文件不随脚本更新。自主操作适用于能统一排空请求的独立服务，尚不协调 P/D 对端。跨服务操作由 Agent 用外部部署工具协调。

`--worker-action` 不经过 Diff、Resolver、受管入口匹配、数值校验或自动回滚。HR 排空请求、同步设备，向每个 Worker 分发同一脚本的指纹，收齐回执后恢复接收请求。每个进程调用一次 `run(worker, tools)`。先用下面的 `action.py` 观察环境。

```python
def run(worker, tools):
    model = tools.runner.get_model()
    return {"rank": worker.rank, "model_type": type(model).__name__,
            "known_sites": len(tools.sites), "state_keys": list(tools.state)}
```

```bash
hr reload --worker-action action.py --request-id inspect-001
```

脚本可从 `worker` 或 `tools.runner` 自行定位对象，不要求对象存在于 `tools.sites`。用 `tools.snapshot()` 查看当前状态，`tools.programs` 访问受管程序登记表。用每个 Worker 私有的 `tools.state` 保存原引用，后续脚本可读取、恢复并清理它们。该字典随进程退出丢失。影响图内执行时由脚本决定是否调用 `tools.graphs.recapture()`。涉及集合通信或重捕时，所有参与 Rank 必须保持操作顺序一致。

- 返回每个 Rank 的 JSON 结果，单份最多 16 KiB。查看 `evidence.ranks`，包括可能的 `result_error`。`WORKER_ACTION_RETURNED` 只表示调用已返回，`verified=false`。自行验证执行命中、数值和性能。
- 每次新操作使用新请求 ID。同 ID 重试可返回历史回执，`replayed=true` 不代表重新执行。操作完成后 `agent_generation` 递增，已缓存的计划和此前的试验发布凭证失效。受管发布版本号不变。`hr rollback` 不会撤销自主操作。恢复受管工作前先由脚本还原自定义状态。
- 脚本抛异常或部分 Rank 状态不明时，可能隔离服务并返回 `RECOVERY_REQUIRED`。先核对回执和服务状态，再通过外部操作恢复或重启。HR 不会自行重启。

**与 V3 共用部署时**　`hr inspect` 可在服务就绪时查询两种模式。首次 V3 安装后，当前会话只允许 V3 写入。反过来，`--worker-action` 可以改变运行对象却不改变受管版本号，因此执行后需要新会话才能开始 V3 实验。跨协议写入返回 `INCOMPATIBLE_HISTORY`，不会执行脚本或消耗 V3 回退点。只需查看对象时请优先使用 `hr inspect`。

### Agent 自选 Worker 入口（本地试用）

启动策略仍然只有 Strict 和 Agent。先执行 `hr inspect --prefix model. --resources` 查询实际可用的入口及各 Worker 的图、内存和受管程序快照。用 `--after` 传入上一页的 `next_after`。这一步不会运行候选代码。自动规划遇到阻塞时，Agent 可以直接为一个已发现的入口编写候选实现，无需修改 HR 或提供完整的上游依赖链。

以单独的 `candidate.py` 为例，下面的透传函数用于检查调用链。

```python
def build(worker, owner, original):
    # original 已绑定到原实例，调用时无需重复传 self。
    def forward(*args, **kwargs):
        return original(*args, **kwargs)
    return forward
```

```bash
hr inspect --prefix model.forward --resources
hr reload --worker-hook candidate.py --site model.forward --dry-run
hr try --worker-hook candidate.py --site model.forward --benchmark 0 --full
# 如需保留，另行发布。完成后可用 hr rollback 撤销最近一次发布。
hr reload --worker-hook candidate.py --site model.forward
hr rollback
```

- 仅在可信的本地隔离环境使用 `hr serve --policy agent`。脚本以 Worker 权限运行，没有沙箱。所有 Worker 需要能读取同一私有会话目录。只冻结指定脚本与入口，脚本导入的其他文件、工作树里的改动不会自动打包或热更新。
- `--dry-run` 检查入口和脚本指纹，不调用 `build`。执行时各 Worker 在准备阶段调用工厂。返回值必须是匹配原调用协议的可调用对象。HR 沿用入口绑定、图重捕、命中校验和事务恢复。回放某个入口只证明该入口被调用，具体内核仍需另行验证。
- 只创建候选私有状态。HR 恢复所选方法绑定和对应图，无法撤销脚本任意写入的权重、缓存、全局状态或外部副作用。需要自行控制整个更新过程时使用 `--agent-action`，这是独立的本地进程，恢复由脚本负责。

## 设计理念

**追求两种极致效率。** 对开发者，缩短从发现真实问题到交付可用能力的时间。对使用者，提高每个 NPU 小时内能完成的有效实验数。一次有效实验应当能解释结论，也能确认服务最终运行的是哪个版本。

### 研发效率 · 先交付最小可用能力

从第一性原理出发，借鉴马斯克的五步工作法。下面以两个 Triton 内核的融合为例。

| 步骤 | 团队怎么做 |
|---|---|
| 1. 质疑需求 | 先确定要验证的假设。融合后能否省掉一次中间张量写回，且保持输出一致？ |
| 2. 删除冗余 | 从流程中去掉手选 Rank、手填更新层级、逐模型登记相同调用链等重复工作 |
| 3. 简化架构 | Diff 冻结完整修改，Resolver 找出受影响的对象，Executor 负责切换和恢复，Verifier 判断执行证据与输出是否满足要求 |
| 4. 快速迭代 | 先用一个真实负载跑通融合与回滚，再用拆分、跨文件和图内场景检验复用范围 |
| 5. 自动化 | 将稳定的步骤转成回归测试，从历史 PR、失败回执和 Agent 实验中选择下一个缺口 |

### 使用效率 · 让引擎承担复杂性

**Agent First、极简接口、自动决策。** Agent 提供完整修改，按测评需要补充负载和精度参考。引擎负责查找依赖、选择路线、执行更新并返回结构化证据。热加载可以独立调用，自动实验复用同一套更新机制。

我们分别测量更新耗时、暂停接单时间、整轮实验耗时和资源增长。无改动时避免逐 token 扫描和常驻验证探针。原生启动与启用插件后的性能一致性是验收目标，需要在相同部署和负载下实测。

### 四个核心操作

| 命令 | 目的 | 执行后的版本 |
|---|---|---|
| `hr serve -- vllm serve ...` | 保留原生参数，启动托管服务 | 启动版本 |
| `hr try` | 试跑修改、验证命中与输出，再自动恢复。默认不做性能采样 | 成功时回到试跑前版本 |
| `hr reload` | 验证并发布当前修改，或用 `--trial ID` 保留已验证候选 | 成功时运行新版 |
| `hr rollback` | 撤销一次运行时发布，保留磁盘源码 | 成功时回到上一版 |

查看计划用 `hr reload --dry-run`。检查当前版本用 `hr verify --target dev`，会短暂暂停接单。只查结果用 `hr verify --target dev --last`，不中断推理。`--full` 可以展开证据，详见[主动验证](docs/VERIFIER.zh-CN.md#检查当前内存版本)。完整原则见[产品设计与验收指标](docs/PRINCIPLES.zh-CN.md)。

## 架构演进

| 阶段 | 遇到的问题 | 做出的调整 |
|---|---|---|
| ① 引擎内原型 | 引擎退出时，进程内控制入口与临时状态一起消失 | 将控制进程独立出来，管理会话、计划和回执。重新启动的进程仍需确认身份与基线 |
| ② 统一更新流程 | 一次优化同时改动多个文件和进程，逐项发布会出现不兼容的中间状态 | 按完整快照生成一份计划，统一准备、切换、验证和回滚 |
| ③ 当前架构 | 预登记模块名、内核名和调用点容易随框架版本变化而失效 | 按需查询运行中的对象和调用链，按资源生命周期决定复用或重建。部分已知站点仍使用显式适配器 |

```mermaid
flowchart TB
    U["Agent / 开发者"] --> CLI["hr CLI"]
    subgraph HR["Hot Reload Engine"]
        direction TB
        D["Diff · 冻结源码、配置、制品"] --> R["Resolver · 分析依赖与影响范围"]
        R --> E["Executor · 切换、验证、恢复"]
    end
    CLI --> D
    E --> A["API Server"]
    E --> C["EngineCore / Scheduler"]
    E --> W["Worker / NPU"]
    classDef entry fill:#eaf2ff,stroke:#4276bb,color:#163459
    classDef core fill:#f0e5ff,stroke:#8652c6,color:#45256b
    classDef process fill:#e5f7ee,stroke:#259665,color:#134e38
    class U,CLI entry
    class D,R,E core
    class A,C,W process
```

图中箭头表示控制关系。业务请求仍走 vLLM 原有服务端口。**修改范围、暂停范围和验证范围可以不同。** 例如只修改 Worker 算子时，API 和 EngineCore 仍可能参与排空请求和端到端验证。

当前版本遵循三条执行原则。

- **按需发现。** 用源码语法树定位变更，再向运行中的进程查询实际对象、导入别名和调用者。缓存有上限的依赖线索，切换前重新核对身份。
- **少量生命周期登记。** 识别初始化、推理步骤、捕图等关键边界。明确每项资源由谁持有、何时失效、何时可以回收。摘要用于核对版本，恢复还需要旧引用、状态备份或重建路径。
- **严格验证。** 暂停接单并排空请求，所有参与者准备完成后再切换。用临时探针确认新版命中，移除探针后复测。无法确认恢复时保持隔离。

### 当前在建能力

| 优先解决的问题 | 已有基础 | 还缺哪一步 | 验收用例 |
|---|---|---|---|
| 多图依赖 | 分辨管理器、编译分段和实际回放，核对已知算子的捕图路径 | 扩大独立图所有者的实机覆盖 | 主模型独占函数无需 Draft 命中，共享函数遗漏任一侧必须被发现 |
| Triton 最后几类阻塞 | 共享辅助函数可联动重建 | 追踪平台覆盖表、启动期赋值和缓存执行器 | 更改已注册内核后，新入口实际执行，旧入口退出，撤销后恢复 |
| 连续优化的资源管理 | [设备程序与图生命周期](docs/DEVICE-PROGRAMS.zh-CN.md)已接入试用、发布和撤销 | 定位连续重捕时主机与设备内存变化的来源 | 分开测量更换设备程序和只重捕图的开销 |
| 初始化状态与原生构建 | 可恢复特定 CPU 缓冲区，按启动时登记的配方构建原生扩展 | 补充真实算子包和状态迁移用例 | 验证新旧状态一致，构建或切换失败时旧版仍可用 |

这些是共建目标。当前可用范围见[逐项状态](#能力总览)，设计取舍及历史提交见[架构演进记录](docs/EVOLUTION.zh-CN.md)，任务验收见[研发计划](docs/ROADMAP.zh-CN.md)。

## 先跑通一轮

**终端一 · 启动服务**　在已有 vLLM、vLLM-Ascend 和匹配依赖的推理环境中，从本仓库根目录安装。把 `--` 后面的部分换成你原来的启动命令，保留并行、编译和图模式等参数。示例使用 Bash，`MODEL` 指向已有模型，`NATIVE_ARGS` 为原启动参数数组。

```bash
python -m pip install -e . --no-deps --no-build-isolation
hr serve --name dev --workspace "$HOME/hr-edits" -- vllm serve "$MODEL" "${NATIVE_ARGS[@]}"
```

**终端二 · 编辑和试跑**　在同一环境执行 `hr` 查看服务。首次使用不存在的编辑目录时，工具会把已安装的两个包的 Python 源码复制进去，建立 Git 基线。修改该目录内的文件，例如[用一个 Triton 内核替换两次填充](docs/JOINT.zh-CN.md)，保存即可。实验期间保持编辑区的 Git HEAD 不变。

```bash
hr
hr reload --target dev --dry-run
hr try --target dev --request-id exp-01
```

`--dry-run` 只生成计划，可以跳过。`TRIAL_RESTORED` 表示试跑通过且已恢复。关注 `verification`、`coverage` 和 `canary_match`。默认 LIGHT 使用短样本，严格比较生成 Token。只有显式评测才会返回 `performance.verdict`。`hr try --full` 输出完整回执，验证等级由服务端配置。

```bash
# 决定保留这次通过验证的修改时执行
hr reload --target dev --trial exp-01

# 以后需要撤销此次发布时执行
hr rollback --target dev
```

只有一个本地服务时可省略 `--target dev`。直接运行 `hr reload` 会验证并发布当前差异。回滚只改变运行中的版本，编辑区的代码仍保留。[第一次使用、结果判断和失败处理](docs/USAGE.zh-CN.md)

### Agent 如何判断试验结果

默认返回单行 JSON。下面节选自一次启用性能测量的双卡惩罚采样器试验。两个 Worker 都执行了候选代码，精度对照通过，服务已恢复。性能证据不足，不能据此宣布提速。

```json
{
  "code": "TRIAL_RESTORED",
  "levels": ["L0", "L1"],
  "coverage": {"calls": 8, "workers": 2, "hit_workers": 2},
  "canary_match": true,
  "baseline_restored": true,
  "performance": {"verdict": "INCONCLUSIVE"}
}
```

| 读到的信号 | 下一步 |
|---|---|
| `PLANNED` | 核对变化、参与者和重捕要求。此时尚未执行候选 |
| `TRIAL_RESTORED` | 先核对各进程命中、精度依据和恢复状态，再看性能。没有基准数据、`INCONCLUSIVE` 或 `REGRESSION` 都不能作为提速证据 |
| `workload_coverage=PARTIAL` 且有 `unexercised` | 新版调用方已执行，列出的新增 Triton 调用点在验证期间没有被选中。可以确认本次切换和已执行路径，无法据此判断这些分支的正确性或性能 |
| `operator_only` | 列出的入口只在 Worker 直接调用中验证，无法据此认定服务请求命中了这些入口 |
| `attempts`、`retries` | 检查前次是否完整恢复，以及下一次覆盖了哪些新输入。成功的试验主动恢复不计入失败 |
| `NATIVE_BUILD_FAILED` | 核对启动时登记的构建脚本、源文件和编译日志，旧实现仍在服务 |
| `REJECTED` + `NOT_HIT` | 先核对恢复状态、旧路径调用和程序身份。若只是覆盖不足，再换用[针对性负载](docs/WORKLOAD.zh-CN.md)和新请求 ID |
| `REJECTED` + `DISPATCH_MISMATCH` | 调用点选择与设备发射矛盾，或各 Worker 的未选分支不同。检查逐卡的绑定和分发逻辑 |
| `REJECTED` + `ACCURACY_FAILED` | 检查 token、分数和 logits 差异。预期数值发生变化时，准备[独立启动新版的对照](docs/RESTART_EQUIVALENCE.zh-CN.md) |
| `PLAN_UNRESOLVED` / `AGENT_DECISION_REQUIRED` | 读取 `blockers` 和原始诊断，保留整份修改。自动解析尚未建立可执行方案 |
| `COLD_START_REQUIRED` | 检查具体配置或冷启动参考的前置条件，工具不会擅自重启 |
| `BUSY`、`IN_PROGRESS` 或应答丢失 | 先查原请求回执。重试同一写操作时保留会话、请求 ID 和原参数 |
| `STALE_SESSION` 或 `STALE_REVISION` | 重新运行 `hr`，基于当前服务版本重新规划 |
| `RECOVERY_REQUIRED` | 停止写入，保留现场并核对各进程状态，不能假定已恢复 |

程序接入时优先使用回执中的 `apply`、`undo`、`receipt` 参数数组。使用 `--full` 查看分进程证据，完整回执的字段层次与简洁 JSON 不同。Agent 失败时的 `runtime_context` 来自操作前，完整环境信息见 `--full`。试验正常恢复且无预算告警时，简洁输出的 `resource_delta` 省略零值，描述激活阶段的增量，候选程序退役请看 `device_programs.retired`。把负载和回执保存在编辑区之外。[命令与重试说明](docs/USAGE.zh-CN.md)

## 能力总览

**🟢 支持** 表示已实现所列场景。**🟡 有条件** 表示需满足特定条件、属于实验路径或尚缺实机验证。**🔴 不支持** 表示当前没有通用在线更新路径。颜色按功能逐项标注，具体部署以 `hr reload --dry-run` 和实际验证结果为准。

下表统计 L0–L3 的 **72 个功能项**。数字表示条目数，不能用于推算某个模型的更新成功率。点击层级可查看每项限制、调用链和验收方法。

| 层级 | 🟢 支持 | 🟡 有条件或实验性 | 🔴 不支持 |
|---|---|---|---|
| [L0 Python](#l0-python) | **11** 函数体更新、已知引用重绑 | **6** 签名联动、状态恢复 | **2** 通用实例迁移 |
| [L1 Triton](#l1-triton) | **9** 增删、融合、拆分、联动重建 | **9** 注册表、预热缓存、调优 | **0** |
| [L2 ACLGraph](#l2-aclgraph) | **5** Eager、特定完整解码图重捕 | **12** 分段图、旧图保留、AOT 重编译等 | **1** 任意局部重捕 |
| [L3 Ascend C](#l3-ascend-c) | **6** 可信扩展加载、ABI 校验 | **8** 源码构建、跨实现替换等 | **3** 动态卸载、全局注册重建等 |

一次修改可以跨层。例如把 Python 调用的 Triton 算子替换为 Ascend C，需要同时检查 L0 的调用方、L1 的旧内核引用和 L3 的新制品。若旧实现已录进设备图，还要联动 L2。

### L0 Python

优先保留原函数身份，让已有实例和已保存的方法引用继续生效。需要替换对象时，[运行时发现](vllm_ascend_hotreload/live/discovery.py)、[可逆绑定](vllm_ascend_hotreload/live/bindings.py)和[轻量依赖索引](vllm_ascend_hotreload/live/dependencies.py)共同定位引用并保存恢复所需的旧值。搜索范围有上限，进程内不常驻完整对象关系图。

| 功能（19 项） | 状态 | 适用范围与限制 |
|---|---|---|
| 修改普通函数体 | 🟢 支持 | 同步函数体，保留原函数身份 |
| 修改实例方法 | 🟢 支持 | 可定位到现有实例及实际方法的调用 |
| 修改 `staticmethod` | 🟢 支持 | 保留静态方法声明，更新函数体 |
| 修改 `classmethod` | 🟢 支持 | 保留类绑定，覆盖类和实例上的已缓存调用 |
| 新增、删除辅助函数 | 🟢 支持 | 调用方同步修改，旧引用可追踪并撤销 |
| 新增、删除类方法 | 🟡 有条件 | 同一已加载类内增删可追踪的辅助方法 |
| 修改函数签名及调用方 | 🟡 有条件 | 辅助函数、同类私有方法与全部直接位置参数调用方一起改 |
| 修改跨文件 `import` | 🟢 支持 | 更新可解析的顶层导入和已知别名 |
| 新增 Python 辅助模块 | 🟢 支持 | 新增父包已加载、无未知初始化副作用的叶子模块 |
| 修改运行时全局常量 | 🟡 有条件 | 修改可追踪的布尔、整数、有限浮点常量 |
| 已有装饰器下的函数更新 | 🟡 有条件 | 保留已识别的 `no_grad`、`inference_mode`、`input_guard` 等包装，更新内部函数体。增删或重排包装器不在此范围 |
| 修改 `CustomOp` 实现 | 🟡 有条件 | 注册和签名不变且可核实的独立算子实现 |
| 已有实例缓存的函数引用 | 🟢 支持 | 原地更新同一函数，或重绑可定位的实例字段 |
| 字典、列表、元组保存的引用 | 🟢 支持 | 重绑可达的容器值，必要时替换父对象中的元组 |
| 闭包、默认参数、`partial` 引用 | 🟢 支持 | 重绑可发现的闭包单元、默认参数和偏函数参数 |
| Scheduler 与 Worker 联合修改 | 🟢 支持 | 同一轮更新可独立确认归属的调度器与 Worker 入口 |
| 连续多轮不同源码修改 | 🟡 有条件 | 兼容前一版本的连续修改，默认可退回直接父版 |
| 修改构造函数并迁移已有实例 | 🔴 不支持 | 已有实例不会自动重跑 `__init__`，新增字段或缓存需要单独迁移 |
| 任意复杂类结构重建 | 🔴 不支持 | 继承关系或对象布局改变时，无法在线重建全部存量实例 |

#### Python 的调用链与影响范围

一条典型请求经过下列进程。箭头表示逻辑调用或消息传递，API、EngineCore 和 Worker 各自持有 Python 对象。要分别检查每个进程中的实际绑定。

```text
API Server    输入处理 process_inputs
    ↓
EngineCore    Scheduler.schedule → 构造调度结果
    ↓
Worker        Model Runner.execute_model
              ├─ 输入准备、缓存与元数据处理
              ├─ 模型前向 → Python / CustomOp → Triton 或原生算子
              └─ 采样及结果处理（具体位置取决于执行模式）
    ↓
EngineCore    消费执行结果，更新请求状态
    ↓
API Server    输出处理 process_outputs → 返回结果
```

| 改动位置 | 需要追查的影响范围 | 处理与验收要点 |
|---|---|---|
| 模块函数或方法体 | 已加载模块、导入别名、已有实例、继承与 `super()` 调用、提前保存的绑定方法 | 确认当前对象和代码与基线一致。兼容时替换 `__code__` 并保留函数身份，回滚恢复旧代码 |
| 新增、删除、换名、修改签名或装饰器 | 调用方、模块或类命名空间、包装函数、闭包、默认参数、容器和回调 | 整组更新定义与引用，删除前验证无残留消费者。动态分发、重复注册或无法还原的装饰器可能阻塞 |
| 初始化、全局常量、持久字段 | 模块导入、`__init__`、`init_device`、`load_model` 已生成的缓存、缓冲区和派生值 | 区分每次调用重新读取的值和初始化时已复制的状态。已有实例缺少新字段时需迁移或重建。只有已核验的特定 CPU 镜像支持备份恢复 |
| 模型前向或独立 CustomOp | 实际调度实现、注册签名、编译内联、设备图 | 注册边界保持兼容时检查是否联动 L2。已内联的普通函数需要解决编译产物失效，否则阻止发布 |
| 跨进程逻辑 | 每个 EngineCore、相关 Worker、DP 副本和 API 入口 | 核对修改集、暂停范围和验证范围。检查各角色命中与恢复结果。[单 API 适配器](vllm_ascend_hotreload/live/host.py)目前只覆盖四个输入输出处理入口 |

**如何判断路径**　[调用链分析](vllm_ascend_hotreload/live/reachability.py)结合源码、已加载的类、继承关系和对象字段，从初始化、`forward`、`capture_model`、`execute_model`、`sample_tokens` 等入口追踪依赖。同一函数可能同时被图内外调用。仅凭方法名或文件路径无法确认真实命中。托管 Worker 还会核对[初始化和捕图期间的实际调用](docs/RESTART_EQUIVALENCE.zh-CN.md#worker-初始化和捕图依据)。若旧结果可能已被对象或设备图使用，仅替换后续调用的 Python 函数可能不够。

**整层修改**　[联合规划](vllm_ascend_hotreload/managed/changes.py)按可恢复的执行路径组织修改。多个文件中的调用、导入、辅助函数、算子和相关图可一次切换，融合和拆分都无需逐个配对。自动解析允许一个签名包内出现上百项变更。[跨文件 60→5 及反向拆分](docs/LAYER-REPLACEMENT.zh-CN.md)已通过 CPU 仿真。

**当前限制**　自动定义更新支持 1～128 个实际接收位置，路径合计不超过 8 KiB，签名 Python 包上限 256 KiB。默认只保留直接父版，显式设置 `ASCEND_HOTRELOAD_HISTORY=multi` 才启用最多 16 层的历史，后续版本须覆盖前一版目标并保持绑定兼容，必要时先回滚。若在 `__init__` 中新增缓存，已有实例不会自动获得该缓存，单独切换 `execute_model` 可能无法安全执行。

**验收示例**　修改 Scheduler 和 Worker 时，分别检查目标 EngineCore 和 Worker 的命中情况。用切换前已经创建的实例或回调执行同一输入，确认试跑时命中新代码、撤销后恢复旧行为。若函数写入持久字段，还需单独核对字段值。恢复函数引用不会自动撤销已发生的写入。

### L1 Triton

**设备程序回收**　在已核验的 Triton-Ascend 后端上，跟踪新建私有 JIT 的首次加载和延迟特化。分别登记批量内核的两个执行变体，核对真实分发和图内命中。退役时只清理版本私有的特化缓存，等图、编译对象和回滚依赖全部解除后再通过 CANN 卸载。其他后端继续由框架管理，见[回收条件与回执](docs/DEVICE-PROGRAMS.zh-CN.md)。

共享 JIT 辅助函数改变后，引用它的多个内核可能都需要重建。即使调用方文件没有变化，规划器也会尝试将其纳入本轮验证。

| 功能（18 项） | 状态 | 适用范围与限制 |
|---|---|---|
| 修改 Kernel 计算逻辑 | 🟢 支持 | 重建能定位到实际发射点的 JIT 内核 |
| 修改 Grid、`BLOCK_SIZE` | 🟢 支持 | 可解析的启动网格、分块参数及关联常量 |
| 修改 `num_warps`、`num_stages` | 🟡 有条件 | 可解析 `triton.Config` 标量。实际采用的配置需在目标后端验证 |
| 修改 `constexpr` 和参数签名 | 🟡 有条件 | 一起更新已识别的内核参数和调用方 |
| `do_not_specialize` | 🟢 支持 | 按参数名列表或元组声明 |
| `do_not_specialize_on_alignment` | 🟢 支持 | 按参数名列表或元组声明 |
| `triton.autotune` | 🟡 有条件 | 可解析 `configs` 和 `key` 及受限列表推导式。自定义回调和跨设备重新选优需另行核验 |
| `triton.heuristics` | 🟡 有条件 | 解析受限 lambda，可用 `min`、`max`、`cdiv` 等 |
| 新增、删除算子 | 🟢 支持 | 与启动函数、导入和可追踪引用联合增删 |
| 多算子融合 | 🟢 支持 | 开发者提供融合实现并切换调用方，已有图外实测。引擎不生成融合代码 |
| 算子拆分 | 🟢 支持 | 单个内核拆成多次可验证发射，已有图外实测 |
| 公共 JIT Helper 联动重建 | 🟢 支持 | 沿可解析的内联链重建多个上层内核 |
| 跨文件 Kernel 依赖 | 🟢 支持 | 追踪已加载模块的导入、别名和未修改的调用方 |
| Kernel 注册表 | 🟡 有条件 | 可更新已识别表项。平台覆盖注册和启动期赋值仍有缺口 |
| JIT Warmup 对象 | 🟡 有条件 | 刷新可定位的 `kernel` 引用、参数顺序与已知缓存。绕过探针的执行器缺少发射证据 |
| 编译缓存联动失效 | 🟡 有条件 | 隔离新旧特化及已识别的预热缓存，回滚恢复旧绑定 |
| Triton 与 Ascend C 相互替换 | 🟡 有条件 | 需准备兼容入口及可信制品，双向切换见 [L3](#l3-ascend-c) |
| 图内 Triton 更新 | 🟡 有条件 | 可验证的完整解码图中重建内核并联动 L2 |

#### Triton 的调用链与影响范围

对同时走 PyTorch Dispatcher 和 Python 直接导入的算子，沿用 `hr try` 即可。未开启编译内联时，引擎在更新前检查同名导入是否仍指向同一个函数对象。遇到导入时就执行的调用、额外别名、模块重新赋值或无法读取的导入来源，该路径会拒绝更新。对没有 Dispatcher 注册的 JIT 入口，还要求变更依赖能够连到本次待验证的 Kernel，且宿主进程没有发现实际使用者或设备张量。

在完整解码图中，GDN 投影准备和 Down SiLU Inject 已验证实际发射、逐图录制、回放和恢复。执行器沿用原有绑定替换和缓存恢复机制。普通推理无需常驻文件监听或额外分析进程。

**如何看回执**　联合更新的 `coverage.launches` 按 Rank 报告发射次数，`coverage.recorded_programs` 按图内符号汇总已录制的目标图实例数（`hit`）与预期数（`expected`）。同一图中执行多次只算一次。图回放另看 `coverage.replayed_programs`。未提供逐符号证据时不显示该字段。用 `hr try --full` 查看各 Worker 原始记录。

```text
Python 启动函数 → 选择实现、准备张量、计算 grid
    → kernel[grid](...) → 可选的 heuristics / autotune → JITFunction.run
        ├─ 已有兼容特化 → 复用编译产物
        └─ 缺少特化 → 编译内核及内联依赖 → 缓存设备可执行代码
    → 在设备流上发射内核 → 直接执行或被 ACLGraph 录制
```

**从改动反向查找调用方。** 假设 D、E 分别启动 B、C，两个内核都内联了 A。只改 A 时，[Resolver](vllm_ascend_hotreload/managed/changes.py)先识别变更，再查询 Worker 中已加载的消费者，将未改动的相关文件一并纳入分析。

```mermaid
flowchart TB
    A["共享辅助函数 A<br/>唯一源码改动"] --> B["Kernel B<br/>重建 JIT 对象"]
    A --> C["Kernel C<br/>重建 JIT 对象"]
    B --> D["Python D<br/>核对引用和发射"]
    C --> E["Python E<br/>核对引用和发射"]
    D --> G["从模型前向可达<br/>检查编译边界和 L2"]
    E --> H["仅从图外步骤可达<br/>验证直接发射"]
    style A fill:#fff0d9,stroke:#d69735,color:#593712
    style B fill:#e5f7ee,stroke:#259665,color:#134e38
    style C fill:#e5f7ee,stroke:#259665,color:#134e38
    style G fill:#f0e5ff,stroke:#8652c6,color:#45256b
```

| 变化 | 需要覆盖的依赖与验证 |
|---|---|
| 内核体或内联辅助函数 | 沿 JIT、跨模块导入和别名反查到实际发射点。重建受影响的调用链，核对 B、C 都发射了新实现。内联的 A 没有独立发射计数 |
| Grid、分块、签名、特化或调优配置 | 联查 Python 参数绑定、`constexpr`、调优键、候选配置和预热输入。覆盖典型形状及边界尺寸，确认实际参数和编译产物标识 |
| 预热对象、注册表或缓存执行器 | 追踪 `self.kernel`、参数顺序、已绑定启动器和已编译执行器。对可识别的缓存隔离新旧版本，回滚恢复旧引用和旧缓存 |
| 新增、删除、融合、拆分、切换到 Ascend C | 同时核对调用方、导入、输出布局、中间张量和其他共享用户。删除调用与删除定义分别判断。涉及原生制品时联动 L3，图内路径联动 L2 |

[执行探针](vllm_ascend_hotreload/live/joint.py)在验证窗口记录非预热发射、编译产物标识和旧实现调用次数。负载未走到分支时，应补充[针对性输入](docs/WORKLOAD.zh-CN.md)。已缓存执行器可能绕过 `run`，需要在实际发射位置补证据。

#### 示例 · 只改 A，如何证明 B 和 C 都更新了

1. **查依赖。** 从源码导入和调用关系得到候选，再到相关 Worker 核对实际加载的 JIT 对象。名字相同不代表持有同一对象。若只有 B 引用了本次修改的 A，C 可保持原样。
2. **准备新版本。** 若 B、C 均内联 A，重建两条依赖链。核对 D、E、注册表和预热对象中的绑定，隔离已识别的 `_compiled_cache`。保留旧绑定供撤销使用。
3. **触发编译和执行。** 用能分别走到 D、E 的输入触发所需特化。图内路径在重捕时验证录制，随后验证回放。图外路径检查真实发射。只完成预热不能证明请求走到了新实现。
4. **核对每个目标。** 假设两个 Worker 都应执行 B 和 C，检查 `coverage.hit_workers` 为 2，`coverage.launches` 中 B、C 在两卡上均有正数。再核对参数、编译标识、旧实现调用数 `retired_calls` 为 0，以及输出对照。只有 B 命中时，先检查 C 的触发条件。
5. **恢复和回收。** 试跑结束后恢复原绑定与缓存，涉及图时恢复旧实现并重捕。确认在途设备任务完成，图、启动器及回滚版本不再依赖候选后，才能释放其引用。设备分配器或编译后端仍可能保留内存。

**哪些资源会保留？** [图外试跑复用策略](docs/JOINT.zh-CN.md)允许暂存未对外接单、未执行额外负载且已成功恢复的独立 JIT 内核。每个 Worker 最多 4 个，每个内核限单设备、最多 8 个特化。上述 B、C 依赖共享辅助函数，不能按独立内核复用。长期试验要分别看主机内存、设备已分配和保留内存。

#### 覆盖数据与剩余缺口

**本轮离线规划覆盖 435/445 个定义。** 对实验镜像安装的 vLLM-Ascend 源码扫描了 182 个文件。剩余 7 个缺少完整入口，2 个缺少可观测的发射路径，1 个涉及尚未适配的装饰器。历史快照 `757d219` 的统计为 316/323，两轮分母不同。真实 NPU 热加载还需验证新内核发射、旧路径退出、精度和恢复。

新增的缓存执行器、多图归属和跨版本切换路径已覆盖 CPU 测试。参见[跨层更新时检查什么](docs/JOINT.zh-CN.md#跨层更新时检查什么)和[离线覆盖范围](docs/EVOLUTION.zh-CN.md#如何衡量进展)。

在仓库根目录运行[离线扫描工具](tools/triton_coverage.py)，可生成包含定义位置、候选依赖、规划结果和阻塞位置的逐项清单。

```bash
python -m tools.triton_coverage /path/to/vllm_ascend --check-plans > coverage.csv
```

### L2 ACLGraph

[图清单](vllm_ascend_hotreload/live/graph_runtime.py)可发现主模型、MTP、Draft 和 Encoder 等管理器，并区分相同 token 数的不同图。重捕时读取实际设备队列，仅在排空后的窗口内切换同步模式，结束后复核原模式。分段图和混合图重捕需要 `RSI_LIVE_EXPERIMENTAL_SEGMENTS=1`。请先阅读[运行条件与回退边界](docs/RUNTIME-RELOAD.zh-CN.md)。

| 功能（18 项） | 状态 | 适用范围与限制 |
|---|---|---|
| Eager 模式 | 🟢 支持 | 图外路径直接更新，无需设备图重捕 |
| `FULL_DECODE_ONLY` | 🟢 支持 | 按原解码图计划重捕，历史 TP2 已验证 1、2、4、8 桶 |
| `FULL` | 🟡 有条件 | 识别并核验已暴露的完整图描述符 |
| Breakable ACLGraph 图外修改 | 🟡 有条件 | 可证明图外的托管定义更新，要求已有回放计划完整 |
| Breakable ACLGraph 图内修改 | 🟡 实验性 | 默认阻止图内重捕。实验开关下需复核每段回放和恢复后的精度 |
| 混合图模式 | 🟡 实验性 | 能区分完整图与分段图。混合重捕只走实验路径 |
| 自动发现多个 Graph Manager | 🟢 支持 | 发现主模型及可识别的 Draft、MTP、Encoder 管理器 |
| MTP 独立计算图 | 🟡 有条件 | 识别可见的独立管理器和不同分发键 |
| Encoder 独立计算图 | 🟡 有条件 | 发现 Encoder 管理器及无法核验的预算图 |
| 相同 Token 数的不同图描述符 | 🟢 支持 | 按所有者、类型和描述符字段区分同 token 数的图 |
| 自动判断是否需要重捕 | 🟡 有条件 | 结合调用路径、实际对象和活动图判断是否联动 L2 |
| 完整图重新捕获 | 🟢 支持 | 在受支持路径按原计划释放、重捕、逐图回放并复验 |
| 试验时保留原图 | 🟡 实验性 | 单一 V2 完整图管理器，所有 Worker 满足显存余量及所有权检查。成功后恢复原句柄并逐图验证 |
| `TASK_QUEUE_ENABLE=1` 下重捕 | 🟡 有条件 | 后端须提供读写队列模式的接口。四卡已测 1 → 0 → 1，不能推及所有后端 |
| 编译分段的逐图回放 | 🟡 实验性 | 从 ACLGraphWrapper 注册表读取真实分段和描述符，逐个统计设备图调用 |
| `torch.compile` 已内联的模型方法 | 🟡 实验性 | 需显式开启 AOT 路径。单编译根、受支持的图计划，按实例核对编译追踪和新产物录制 |
| Static Kernel、SuperKernel 联动 | 🟡 有条件 | 完整重捕能否带动后端更新仍待验证，尚无独立重建适配 |
| 任意子图局部重捕 | 🔴 不支持 | 无法只重录任意指定的子图并原样复用其余部分 |

#### 联合更新的验证边界

- Triton 融合或拆分可在同一事务内调整共享分块常量。替换组需使用同一分块参数名，旧核完整退出，新核逐个验证实际发射及参数。仍在使用的入口不能借此改名换参。
- 对完整图，若各管理器提供 `release_graphs`，而 Runner 仅能通过旧版 `_recapture_model` 重捕，则一起释放目标模型与草稿模型的图，再更新图池并重捕。要求原有图描述符、图池共享关系和回放验证均通过。分段图仍要求 `capture_model`。
- 上述两条新增组合路径已纳入 CPU 回归。真实 NPU 上的组合场景仍待验证，完整服务重启不计作热加载成功。

#### ACLGraph 的调用链与影响范围

```text
建图    Model Runner.capture_model → 各 Graph Manager → 预热
        → 按执行描述符录制设备操作 → 保存图、静态缓冲区及回放入口
推理    根据请求选择执行描述符
        ├─ 图外执行 → 直接进入当前函数或算子
        ├─ 完整图 → 更新输入及运行参数 → 回放已录制操作
        └─ 分段图 → 图段回放与图外回调交替执行
```

回放完整图时，Python 启动函数可能根本不会再次执行。仅替换函数引用可能仍会回放旧内核。

| 阶段 | 需要覆盖的对象与判断 |
|---|---|
| 确定失效范围 | 分别检查编译结果和设备录制。独立算子边界、编译内联、普通图外回调对应不同更新路线。无法确认影响范围时报告阻塞 |
| 盘点图与资源 | 按管理器、图类型、token 数、请求数及实际分发键区分图。检查主模型、Draft、MTP、Encoder、共享图池、工作区及静态地址。未知的 Encoder 预算键不能直接当作解码 token 数 |
| 释放与重捕 | 暂停请求，排空并同步设备流和相关 Rank。确认释放与重捕接口可用，退役旧图，检查残留引用，更新图池，按原计划重捕。改变图桶、切图策略或内存布局需要额外重建能力 |
| 验证与回滚 | 用捕获状态和逐描述符计数区分预热与实际录制，再用真实请求验证回放和输出。恢复旧代码后重新录制并复验。旧回执无法证明新图有效，恢复失败时保持隔离 |

可在完整回执中核对 `recordings`、`graph.descriptors` 和 `graph.replays`。连续试验需同时监控重建次数、主机匿名内存、设备内存与文件描述符，并为回滚预留重建次数。

**优先解决多图误拒绝。** 在 CPU 模拟中，修改函数在主模型和 Draft 图中均执行时，录制校验通过。函数只服务于主模型时，[录制校验](vllm_ascend_hotreload/live/graph.py)仍可能因缺少 Draft 命中而拒绝更新。下一步应将每个目标关联到实际依赖它的图和描述符。对已被编译器内联的函数，仅重捕设备图也可能沿用旧代码。

### L3 Ascend C

**连续改算子**　优先使用 [Host 与设备程序分离的构建配方](docs/DEVICE-PROGRAMS.zh-CN.md)。可同时修改算子与 Python 调用，也可在启动时登记调用补丁和固定构建输入，后续只改 `.asc` 或头文件，运行 `hr try`。历史 Qwen4 TP4 实测连续试用 16 个不同设备程序，每个 Worker 始终只映射一个 HC Host 扩展。新增的启动补丁路径目前仅做了 CPU 仿真。

修改原生源码后，可使用[外部构建流程](docs/USAGE.zh-CN.md#在开发服务运行时编译并试用-ascend-c)，或在启动时[登记可信构建脚本](docs/RUNTIME-RELOAD.zh-CN.md#ascend-c-源码构建)。Worker 校验制品摘要和 ABI，再切换兼容入口。

| 功能（17 项） | 状态 | 适用范围与限制 |
|---|---|---|
| 动态加载 `.so` | 🟢 支持 | 每个目标 Worker 加载已授权的扩展映像 |
| 制品 SHA-256 校验 | 🟢 支持 | 核对制品内容摘要与清单 |
| ABI 校验 | 🟢 支持 | 检查约定的 ABI、导出入口及声明字段 |
| 已有原生算子替换 | 🟡 有条件 | 兼容入口换用经过核验的新版制品 |
| 新增原生算子 | 🟡 有条件 | 新增可信扩展并与 Python 导入和调用方一起发布 |
| 删除原生算子调用 | 🟢 支持 | 移除调用并检查旧路径是否仍被使用 |
| PyBind 扩展 | 🟡 有条件 | 符合扩展清单和入口约定的 Python 原生模块 |
| Python → Ascend C | 🟡 有条件 | 把调用方切到已构建、已授权的原生入口 |
| Triton → Ascend C | 🟡 有条件 | 用可信扩展替换可定位的内核入口，可保留调用名 |
| Ascend C → Triton | 🟡 有条件 | 把本地导入绑定改为可验证的 Triton 实现 |
| 修改 Tiling 参数 | 🟡 有条件 | 通过新制品携带并核验约定的 `tile` 字段 |
| 原生算子与 Python 联合修改 | 🟢 支持 | 同一事务切换兼容制品、导入和调用方 |
| 原生算子与图重捕联动 | 🟢 支持 | 支持的完整图路径可联动 L2，已有 TP2 案例 |
| 自动编译 Ascend C 源码 | 🟡 有条件 | 使用 `--native-dir` 和 `--native-builder`，将原生源码与 Python 调用方放入同一份修改。当前提供 HC 示例 |
| 动态库安全卸载 | 🔴 不支持 | 切回旧入口后，已加载的库仍可能驻留到进程退出 |
| 任意 CANN 算子包替换 | 🔴 不支持 | 整包安装、注册及全局状态恢复超出当前扩展路径 |
| 任意 `torch.ops` 注册重建 | 🔴 不支持 | 无法通用地重建全局注册及所有已编译调用点 |

#### 原生算子的调用链与影响范围

下面以已支持的可信扩展路线为例。具体实现可能由 PyBind、独立 PyTorch 算子或其他已适配入口调用。

```text
构建    C++ / Ascend C 源码、头文件和构建参数
        → 外部编译与链接 → .so 和制品清单
加载    校验输入与制品摘要 → 每个目标 Worker 加载扩展 → 核对 ABI 和导出入口
执行    Python 调用方 → 原生绑定 → 参数检查、Tiling 和工作区准备
        → 在设备流上启动算子 → 写入输出 → 可选的图录制与回放
```

| 变化 | 需要覆盖的依赖与验证 |
|---|---|
| 修改设备实现或 Tiling | 确认源码、依赖和构建参数对应目标制品。检查形状、dtype、布局、对齐、尾块、工作区大小和设备流。需要新工作区时重新判断生命周期 |
| 新增、替换或融合原生算子 | 核对模块、导出符号、ABI、参数顺序及输出约定。同步更新 Python 调用者和缓存引用，保留仍被其他路径使用的旧入口 |
| Triton 与 Ascend C 双向替换 | 追踪原路径的注册、JIT 依赖和编译缓存，验证新入口命中及旧路径退出。关联已录制的设备图时重捕并验证回放 |
| 删除调用或回滚 | 恢复调用绑定，检查在途任务与旧图是否仍持有原生资源。按摘要复用映像，监控驻留数量、字节数与失败加载。不能仅凭 Python 引用计数决定卸载 |

主机入口计数能证明调用到达原生绑定。判断设备执行正确性还要核对输出、输入是否被意外修改、内存边界和必要的设备侧证据。全局注册表或整套 CANN 算子包变化超出当前通用扩展路径。

**驻留预算**　每个 Worker 的 [HC 与联合扩展](vllm_ascend_hotreload/live/extensions.py)共用 8 个 Host 映像额度，另一类 [Tensor 原生制品](vllm_ascend_hotreload/live/native.py)上限为 16 个。`program-v1` 按 Host 摘要复用槽位，独立设备程序可在安全点卸载。旧式扩展或 Host 自身有修改时仍可能用尽额度。回滚不会强制卸载 Python 动态库。

**验收示例**　把 Triton 实现换成 Ascend C 时，逐 Worker 核对新制品摘要与原生调用记录。用对齐尺寸和包含尾块的尺寸各跑一次，对照数值、形状和输入内容。撤销后再确认原 Triton 路径发射、候选入口退出。图内场景还需分别验证两次录制和回放。

### 其他层级

| 层级 | 当前进展 | 边界 |
|---|---|---|
| L4 · 运行参数 | 🟡 在启动容量内调整并发、每步 token 预算、长预填充阈值和逻辑 KV 配额 | 逻辑配额不会扩大或释放物理 KV 池 |
| L5 · 温重启 | 🟡 [设备驻留权重跨进程复用实验](docs/RESIDENT.zh-CN.md)已验证两个真实投影层 | 整模温重启尚未接入托管命令 |
| L6 · 拓扑 | 🔴 在线拓扑切换未接入。已有[并行布局独立实验](docs/L0-L6.md) | 在已有 TP、DP 组上更新代码和在线调整并行拓扑是两项不同能力 |

已有 Qwen4-35B-A3B 单机 TP2、DP2 和 DP2 加专家并行的部分实测。多机、P/D 分离和其他特性组合仍需按部署验证。尚无所有配置下的零开销保证。

## 第 43 轮真机结果

使用 Qwen4-35B-A3B-FP8、V2、TP1 DP1，四张 NPU 分别运行独立服务。使用 `FULL_DECODE_ONLY`，捕图档位为 1、2、4、8。关闭异步调度和前缀缓存。以下结果限于该配置，多机、多 Rank 和其他模型需另行验证。

| 真实任务 | 观测结果 |
|---|---|
| 小批量改用 PyTorch，其他输入保留 Triton，核体和发射参数不变 | 早期规划未识别图范围。联合解析纳入仍由修改入口直接调用的本地核后，Strict 和 Agent 均完成切换与恢复 |
| 跨文件联合修改 Executor、Triton、PyTorch 与 CANN 调用 | 8 个文件联合更新，四档均观察到新 Ascend C 入口及 Triton 核 |
| 初始请求未触发新分支 | 补充 512 token 输入后分别观察到 40 次 Triton 发射和 40 次 Ascend C Host 调用，均属图外路径 |
| 跨层补丁产生补充样本差异 | Strict 恢复基线。Agent 用 `--compare-only` 完成对照并保留 `MISMATCH`，不能直接晋升 |
| 删除唯一 Triton 核并全部改用 PyTorch，或修改初始化阶段也使用的上层方法 | 两个案例仍在规划阶段停止，分别缺少图归属和初始化状态可复用的证明 |

**如何解读数据**　93 条记录覆盖多个开发版本，包含重复试验与预期失败。77 条事务接受了更新，2 条数值差异触发保护性恢复，14 条止于规划。所有记录均核对原进程、服务就绪状态和独立请求。该分布不能用作真实优化任务的成功率。

内部试验中，54 次保留基线图的命令耗时中位数为 14.79 秒，图恢复阶段为 0.046 秒。8 次整组重捕的对应值为 14.45 秒和 2.52 秒。两组任务和缓存状态不同，不能据此比较端到端性能。六轮交替更新后设备分配读数保持稳定，Worker RSS 增加约 5.3 MiB。原生扩展可能持续驻留，连续实验需检查资源预算。

同一双核补丁的 16 组冷热对照文本一致，14 组 token 对数概率完全一致。两组混批差异能在同一候选进程内复现。当前证据不足以确认完整冷启动等价性或零性能开销。

冻结源码通过 1,229 项 CPU 回归。最后一次 NPU 验证后，增加了一项保护，已确认存在外部调用方时保留首次诊断并停止联合重试。这项保护已通过 CPU 回归，尚未在 NPU 上重跑。

## 联合实测

以下为架构重构前的 **Qwen4-35B-A3B 单机 TP2** 历史记录。第 43 轮未复测这组 TP2 实验。

**一次修改六个文件。** 同一轮更新涉及 L0 Python 调用关系、L1 Triton 内核重建、L3 Ascend C 扩展加载和 L2 ACLGraph 重捕。试跑后恢复、正式保留和回滚均成功，候选输出与 logits 摘要通过独立冷启动对照。

| 更新耗时 | 暂停接单 | 完整试验 |
|---:|---:|---:|
| 2.943 秒 | 13.474 秒 | 15.186 秒 |

三项计时有重叠，不能相加。完整试验还包含验证与恢复。功能通过后，仍需单独判断优化是否提速。

**连续实验的资源变化**　图外双核融合和单核拆分已有实机案例。下面两组实验分别衡量重复试跑和重捕的资源成本，统计预热后至末轮两个 Worker 的合计变化。

| 场景 | 恢复成功 | 主机匿名内存增量 | NPU 已分配 / 保留增量 | 文件描述符增量 |
|---|---:|---:|---:|---:|
| [图外试跑，轮换 4 份候选](docs/JOINT.zh-CN.md) | 1,000 / 1,000 | 约 3.25 MiB | 0 / 0 | 0 |
| 图重捕试验 | 100 / 100 | 约 319 MiB | 0 / 0 | 0 |

图重捕时主机内存增长的原因尚未定位。重复使用四份候选的结果也不能外推到持续引入新特化的场景。

## 共建指南

### 如何增加一条热加载路径

| 环节 | 提交前需要回答的问题 |
|---|---|
| Diff | 最小可复现修改是什么？新增、删除、改名、跨文件和制品变化是否一起进入快照？ |
| Resolver | 哪些进程持有旧实现？如何确认实际调用方？哪些资源能复用，哪些必须失效？ |
| Executor | 切换前保存什么？在哪个安全点切换？某个 Worker 准备或验证失败后如何恢复整组？ |
| 验证 | 正常用例能证明新版执行吗？再补一个负载未命中或部分失败的用例，确认不会误报成功 |
| 生命周期 | 重复试用相同候选和持续引入新候选时，内存、图池、缓存、动态库与文件描述符如何变化？ |

### 提交证据

优先从[研发计划](docs/ROADMAP.zh-CN.md)选择一个真实阻塞案例。提交 PR 时建议附上框架版本、模型与并行配置、最小变更、触发负载、预期结果和脱敏后的回执。请区分离线规划、CPU 模拟和 NPU 实测。涉及多进程时，说明哪些进程命中新版、失败后如何确认恢复。欢迎提交能稳定复现问题的失败用例。

## 按任务查文档

| 我要做什么 | 从哪里开始 |
|---|---|
| 按需取证、单级回退与稳定检查点 | [V3 接口](docs/agent-tools-v3.zh-CN.md) · [八类取证](docs/verifier-selectors-v3.zh-CN.md) · [源码边界](docs/V3-BOUNDARIES.zh-CN.md) |
| 让 Agent 自动试验、按结果保留或撤销 | [使用指南](docs/USAGE.zh-CN.md) · [自定义输入与精度参考](docs/WORKLOAD.zh-CN.md) |
| 同时改 Python、Triton、Ascend C | [联合修改实例](docs/JOINT.zh-CN.md) · [构建和加载原生算子](docs/USAGE.zh-CN.md#在开发服务运行时编译并试用-ascend-c) |
| 了解多进程事务、调度器和回滚 | [中文架构](docs/ARCHITECTURE.zh-CN.md) · [托管控制器](docs/MANAGED.md) |
| 复现实验、核对发布证据 | [重启等价验证](docs/RESTART_EQUIVALENCE.zh-CN.md) · [历史 PR 验收](docs/RSI-COVERAGE.zh-CN.md) |
| 使用已有的 HTTP 站点接口 | [本地实验入口](docs/USAGE.zh-CN.md#原有本地-http-实验入口) · [接口说明](docs/LIVE.md) |

## 代码入口

| 环节 | 主要源码 |
|---|---|
| 命令与控制器 | [quick.py](vllm_ascend_hotreload/managed/quick.py) · [controller.py](vllm_ascend_hotreload/managed/controller.py) |
| Diff 与 Resolver | [快照](vllm_ascend_hotreload/managed/restart.py) · [联合变更](vllm_ascend_hotreload/managed/changes.py) · [执行计划](vllm_ascend_hotreload/managed/definition_plan.py) · [对象发现](vllm_ascend_hotreload/live/discovery.py) |
| Executor 与恢复 | [事务](vllm_ascend_hotreload/live/transaction.py) · [Worker](vllm_ascend_hotreload/live/worker.py) · [计算图](vllm_ascend_hotreload/live/graph.py) · [调度器](vllm_ascend_hotreload/live_scheduler.py) |
| 实验与验证 | [性能评估](vllm_ascend_hotreload/managed/evaluator.py) · [回执复核](vllm_ascend_hotreload/managed/restart_reference.py) · [任务覆盖率](benchmarks/rsi_coverage.py) |

实现依赖 vLLM 的扩展接口和 vLLM-Ascend 的内部恢复接口。升级推理镜像后需重新验证。

## 本地复核

在隔离的 CPU 环境中运行完整单测，保留推理环境已有的设备版依赖。

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -e '.[test]'
python -m pip install torch --index-url https://download.pytorch.org/whl/cpu
TORCH_DEVICE_BACKEND_AUTOLOAD=0 python -B -m unittest discover
```
