# vLLM-Ascend Hot Reload

[最高产品原则 · 面向 RSI 的快速验证](docs/PRINCIPLES.zh-CN.md) · [联合源码更新](docs/JOINT.zh-CN.md) · [真实 PR 与覆盖率统计](docs/RSI-COVERAGE.zh-CN.md)

一次完整优化是一次实验。Agent 修改源码后运行 `hr try`，查看命中、正确性、性能和恢复结果。热加载内核也可单独使用。

[中文架构与 Agent 操作指南](docs/ARCHITECTURE.zh-CN.md) · [用独立冷启动验证热更新](docs/RESTART_EQUIVALENCE.zh-CN.md) · [托管部署与性能验证](docs/MANAGED.md)

### 先跑通一轮

在装有 vLLM 和 vLLM-Ascend 的 Linux 开发环境安装一次。保持原有启动参数，在编辑目录外运行服务。

```bash
python -m pip install -e . --no-deps --no-build-isolation
hr serve --workspace /tmp/my-edits -- vllm serve "$MODEL" "${NATIVE_ARGS[@]}"
```

第一次启动会把两个已安装包的 Python 源码复制到新的 Git 编辑目录。也可省略 `--workspace`，在同一容器的另一终端运行 `hr` 即可查看目录、服务名和版本。只编辑该目录内的源码，保持 Git HEAD 不变。修改完成后运行以下命令。

```bash
hr try --request-id exp-01
hr reload --trial exp-01
hr rollback
```

- `hr try` 检查整份改动，试跑后恢复基线，默认每阶段测 3 次。只验证功能用 `--benchmark 0`。使用配对验证或已批准的冷启动参考时，默认只验证。返回 `TRIAL_RESTORED` 表示已恢复，性能结论看 `performance.verdict`。
- `hr reload --dry-run` 只生成计划，查看修改的符号、涉及的进程数、执行层级和重捕图需求。用 `--spec FILE` 或 `--spec -` 代替源码差异可指定已有算子变体或调度参数，同样支持 `hr try`。
- `hr reload --trial exp-01` 仅应用该轮通过验证的版本。若要限定性能提升，加 `--require-gain`。直接运行 `hr reload` 会验证并应用当前差异。
- `hr rollback` 撤销最近一次运行时更新，保留磁盘上的编辑。普通函数体可以连续发布。保留 Python 和 Triton 的联合修改后，若模块、入口、引用关系和进程角色保持一致，也可[继续调优并逐层撤销](docs/JOINT.zh-CN.md#在已保留的版本上继续调优)。重捕图或冷启动授权的版本仍需先回滚。

命令默认输出单行 JSON，可加 `--full` 查完整证据。Agent 可以将成功试跑的 `apply` 数组、正式更新的 `undo` 数组直接作为下一次进程的参数，二者绑定原目标、会话和版本。不要拼接 shell 字符串。多个本地服务用 `--target NAME`，对应启动时的 `--name NAME`。重试时复用同一 `--session` 和 `--request-id`，换实验用新 ID。重放的历史结果以 `current_revision` 为现状。一次只对一个本地控制器操作。

源码模式能把新文件、导入、Python 调用方和多处 Triton 定义放进同一轮更新。已有调用入口从运行中的对象发现。默认要求所有参与者实际命中新实现，取下探针后再跑一次，抽样输出与基线相同。初始化状态、未解析的依赖、无法失效的编译图会阻止整轮发布，不会自动重启。用 `--max-level L1` 等选项可以限制本轮允许的最高影响级别。

**默认输入未命中时**，把能触发目标分支的 token 批次交给 `hr try --workload batch.json`。同一批请求会用于验证和计时。已有数据集脚本也可把 JSON 写到标准输出并传给 `hr try --workload -`。[负载格式、精度参考和读回结果](docs/WORKLOAD.zh-CN.md)

| 修改内容 | Agent 操作 | 如何判断结果 |
|---|---|---|
| Python 方法或模块函数 | 改编辑区后运行 `hr try` | 检查 `coverage.hit_workers`、`coverage.workers` 和 `canary_match` |
| EngineCore 调度器方法 | 在同一编辑区修改调度逻辑，运行 `hr try` | 检查 `coverage.hit_engines`、`coverage.engines` 和 `canary_match`。Worker 参与验证 |
| 调度器与 Worker 联合改动 | 保存两侧的修改，一次执行 `hr try` | [完整事务](docs/JOINT.zh-CN.md)同时核对两侧的目标、版本和命中，失败时整组恢复 |
| Python 调用方与 Triton 算子联合修改 | 同一编辑区中新增、替换或拆分算子，运行 `hr try` | 联合路径看 `changes`、`coverage.launches` 和 `retired_calls`。已有适配的单 JIT 路径看 `rebuilt_chain` |
| 编译图中由 PyTorch 调度的独立算子 | 保持注册和调用接口不变，修改设备实现及其内核，运行 `hr try --full` | [检查设备实现边界和各形状的录制与回放](docs/JOINT.zh-CN.md#编译图中的独立算子) |
| 受信任的 HC 算子 | 按下方步骤编译，运行 `hr try --spec "$BUILDS/hc512.json"` | 对照 `artifact.sha256`、`coverage` 和 `canary_match` |
| 新增 Ascend C 扩展和 Python 调用方 | 构建目录放入审阅过的映像和清单，源码区加入 `hr-ops/<模块名>.json`，运行 `hr try` | [核对每个 Worker 的原生入口次数、图回放与精度](docs/JOINT.zh-CN.md#联动原生扩展和调用方) |
| 调度上限 | `echo '{"settings":{"max_num_seqs":7}}' \| hr try --benchmark 0 --spec -` | 看 `observed` 中各 EngineCore 的峰值。输出变化时检查 `limit_difference` 和 `baseline_restored` |

### 调度变化后如何验证

`hr` 的 `limits` 显示当前已发布的有效上限。调并发可能改变组批方式，即使代码正确，新旧服务的输出也可能不同。默认遇到这种差异会拒绝并验证恢复结果。对单引擎开发服务，可以在启动时加 `--limits-profile BUILD_ID --limits-ref DIR`。将独立冷启动得到并经审核的完整回执放入私有目录后，用新请求 ID 重试，无需重启热服务。[生成、审核和撤销基准](docs/MANAGED.md#independent-scheduler-calibration)

Agent 先看 `code` 判断事务结果，再看 `validation` 和 `canary_match`。当 `validation=cold_target` 时，`matches_baseline=false` 和 `canary_match=true` 可以同时成立，表示与原服务有差异，但匹配经批准的新版冷启动样本。单次抽样无法保证所有输入等价。

### 在开发服务运行时编译并试用 Ascend C

在启动时显式信任一个仅自己可读写的构建目录，保存在源码编辑区之外。该选项允许在 Worker 中执行来自该目录的本机代码。只放入自己审核过的产物。默认关闭，已有的离线签发路径仍可独立使用。

```bash
BUILDS=/tmp/my-hc-builds
hr serve --native-dir "$BUILDS" -- vllm serve "$MODEL" "${NATIVE_ARGS[@]}"

# 另一终端，在本仓库根目录下
BUILDS=/tmp/my-hc-builds
bash native/hc_build.sh "$BUILDS" 512
hr try --spec "$BUILDS/hc512.json" --benchmark 0 --request-id hc-01
hr reload --trial hc-01
hr rollback
```

上例的 `--spec` 适用于已有 HC 调用点。要新增自定义扩展或同时修改 Python、Triton 和原生源码，使用[联合更新](docs/JOINT.zh-CN.md#联动原生扩展和调用方)。Worker 按摘要加载获准的二进制，不执行工作区的构建脚本。回滚保留映像，每个 Worker 的 HC 和联合扩展共用 8 个映像的上限。

**独立控制器（实验功能）**　使用 `ascend-hotreload serve --name dev -- vllm serve ...` 保留原生业务端口，另开私有 Unix 套接字。通过 `--target dev` 执行计划、试验、正式提交和回滚。[使用方法、能力限制和事务语义](docs/MANAGED.md)

托管模式按实际启动参数发现 API 和引擎。多 API 实例先统一暂停接入，由一个入口收齐每个 EngineCore 和 Worker 的回执。支持的变更由 `plan` 判定。在两张 Ascend 950DT 上实测了 Qwen4-35B-A3B 的单机 TP2、DP2 和 DP2 加专家并行。完整解码图下已验证三个模型方法、每卡 42 个对象一起重捕。跨机 P/D 和生产负载仍待验证。

### 按整份源码更新 Worker

在下方托管服务上使用 `plan --worktree /work/edits --restart-equivalent`。控制器先检查整份差异。可原地更新的方法会保留原函数对象，已有实例、事先保存的方法引用和后续新建实例都能使用新实现。临时探针在恢复接单前移除，并再次校验推理结果。

没有新版参考时，工具要求校验结果与旧版相同。允许改变输出时，用 `--boot-worktree` 独立启动新版，生成 `restart-reference`，再把经审核的记录交给热服务。改到构造函数等启动逻辑会返回 `COLD_START_REQUIRED`，不会只发布一部分。[分步操作和实机结果](docs/RESTART_EQUIVALENCE.zh-CN.md)

### 托管模式快速开始

在推理镜像中安装插件。下列命令只为编辑复制 Python 源文件。启动前留在原工作目录，避免从编辑区导入模型代码。

```bash
python -m pip install -e . --no-deps --no-build-isolation
ascend-hotreload init-workspace --dest /work/edits --package vllm_ascend --package vllm --json
ascend-hotreload serve --name dev --workspace /work/edits -- vllm serve "$MODEL" "${NATIVE_ARGS[@]}"
# 在另一个终端查看会话，修改 /work/edits 中的源码后生成计划
ascend-hotreload list --json
ascend-hotreload --target dev status --json
ascend-hotreload --target dev plan --worktree /work/edits --json
```

示例中的 `NATIVE_ARGS` 是原有的 vLLM 启动参数数组。若已有独立 Git 仓库，可直接用作编辑区。只试已注册变体时可省略 `init-workspace` 和 `--workspace`。试运行、发布、性能门槛和回滚见[中文操作步骤](docs/ARCHITECTURE.zh-CN.md)。

### 原有本地 HTTP 实验入口

让已经加载到昇腾 NPU 的模型继续驻留，在运行中的 `vllm serve` 实例上测试一项变更，再恢复原实现。普通推理使用原有 OpenAI 接口，管理操作走同一个服务的本地 `/v1/rsi/*` 路由。

[运行与 HTTP 接口](docs/LIVE.md) · [测评方法](docs/LIVE-BENCHMARK.md) · [实机结果与失败记录](docs/LIVE-RESULTS.md)

> **当前适合隔离验证。** 更新时会暂时停止接单。已验证的是指定版本和模型上的具体路径，尚不具备生产流量下无中断更新的保证。分段图曾在恢复时出现精度偏差，默认关闭。连续重捕的主机内存增长仍需监控。

## 快速体验

使用已有匹配版本的 Ascend 推理镜像。在仓库根目录安装插件，设置模型目录和 TP 数量后启动。需要模型特定参数时附加到启动命令。首次启动会输出仅当前用户可读的令牌文件路径。

```bash
python -m pip install -e . --no-build-isolation --no-deps
bash serve_live.sh "$MODEL" --tensor-parallel-size "$TP" --port 8000
```

另开终端，把 `RSI_LIVE_TOKEN_FILE` 指向启动时输出的文件。

```bash
rsi=(ascend-hotreload --url http://127.0.0.1:8000 --token-file "$RSI_LIVE_TOKEN_FILE")
"${rsi[@]}" status
"${rsi[@]}" sites --prefix runner.
"${rsi[@]}" apply --kind python --site runner.sample --variant observe --request-id demo-1
"${rsi[@]}" rollback --target-request-id demo-1
```

`observe` 用于确认真实调用与恢复。替换算法时先在可信环境审核、签发新实现，再向服务发送站点和制品摘要。可从 [Python](examples/live/scale.py)、[Triton 排名算子](examples/live/rank_kernel.py)、[带内联依赖的 Triton 算子](examples/live/gdn_linked.py) 和 [Ascend C](native/hc_kernel.asc) 开始。

## 改动如何生效

参考 [RFC #73184](https://github.com/vllm-project/vllm/issues/73184) 的成本分层。变更类型和需要失效的运行状态共同决定执行计划。例如修改图内 Triton 内核需要 L1 和 L2。文件扩展名不能单独决定等级。

| 等级 | 在常驻服务中可以做什么 | 关键边界 |
|---|---|---|
| L0 | 更新 API 输入输出处理器、调度步骤的检查逻辑、Worker 采样和 Eager 下的模块方法 | 运行时发现唯一对象。无法追踪任意外部闭包和提前保存的绑定方法 |
| L1 | 预编译候选、隔离 JIT 特化、重绑调用点与已声明别名 | 实测 token 排名、GDN、HC 等站点。外部依赖需随包声明或内联，不扫描任意 Python 工程 |
| L2 | 排空实例、退役旧图、重新捕获并逐桶验证解码图 | `FULL_DECODE_ONLY`。支持保留已有编译图中独立的 PyTorch 调度入口，未实现通用 `torch.compile` 失效与重编译 |
| L3 | 装载已批准的 Ascend C 动态库，替换 HC 合并运算或挂接张量结果变换 | 只接受声明的 ABI，库在进程中有限常驻。HC 需对应模型使用该算子 |
| L4 | 调并发、每步 token 预算、竞争时长预填充阈值和可分配 KV 块数 | 不超过启动能力。KV 配额不会释放物理显存。调度改变输出时默认拒绝 |

`sites` 返回当前实例实际加载的模块和适配器。受支持的调用位置随模型变化。首次应用前必须已启用插件，不能给未装插件的服务事后注入代码。一次只保留一个活动候选。管理请求与正常推理需要由同一个 API 进程统一控制。

```mermaid
flowchart TD
    A["本地管理请求"] --> B["检查站点、签名、实例和版本"]
    B --> C["暂停准入并等待在途请求和流式输出结束"]
    C --> D["基线探针与所有者检查"]
    D --> E["API 处理器 / 调度器 / 全部 Worker 安装变更"]
    E --> F{"影响已捕获的图？"}
    F -->|是| G["同步、释放、重捕、逐桶确认"]
    F -->|否| H["核对命中、输出、参数和 KV 存储"]
    G --> H
    H -->|通过| I["确认提交后恢复接单"]
    H -->|未通过| J["恢复旧实现并复测"]
    J -->|一致| K["拒绝本次变更并恢复接单"]
    J -->|状态不明| L["隔离实例并保留证据"]
```

## 代码入口

| 位置 | 作用 |
|---|---|
| [入口与准入](vllm_ascend_hotreload/live/plugin.py) · [命令行](vllm_ascend_hotreload/live_cli.py) | 使用 endpoint 插件挂载管理路由，跟踪普通请求和 SSE 生命周期 |
| [事务](vllm_ascend_hotreload/live/transaction.py) · [决策日志](vllm_ascend_hotreload/live/journal.py) | 版本、探针、提交、回滚和隔离 |
| [API 进程](vllm_ascend_hotreload/live/host.py) · [Worker](vllm_ascend_hotreload/live/worker.py) · [ACLGraph](vllm_ascend_hotreload/live/graph.py) | 在真正持有对象的进程执行和验证 |
| [调度器](vllm_ascend_hotreload/live_scheduler.py) · [KV 配额](vllm_ascend_hotreload/live/kv_quota.py) | 在 EngineCore 内部修改活跃预算或预留块 |
| [内核绑定](vllm_ascend_hotreload/triton_live.py) · [Ascend C 适配](vllm_ascend_hotreload/live/hc_native.py) | 处理已声明调用者、参数布局、预热和探针 |
| [在线循环](benchmarks/live_cycle.py) · [聊天](benchmarks/live_chat.py) · [冷启动对照](benchmarks/live_cold.py) · [离线复核](benchmarks/live_summary.py) | 核对应用和恢复、精度、资源及时间 |

实现用到了该版本 vLLM 的扩展接口，也包装了 EngineCore 的暂停方法并调用 Ascend 内部恢复接口。未修改上游仓库文件，升级推理镜像后需要重新验证这些依赖。

仓库还保留[独占执行器的实验方法](docs/HTTP.md)和[已完成的分层实验](docs/L0-L6.md)。其中物理 KV 池切换、[L5 设备权重跨进程复用](docs/RESIDENT.zh-CN.md)与 L6 并行布局切换是独立实验，不属于上述在线事务。

## 本地复核

在隔离的 CPU 环境中运行完整单测，保留推理环境已有的设备版依赖。

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -e '.[test]'
python -m pip install torch --index-url https://download.pytorch.org/whl/cpu
TORCH_DEVICE_BACKEND_AUTOLOAD=0 python -B -m unittest discover
```
