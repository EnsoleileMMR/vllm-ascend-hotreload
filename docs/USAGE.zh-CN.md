# 使用指南 · 从源码修改到验证结果

[返回首页](../README.md) · [设计理念](PRINCIPLES.zh-CN.md) · [联合更新示例](JOINT.zh-CN.md) · [进程与事务](ARCHITECTURE.zh-CN.md)

本指南使用 Bash。服务、Agent 和命令行应在同一 Linux 环境中使用同一用户的本地控制器。安装插件前，先确认原生 `vllm serve` 已能运行，环境已有 Git、Python 3.10 或以上版本、适配的 vLLM、vLLM-Ascend、torch-npu 和[项目依赖](../pyproject.toml)。在隔离的开发服务上试验，更新时会暂停接单。

## 1. 保留已有的启动命令

在插件仓库根目录安装。以下例子使用单机 TP2，可将分隔符 `--` 之后的命令原样替换成现有启动命令。实际模型路径、端口和并行参数沿用自己的部署。无需为了插件切到 Eager。

```bash
python -m pip install -e . --no-deps --no-build-isolation
hr --help

MODEL=/path/to/model
NATIVE_ARGS=(--tensor-parallel-size 2 --port 8000)
hr serve --name dev --workspace "$HOME/hr-edits" -- vllm serve "$MODEL" "${NATIVE_ARGS[@]}"
```

- 启动命令所在目录应在编辑区之外。如果指定的新目录还不存在，`hr serve` 会从已安装的 `vllm` 和 `vllm_ascend` 复制 Python 源文件并建立 Git 基线。现有目录须是匹配的独立 Git 工作区。省略 `--workspace` 时工具会创建会话编辑区。
- `--name dev` 是本地部署名，和对外的模型名相互独立。所有者通过私有 Unix 套接字操作。服务仍然使用原有推理端口。
- 保持服务终端运行。另一终端执行 `hr`，检查 `deployments` 里的 `target`、`session`、`revision`、`workspace` 和 `code`。等待目标进入 `READY`。存在多个本地部署时显式指定 `--target`。

## 2. 编辑、试跑、保留、撤销

只修改 `hr` 输出的编辑目录，运行中的服务继续用旧版本。可以一次修改多个文件。实验期间不要在编辑区提交或切换 Git HEAD。新文件也应放在同一编辑区。若需要一份可操作的源码示例，参见[把两次填充替换为一个新 Triton 内核](JOINT.zh-CN.md)。

```bash
hr
git -C "$HOME/hr-edits" status --short
hr reload --target dev --dry-run
hr try --target dev --request-id exp-01
```

预演只解析计划。关注 `changed`、`levels`、`affected` 和 `recapture`。保存完源码后也可以跳过预演，直接执行一次 `hr try`。成功试跑会恢复试验前的版本，无需再调用回滚。

| 目标 | 命令 | 结果 |
|---|---|---|
| 同时测量性能 | `hr try --target dev --benchmark 3 --request-id exp-02` | 每个阶段加测 3 次。默认 0 次，只执行验证和恢复 |
| 限制更新成本 | `hr reload --target dev --dry-run --max-level L1` | 预演时拒绝超出允许层级的计划。真正执行时也要传入该选项 |
| 仅保留已验证版本 | `hr reload --target dev --trial exp-01` | 核对原会话、版本和候选快照，通过后返回 `COMMITTED` |
| 只接受有性能收益的试验 | `hr reload --target dev --trial exp-01 --require-gain` | 仅当试验结论为 `IMPROVEMENT` 时允许发布 |
| 直接验证并保留当前修改 | `hr reload --target dev` | 无需先跑性能试验 |
| 撤销上一次正式发布 | `hr rollback --target dev` | 成功返回 `ROLLED_BACK`，保留磁盘上的修改 |

上表的三种发布方式按目标选一种。回滚面向已保留的运行时版本。默认只允许回退到直接父版。试跑和失败更新不会消耗这次机会。显式选择多级模式后可按逆序撤销，适用条件见[连续调优](JOINT.zh-CN.md#在已保留的版本上继续调优)。

## 3. Agent 如何判断下一步

默认输出一行 JSON。下面摘自惩罚采样器联合更新的双卡回执，只保留判断所需的部分字段。

```json
{
  "code": "TRIAL_RESTORED",
  "levels": ["L0", "L1"],
  "coverage": {"calls": 8, "workers": 2, "hit_workers": 2},
  "canary_match": true,
  "performance": {"verdict": "INCONCLUSIVE"},
  "baseline_restored": true,
  "update_s": 0.23698,
  "executor_fence_s": 8.858,
  "seconds": 9.501
}
```

这里两个 Worker 均命中，校验通过并恢复。性能数据不足以证明改善。更新本身用了约 0.24 秒，暂停接单约 8.86 秒，命令总计约 9.50 秒。三者独立计时，不能相加。这个示例启用了性能测量。普通试验默认关闭测量，显式 `--benchmark` 可选 3 到 15 次。`--full` 用于输出完整回执。验证等级、严格 Token 判定、独立精度与性能验收见 [Verifier](VERIFIER.zh-CN.md)。

| 回执信号 | Agent 的下一步 |
|---|---|
| `PLANNED` | 查看影响范围。此时还没有执行候选 |
| `TRIAL_RESTORED` | 核对命中、验证依据、恢复和性能，再决定保留或继续编辑 |
| `performance.verdict=REGRESSION` 或 `INCONCLUSIVE` | 分别表示性能退化或证据不足。不要标记为优化成功 |
| `REJECTED` 且 `outcome=NOT_HIT` | 确认已恢复，换成能触发目标分支的[自定义负载](WORKLOAD.zh-CN.md)后用新 ID 再试 |
| `REJECTED` 且 `outcome=ACCURACY_FAILED` | 检查 `matches_before` 及完整证据。若预期语义改变，先准备[独立冷启动参考](RESTART_EQUIVALENCE.zh-CN.md) |
| `PLAN_UNRESOLVED` / `AGENT_DECISION_REQUIRED` | 读取 `blockers` 和原始查找结果。自动规划未完成，服务不会自动重启 |
| `BUSY`、`IN_PROGRESS` 或通信中断 | 先查现有会话和回执。重试同一请求要复用 `--session`、`--request-id` 及原始参数 |
| `RECOVERY_REQUIRED` | 停止继续写入，保留现场并核对回执，不能假定已恢复 |
| `STALE_SESSION` 或 `STALE_REVISION` | 重新执行 `hr` 读取现状，禁止把过期发布命令用于新实例 |

**程序调用**　优先使用简洁回执中的 `apply`、`undo`、`receipt` 参数数组。数组绑定部署、会话和必要的版本条件，用 `subprocess.run(argv, ...)` 直接传入。对重放回执还要看 `current_revision`。新的实验使用新 ID。写请求丢失应答时先查原请求，避免重复发布。

```bash
ascend-hotreload --target dev receipt --request-id exp-01 --json
```

`--full` 会返回完整控制器回执，适合排查图回放、分进程证据和计时。它与简洁 JSON 的字段布局不同。完整证据、负载和参考文件应保存在编辑区之外，避免混入下一轮源码差异。

## 4. 不同类型的修改

| 修改内容 | Agent 操作 | 如何判断结果 |
|---|---|---|
| Python 方法或模块函数 | 改编辑区后运行 `hr try` | 检查 `coverage.hit_workers`、`coverage.workers` 和 `canary_match` |
| EngineCore 调度器方法 | 在同一编辑区修改调度逻辑，运行 `hr try` | 检查 `coverage.hit_engines`、`coverage.engines` 和 `canary_match`。Worker 参与验证 |
| 调度器与 Worker 联合改动 | 保存两侧的修改，一次执行 `hr try` | [完整事务](JOINT.zh-CN.md)同时核对两侧的目标、版本和命中，失败时整组恢复 |
| Python 调用方与 Triton 算子联合修改 | 同一编辑区中新增、替换或拆分算子，运行 `hr try` | 联合路径看 `changes`、`coverage.launches` 和 `retired_calls`。已有适配的单 JIT 路径看 `rebuilt_chain` |
| 编译图中由 PyTorch 调度的独立算子 | 保持注册和调用接口不变，修改设备实现及其内核，运行 `hr try --full` | [检查设备实现边界和各形状的录制与回放](JOINT.zh-CN.md#编译图中的独立算子) |
| 受信任的 HC 算子 | 按下方步骤编译，运行 `hr try --spec "$BUILDS/hc512.json"` | 对照 `artifact.sha256`、`coverage` 和 `canary_match` |
| 新增 Ascend C 扩展和 Python 调用方 | 构建目录放入审阅过的映像和清单，源码区加入 `hr-ops/<模块名>.json`，运行 `hr try` | [核对每个 Worker 的原生入口次数、图回放与精度](JOINT.zh-CN.md#联动原生扩展和调用方) |
| 调度上限 | `echo '{"settings":{"max_num_seqs":7}}' \| hr try --benchmark 0 --spec -` | 看 `observed` 中各 EngineCore 的峰值。输出变化时检查 `limit_difference` 和 `baseline_restored` |

## 调度变化后如何验证

`hr` 的 `limits` 显示当前已发布的有效上限。调并发可能改变组批方式，即使代码正确，新旧服务的输出也可能不同。默认遇到这种差异会拒绝并验证恢复结果。对单引擎开发服务，可以在启动时加 `--limits-profile BUILD_ID --limits-ref DIR`。将独立冷启动得到并经审核的完整回执放入私有目录后，用新请求 ID 重试，无需重启热服务。[生成、审核和撤销基准](MANAGED.md#independent-scheduler-calibration)

Agent 先看 `code` 判断事务结果，再看 `validation` 和 `canary_match`。当 `validation=cold_target` 时，`matches_baseline=false` 和 `canary_match=true` 可以同时成立，表示与原服务有差异，但匹配经批准的新版冷启动样本。单次抽样无法保证所有输入等价。

## 在开发服务运行时编译并试用 Ascend C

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

上例的 `--spec` 适用于已有 HC 调用点。要新增自定义扩展或同时修改 Python、Triton 和原生源码，使用[联合更新](JOINT.zh-CN.md#联动原生扩展和调用方)。Worker 按摘要加载获准的二进制，不执行工作区的构建脚本。回滚保留映像，每个 Worker 的 HC 和联合扩展共用 8 个映像的上限。

## 需要细粒度控制时

`hr` 和 `ascend-hotreload` 共用托管服务。使用 `ascend-hotreload serve --name dev -- vllm serve ...` 保留原生业务端口，另开私有 Unix 套接字。通过 `--target dev` 执行计划、试验、正式提交和回滚。[使用方法、能力限制和事务语义](MANAGED.md)

托管模式按实际启动参数发现 API 和引擎。多 API 实例先统一暂停接入，由一个入口收齐每个 EngineCore 和 Worker 的回执。支持的变更由 `plan` 判定。在两张 Ascend 950DT 上实测了 Qwen4-35B-A3B 的单机 TP2、DP2 和 DP2 加专家并行。完整解码图下已验证三个模型方法、每卡 42 个对象一起重捕。跨机 P/D 和生产负载仍待验证。

### 按整份源码更新 Worker

在下方托管服务上使用 `plan --worktree /work/edits --restart-equivalent`。控制器先检查整份差异。可原地更新的方法会保留原函数对象，已有实例、事先保存的方法引用和后续新建实例都能使用新实现。临时探针在恢复接单前移除，并再次校验推理结果。

没有新版参考时，工具要求校验结果与旧版相同。允许改变输出时，用 `--boot-worktree` 独立启动新版，生成 `restart-reference`，再把经审核的记录交给热服务。若构造函数改动没有可用的重建方案，自动规划会返回 `PLAN_UNRESOLVED`，不会只发布一部分。[分步操作和实机结果](RESTART_EQUIVALENCE.zh-CN.md)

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

示例中的 `NATIVE_ARGS` 是原有的 vLLM 启动参数数组。若已有独立 Git 仓库，可直接用作编辑区。只试已注册变体时可省略 `init-workspace` 和 `--workspace`。试运行、发布、性能门槛和回滚见[中文操作步骤](ARCHITECTURE.zh-CN.md)。

## 原有本地 HTTP 实验入口

让已经加载到昇腾 NPU 的模型继续驻留，在运行中的 `vllm serve` 实例上测试一项变更，再恢复原实现。普通推理使用原有 OpenAI 接口，管理操作走同一个服务的本地 `/v1/rsi/*` 路由。

[运行与 HTTP 接口](LIVE.md) · [测评方法](LIVE-BENCHMARK.md) · [实机结果与失败记录](LIVE-RESULTS.md)

> **当前适合隔离验证。** 更新时会暂时停止接单。已验证的是指定版本和模型上的具体路径，尚不具备生产流量下无中断更新的保证。分段图曾在恢复时出现精度偏差，相关更新默认被拒绝。连续重捕的主机内存增长仍需监控。

### 快速体验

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

`observe` 用于确认真实调用与恢复。替换算法时先在可信环境审核、签发新实现，再向服务发送站点和制品摘要。可从 [Python](../examples/live/scale.py)、[Triton 排名算子](../examples/live/rank_kernel.py)、[带内联依赖的 Triton 算子](../examples/live/gdn_linked.py) 和 [Ascend C](../native/hc_kernel.asc) 开始。
