# vLLM-Ascend Hot Reload

**让 Agent 修改一次源码，运行一次 `hr try`，就能判断新代码是否执行、输出是否正确、性能有没有改善、原服务是否恢复。** 适用于在昇腾上开发和优化 vLLM 与 vLLM-Ascend。

[设计理念](docs/PRINCIPLES.zh-CN.md) · [架构演进与已知问题](docs/EVOLUTION.zh-CN.md) · [使用指南](docs/USAGE.zh-CN.md) · [架构与进程](docs/ARCHITECTURE.zh-CN.md) · [Python 与算子联合更新](docs/JOINT.zh-CN.md) · [历史 PR 与验证方法](docs/RSI-COVERAGE.zh-CN.md)

> 当前版本面向隔离的 Linux 开发服务。更新期间会暂停接单。候选代码在推理进程内执行，只使用可信的编辑区和制品。没有经过 `hr serve` 启动的服务需要先按下面的方法启动一次。

## 先跑通一轮

**终端一**　在已有 vLLM、vLLM-Ascend 和匹配依赖的推理环境中，从本仓库根目录安装。把 `--` 后面的部分换成你原来的启动命令，保留并行、编译和图模式等参数。

```bash
python -m pip install -e . --no-deps --no-build-isolation
hr serve --name dev --workspace "$HOME/hr-edits" -- vllm serve "$MODEL" "${NATIVE_ARGS[@]}"
```

**终端二**　在同一环境执行 `hr` 查看服务。首次使用不存在的编辑目录时，工具会把已安装的两个包的 Python 源码复制进去，建立 Git 基线。修改该目录内的文件，例如[用一个 Triton 内核替换两次填充](docs/JOINT.zh-CN.md)，保存即可。实验期间保持编辑区的 Git HEAD 不变。

```bash
hr
hr reload --target dev --dry-run
hr try --target dev --request-id exp-01
```

`--dry-run` 只生成计划，可以跳过。看到 `TRIAL_RESTORED` 表示试验通过验证并已恢复。查看 `coverage`、`canary_match` 和 `performance.verdict`，再决定是否保留。只验证功能可用 `--benchmark 0`。

```bash
# 决定保留这次通过验证的修改时执行
hr reload --target dev --trial exp-01

# 以后需要撤销此次发布时执行
hr rollback --target dev
```

只有一个本地服务时可省略 `--target dev`。直接运行 `hr reload` 会验证并发布当前差异。回滚只改变运行中的版本，编辑区的代码仍保留。[第一次使用、结果判断和失败处理](docs/USAGE.zh-CN.md)

## 设计理念

产品服务于递归自我改进（RSI）。我们关心一次优化从保存到得出可信结论需要多久、消耗多少 NPU 时间，以及 Agent 需要做多少次判断和操作。热加载引擎可以独立使用，自动实验复用同一条更新路径。

**架构经历了三次调整。** 为避免引擎退出时丢失控制入口，我们将控制进程独立出来。为支持跨文件、跨进程的一轮优化，我们用 Diff、Resolver、Executor 统一处理整份变更。为减少框架升级带来的逐算子适配工作，我们把依赖分析扩展到运行中的对象、JIT 调用链和计算图，按资源的实际状态决定哪些能复用、哪些要重建。[查看每次调整的原因、源码和限制](docs/EVOLUTION.zh-CN.md)。

```mermaid
flowchart TB
    A["Agent / 开发者"] --> B["hr CLI"]
    B --> C["Diff · 冻结完整变更"]
    C --> D["Resolver · 确认运行时依赖与影响范围"]
    D --> E["Executor · 协调切换、验证和恢复"]
    E --> F["API Server"]
    E --> G["EngineCore"]
    E --> H["Worker / NPU"]
    classDef input fill:#eaf2ff,stroke:#4276bb,color:#163459
    classDef core fill:#f0e5ff,stroke:#8652c6,color:#45256b
    classDef proc fill:#e5f7ee,stroke:#259665,color:#134e38
    class A,B input
    class C,D,E core
    class F,G,H proc
```

- **按完整任务更新。** 调度器、调用方和多个内核可以组成同一个候选。由引擎定位进程和对象，发现依赖不完整时拒绝整轮更新。
- **只重建失效的部分。** 同一段 Python 代码在图外可能只需替换函数体，在图内可能还要重编译或重捕。默认不替用户关闭特性，也不自动重启服务。
- **用证据决定是否保留。** 验证各参与者真实命中，移除临时探针后复测。语义不变的优化与原版比较，允许改变结果的优化可使用[独立启动新版的参考](docs/RESTART_EQUIVALENCE.zh-CN.md)。

## 改动如何生效

[原始 RFC #73184](https://github.com/vllm-project/vllm/issues/73184) 的 L0～L6 描述不同的更新成本。它们可以组合，Agent 无需手动指定等级。以当前服务返回的计划为准。

| 层级 | 目前可以做什么 | 边界 |
|---|---|---|
| L0 · Python | 发现函数和方法的实际使用者，更新部分已有对象与调用方，支持调度器和 Worker 联合修改 | 需要确认引用、函数签名与持久状态。构造逻辑和任意闭包没有通用迁移路径 |
| L1 · Triton | 更新内核、分块和辅助函数，追踪跨包调用和部分缓存执行器。已有多文件新增、融合、拆分与回滚案例 | 调用链必须可验证。默认请求不走目标分支时要提供[能命中的负载](docs/WORKLOAD.zh-CN.md) |
| L2 · 计算图 | 逐描述符验证录制和回放，检查主模型与 Draft 的图归属、旧程序和内存池。已在 `FULL_DECODE_ONLY` 下验证独立 PyTorch 调度入口 | 不保证已内联的 `forward` 能重编译。分段图恢复和连续重捕的主机内存增长仍需设备验证 |
| L3 · 原生算子 | 加载受信任的多入口扩展，支持同名本地 Triton 实现与原生入口切换，可联动重捕 | 制品需外部构建并审阅。校验 ABI 与驻留预算，回滚不强制卸载动态库 |
| L4 · 运行参数 | 在启动容量内调整并发、每步 token 预算、长预填充阈值和逻辑 KV 配额 | 逻辑配额不会扩大或释放物理 KV 池 |
| L5 · 温重启 | [设备驻留权重跨进程复用实验](docs/RESIDENT.zh-CN.md)已验证两个真实投影层 | 整模温重启尚未接入托管命令 |
| L6 · 拓扑 | 有[并行布局独立实验](docs/L0-L6.md) | 在已有 TP、DP 组上更新代码和在线调整并行拓扑是两项不同能力 |

新增的缓存执行器、多图归属和跨版本切换路径已覆盖 CPU 测试。参见[跨层更新时检查什么](docs/JOINT.zh-CN.md#跨层更新时检查什么)和[离线覆盖范围](docs/EVOLUTION.zh-CN.md#如何衡量进展)。已有 Qwen4-35B-A3B 单机 TP2、DP2 和 DP2 加专家并行的部分实测。多机、P/D 分离和其他特性组合仍需按部署验证。尚无所有配置下的零开销保证。

## 按任务查文档

| 我要做什么 | 从哪里开始 |
|---|---|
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
