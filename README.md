# vLLM-Ascend Hot Reload

**Agent 修改源码后，用一次 `hr try` 检查新代码是否执行、输出是否正确、性能有没有改善、原服务是否恢复。** 适用于在昇腾上开发和优化 vLLM 与 vLLM-Ascend。

[快速开始](#先跑通一轮) · [设计理念](#设计理念) · [能力总览](#能力总览) · [联合实测](#联合实测) · [共建指南](#共建指南) · [架构演进与已知问题](docs/EVOLUTION.zh-CN.md) · [使用指南](docs/USAGE.zh-CN.md) · [架构与进程](docs/ARCHITECTURE.zh-CN.md) · [Python 与算子联合更新](docs/JOINT.zh-CN.md) · [历史 PR 与验证方法](docs/RSI-COVERAGE.zh-CN.md)

> 当前版本面向隔离的 Linux 开发服务。更新期间会暂停接单。候选代码在推理进程内执行，只使用可信的编辑区和制品。没有经过 `hr serve` 启动的服务需要先按下面的方法启动一次。

## 设计理念

我们为递归自我改进（RSI）设计热加载。我们同时关注开发者解决一类新问题的成本，以及 Agent 从保存代码到拿到可信结论所需的时间和 NPU 资源。

### 研发效率 · 用最短的时间交付可用能力

从第一性原理出发，借鉴马斯克的五步工作法。以一次算子融合为例，先问清楚哪些旧资源会让新版无法生效，再决定需要写多少代码。

1. **质疑需求**　从真实的模型优化 PR 或失败实验出发，明确要改变的行为和验证方法。
2. **删除冗余**　删除无用步骤、过早抽象和重复适配。多个模型共用 JIT 内联机制时，优先解决一次调用方发现问题。
3. **简化架构**　Diff 冻结完整改动，Resolver 判断影响范围，Executor 执行更新、验证和恢复。
4. **快速迭代**　先跑通一份真实改动，再用第二个模型、部署或失败案例检验机制能否复用。
5. **自动化**　把稳定的验证步骤做成回归测试，用历史 PR 和 Agent 实验持续发现缺口。

### 使用效率 · 将复杂性收敛到引擎内部

**Agent First、极简接口、自动决策。** Agent 提供完整修改和能命中目标的负载。引擎负责定位进程与引用、判断编译缓存和计算图是否失效，并用结构化 JSON 返回执行证据、失败原因和恢复状态。

| 核心操作 | 作用 |
|---|---|
| `hr serve -- vllm serve ...` | 托管启动，保留原生启动参数。下方示例指定服务名和源码编辑区 |
| `hr reload` | 自动分析、验证并发布修改。加 `--dry-run` 只查看计划 |
| `hr try` | 试跑候选，校验精度、评估性能并尝试恢复。用 `--benchmark 0` 跳过性能测试 |
| `hr rollback` | 撤销运行时发布，保留编辑区源码 |

热加载引擎可独立使用。自动实验复用同一条更新路径，Agent 无需手选 L0～L3 或逐个指定 Worker。

```mermaid
flowchart TB
    A["Agent / 开发者"] --> B["hr CLI"]
    subgraph HR["Hot Reload Engine"]
        direction LR
        C["Diff<br/>发现修改"] --> D["Resolver<br/>分析影响"] --> E["Executor<br/>执行更新与验证"]
    end
    B --> HR
    HR --> F["vLLM / vLLM-Ascend"]
    classDef input fill:#eaf2ff,stroke:#4276bb,color:#163459
    classDef core fill:#f0e5ff,stroke:#8652c6,color:#45256b
    classDef proc fill:#e5f7ee,stroke:#259665,color:#134e38
    class A,B input
    class C,D,E core
    class F proc
```

**按需发现、少量生命周期登记、严格验证。** 在初始化、推理步骤和捕图等关键边界记录必要信息。 只在发生变更时追踪相关依赖，尽量复用权重、KV 存储和通信组。更新时核对各参与者是否真正执行新版，移除临时探针后复测。依赖不完整时拒绝整轮发布，无法确认恢复时保持隔离。默认不关闭用户特性或自动重启服务。

**架构经历了三次调整。** 为避免引擎退出时丢失控制入口，我们将控制进程独立出来。为支持跨文件、跨进程的一轮优化，我们用 Diff、Resolver、Executor 统一处理整份变更。为减少框架升级带来的逐算子适配工作，我们把依赖分析扩展到运行中的对象、JIT 调用链和计算图，按资源的实际状态决定哪些能复用、哪些要重建。[查看每次调整的原因、源码和限制](docs/EVOLUTION.zh-CN.md)。

详见[产品原则与衡量指标](docs/PRINCIPLES.zh-CN.md)和[独立冷启动对照](docs/RESTART_EQUIVALENCE.zh-CN.md)。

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

## 能力总览

| 层级 | 核心能力 | 当前成熟度 | 主要共建方向 |
|---|---|---|---|
| [L0](#l0-python) | Python 函数热更新 | 🟢 较成熟 | 持久状态迁移、复杂引用 |
| [L1](#l1-triton) | Triton 算子热更新 | 🟢 较成熟 | 注册机制、缓存执行器 |
| [L2](#l2-aclgraph) | ACLGraph 热更新 | 🟡 部分成熟 | 多图依赖、重捕稳定性 |
| [L3](#l3-ascend-c) | Ascend C 原生算子热更新 | 🟡 部分成熟 | 制品构建、动态库生命周期 |

**如何阅读下表**　✅ 已有实现覆盖，🟡 有条件支持或仍需实机验证，❌ 尚无通用支持。成熟度反映当前研发判断。实机结论仅适用于对应版本、模型、负载和部署。各层的调用链和检查表列出贡献者需要覆盖的环节，已交付范围以功能状态及验证记录为准。

### L0 Python

优先保留原函数身份，让已有实例和已保存的方法引用继续生效。需要替换对象时，[运行时发现](vllm_ascend_hotreload/live/discovery.py)、[可逆绑定](vllm_ascend_hotreload/live/bindings.py)和[轻量依赖索引](vllm_ascend_hotreload/live/dependencies.py)共同定位引用并保存恢复所需的旧值。搜索范围有上限，进程内不常驻完整对象关系图。

<details>
<summary>展开查看 19 项功能与支持状态</summary>

| 功能 | 当前状态 |
|---|---|
| 修改普通函数体 | ✅ |
| 修改实例方法 | ✅ |
| 修改 `staticmethod` | ✅ |
| 修改 `classmethod` | ✅ |
| 新增、删除辅助函数 | ✅ |
| 新增、删除类方法 | 🟡 |
| 修改函数签名及调用方 | 🟡 |
| 修改跨文件 `import` | ✅ |
| 新增 Python 辅助模块 | ✅ |
| 修改运行时全局常量 | 🟡 |
| 修改已有装饰器 | 🟡 |
| 修改 `CustomOp` 实现 | 🟡 |
| 已有实例缓存的函数引用 | ✅ |
| 字典、列表、元组保存的引用 | ✅ |
| 闭包、默认参数、`partial` 引用 | ✅ |
| Scheduler 与 Worker 联合修改 | ✅ |
| 连续多轮不同源码修改 | 🟡 |
| 修改构造函数并迁移已有实例 | ❌ |
| 任意复杂类结构重建 | ❌ |

</details>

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

**如何判断路径**　[调用链分析](vllm_ascend_hotreload/live/reachability.py)结合源码、已加载的类、继承关系和对象字段，从初始化、`forward`、`capture_model`、`execute_model`、`sample_tokens` 等入口追踪依赖。同一函数可能同时被图内外调用。仅凭方法名或文件路径无法确认真实命中。

**当前限制**　[联合规划](vllm_ascend_hotreload/managed/changes.py)最多接受 8 个 Python 入口和 128 个变更绑定。连续更新最多保留 16 层，后续版本须覆盖前一版目标并保持绑定兼容，必要时先回滚。若在 `__init__` 中新增缓存，已有实例不会自动获得该缓存，单独切换 `execute_model` 可能无法安全执行。

### L1 Triton

共享 JIT 辅助函数改变后，引用它的多个内核可能都需要重建。即使调用方文件没有变化，规划器也会尝试将其纳入本轮验证。

<details>
<summary>展开查看 18 项功能与支持状态</summary>

| 功能 | 当前状态 |
|---|---|
| 修改 Kernel 计算逻辑 | ✅ |
| 修改 Grid、`BLOCK_SIZE` | ✅ |
| 修改 `num_warps`、`num_stages` | 🟡 |
| 修改 `constexpr` 和参数签名 | 🟡 |
| `do_not_specialize` | ✅ |
| `do_not_specialize_on_alignment` | ✅ |
| `triton.autotune` | 🟡 |
| `triton.heuristics` | 🟡 |
| 新增、删除算子 | ✅ |
| 多算子融合 | ✅ |
| 算子拆分 | ✅ |
| 公共 JIT Helper 联动重建 | ✅ |
| 跨文件 Kernel 依赖 | ✅ |
| Kernel 注册表 | 🟡 |
| JIT Warmup 对象 | 🟡 |
| 编译缓存联动失效 | 🟡 |
| Triton 与 Ascend C 相互替换 | 🟡 |
| 图内 Triton 更新 | 🟡 依赖 L2 |

</details>

#### Triton 的调用链与影响范围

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

**离线规划覆盖率为 96.9%。** 在 vLLM-Ascend 快照 `757d219` 的 145 个文件中，323 个显式 Triton 定义全部被识别。逐个模拟修改函数体时，313 个能生成联合计划。真实 NPU 热加载还需验证新内核发射、旧路径退出、精度和恢复。

| 未通过的机制 | 定义数 | 涉及场景 |
|---|---:|---|
| 平台 Kernel Override 注册 | 5 | Mamba、Thinking Budget、Logprob |
| 启动时模块属性替换 | 4 | Mamba、Batch Memcpy、DFlash |
| 直接调用已编译执行器 | 1 | KDA State Copy |

在仓库根目录运行[离线扫描工具](tools/triton_coverage.py)，可生成包含定义位置、候选依赖、规划结果和阻塞位置的逐项清单。

```bash
python -m tools.triton_coverage /path/to/vllm_ascend --check-plans > coverage.csv
```

### L2 ACLGraph

[图清单](vllm_ascend_hotreload/live/graph_runtime.py)可发现主模型、MTP、Draft 和 Encoder 等管理器，并区分相同 token 数的不同图。当前重捕要求 `TASK_QUEUE_ENABLE=0`。分段图和混合图的图内重捕还需显式启用 `RSI_LIVE_EXPERIMENTAL_SEGMENTS=1`，历史试验曾出现恢复后精度漂移。

<details>
<summary>展开查看 16 项功能与支持状态</summary>

| 功能 | 当前状态 |
|---|---|
| Eager 模式 | ✅ |
| `FULL_DECODE_ONLY` | ✅ 已有实机案例 |
| `FULL` | 🟡 |
| Breakable ACLGraph 图外修改 | 🟡 |
| Breakable ACLGraph 图内修改 | 🟡 实验性 |
| 混合图模式 | 🟡 实验性 |
| 自动发现多个 Graph Manager | ✅ |
| MTP 独立计算图 | 🟡 |
| Encoder 独立计算图 | 🟡 可发现，部分阻塞 |
| 相同 Token 数的不同图描述符 | ✅ |
| 自动判断是否需要重捕 | 🟡 |
| 完整图重新捕获 | ✅ 已有实机案例 |
| 旧图独立保留与快速切换 | ❌ |
| `TASK_QUEUE_ENABLE=1` 下重捕 | ❌ |
| Static Kernel、SuperKernel 联动 | 🟡 |
| 任意子图局部重捕 | ❌ |

</details>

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

修改原生源码后，先通过[外部构建流程](docs/USAGE.zh-CN.md#在开发服务运行时编译并试用-ascend-c)生成可信的 `.so` 和制品清单。Worker 校验制品摘要和 ABI，再切换兼容入口。

<details>
<summary>展开查看 17 项功能与支持状态</summary>

| 功能 | 当前状态 |
|---|---|
| 动态加载 `.so` | ✅ |
| 制品 SHA-256 校验 | ✅ |
| ABI 校验 | ✅ |
| 已有原生算子替换 | 🟡 |
| 新增原生算子 | 🟡 |
| 删除原生算子调用 | ✅ |
| PyBind 扩展 | 🟡 |
| Python → Ascend C | 🟡 |
| Triton → Ascend C | 🟡 |
| Ascend C → Triton | 🟡 |
| 修改 Tiling 参数 | 🟡 |
| 原生算子与 Python 联合修改 | ✅ 兼容入口 |
| 原生算子与图重捕联动 | ✅ 已有实机案例 |
| 自动编译 Ascend C 源码 | ❌ 通用能力缺失 |
| 动态库安全卸载 | ❌ |
| 任意 CANN 算子包替换 | ❌ |
| 任意 `torch.ops` 注册重建 | ❌ |

</details>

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

**驻留预算**　回滚会恢复旧入口，已加载的动态库可能继续驻留。每个 Worker 的 [HC 与联合扩展](vllm_ascend_hotreload/live/extensions.py)共用 8 个映像额度，另一类 [Tensor 原生制品](vllm_ascend_hotreload/live/native.py)上限为 16 个。持续引入新制品可能耗尽额度，需要重建 Worker。

### 其他层级

| 层级 | 当前进展 | 边界 |
|---|---|---|
| L4 · 运行参数 | 在启动容量内调整并发、每步 token 预算、长预填充阈值和逻辑 KV 配额 | 逻辑配额不会扩大或释放物理 KV 池 |
| L5 · 温重启 | [设备驻留权重跨进程复用实验](docs/RESIDENT.zh-CN.md)已验证两个真实投影层 | 整模温重启尚未接入托管命令 |
| L6 · 拓扑 | 有[并行布局独立实验](docs/L0-L6.md) | 在已有 TP、DP 组上更新代码和在线调整并行拓扑是两项不同能力 |

已有 Qwen4-35B-A3B 单机 TP2、DP2 和 DP2 加专家并行的部分实测。多机、P/D 分离和其他特性组合仍需按部署验证。尚无所有配置下的零开销保证。

## 联合实测

以下为本轮架构重构前的 **Qwen4-35B-A3B 单机 TP2** 实验记录。数据用于说明已跑通的路径和待复测的风险，不代表当前版本在其他部署上的性能。最近另有 29 项针对性 CPU 检查通过，尚未在新版上重跑这些 NPU 实验。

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

优先从[研发计划](docs/ROADMAP.zh-CN.md)选择一个真实阻塞案例。提交 PR 时建议附上框架版本、模型与并行配置、最小变更、触发负载、预期结果和脱敏后的回执。请区分离线规划、CPU 模拟和 NPU 实测。涉及多进程时，说明哪些进程命中新版、失败后如何确认恢复。欢迎提交能稳定复现问题的失败用例。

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
