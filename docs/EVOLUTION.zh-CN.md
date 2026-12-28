# 热加载架构如何演进

[首页](../README.md) · [核心设计理念](PRINCIPLES.zh-CN.md) · [进程与事务](ARCHITECTURE.zh-CN.md) · [下一步](ROADMAP.zh-CN.md)

**目标是缩短 Agent 从保存源码到获得可信实验结论的时间。** 一轮实验结束时，Agent 应能回答哪些进程执行了新版、结果是否正确、性能是否改善、原服务是否恢复。下面按设计决策回顾演进。提交号用于定位实现，L0～L3 表示可组合的更新能力。

## 第一轮 · 将控制进程与引擎分开

早期原型把更新入口放在推理引擎内部。引擎退出时，进程内的控制入口、对象引用和临时状态随之消失。一次涉及进程重建的更新很难继续核对结果。

从托管实现 `1c24594` 开始，`hr serve` 在推理进程之外维护控制入口。[控制器](../vllm_ascend_hotreload/managed/controller.py)管理会话、候选、操作意图和回执。实际绑定、设备操作和验证仍由持有对象的进程完成。业务请求沿用 vLLM 原有入口。

**边界**　进程退出后，旧的 Python 引用和设备句柄已经失效。新进程需要重新确认身份和基线。独立控制进程本身无法保证任意引擎重启后自动续接事务。

## 第二轮 · 以一次完整修改为单位

一次融合优化可能同时新增内核、移除旧调用、修改 Python 启动函数，还要更新调度器。逐文件发布会暴露不兼容的中间状态。为此，命令入口（`7feb88c`）、多文件联合更新（`cc5adc7`）和调度器与 Worker 联合更新（`8ae7ed6`）逐步统一到同一个流程。

```mermaid
flowchart TB
    A["Agent 保存完整修改"] --> B["Diff · 冻结源码和制品快照"]
    B --> C["Resolver · 确定参与进程、依赖和失效资源"]
    C -->|依赖不完整| X["报告阻塞项，保留当前版本"]
    C -->|计划可执行| D["Executor · 暂停接单、排空、准备、切换"]
    D --> E["验证真实命中、结果和资源，移除探针后复测"]
    E -->|通过| F["按命令保留或恢复"]
    E -->|失败| G["恢复旧版并复验"]
    G -->|恢复未确认| H["保持隔离"]
    classDef plan fill:#eaf2ff,stroke:#4276bb,color:#163459
    classDef run fill:#e5f7ee,stroke:#259665,color:#134e38
    classDef issue fill:#fff0d9,stroke:#d69735,color:#593712
    class B,C plan
    class D,E,F run
    class X,G,H issue
```

| 模块 | 要回答的问题 | 产物 |
|---|---|---|
| [Diff](../vllm_ascend_hotreload/managed/restart.py) | 当前版本到候选版本改了什么 | 冻结的文件内容、变更类型和摘要 |
| [Resolver](../vllm_ascend_hotreload/managed/definition_plan.py) | 谁持有旧实现，哪些资源受影响 | 需要修改、暂停和验证的参与者，重建及恢复要求 |
| [Executor](../vllm_ascend_hotreload/live/transaction.py) | 能否一致地切换并恢复 | 各参与者的执行证据、验证结果和最终状态 |

`hr reload --dry-run` 查看计划。`hr try` 用同一套更新能力试跑并恢复。`hr reload --trial ID` 在核对会话、版本和快照后保留候选。`hr rollback` 撤销运行时发布，保留编辑区源码。

## 第三轮 · 从预登记调用点扩展到运行时依赖

早期 Triton 路径用[适配表](../vllm_ascend_hotreload/triton_variants/__init__.py)登记模块、内核、调用入口和验证方式，再检查运行中是否匹配。函数改名、跨文件移动或增加第二个调用方，都可能使既有适配失效。该路径仍为部分已知站点服务。

运行时对象发现始于 `cd2e4d9`。联合解析在 `cc5adc7` 引入，`daf73d9` 进一步补充依赖索引、可逆引用绑定、图描述符与原生制品驻留管理。新路径根据运行中可观察的对象和能力生成计划，减少对具体文件布局的依赖。框架内部接口和生命周期边界仍需随上游变化验证。

### 只改一个 Triton 辅助函数，为什么两个内核都要重建

```mermaid
flowchart TB
    M["Model.forward"] --> D["Python D"]
    R["Runner.execute_model"] --> E["Python E"]
    D --> B["Kernel B · 重建"]
    E --> C["Kernel C · 重建"]
    B --> A["共享 JIT 函数 A · 唯一源码修改"]
    C --> A
    classDef jit fill:#e5f7ee,stroke:#259665,color:#134e38
    class B,C jit
    style A fill:#fff0d9,stroke:#d69735,color:#593712
```

1. **识别变更。** [源码分析](../vllm_ascend_hotreload/managed/changes.py)比较前后语法树，识别 A 的 JIT 声明。Worker 在已加载模块中按对象身份、导入别名和字节码名称查找候选调用方。
2. **补全依赖。** [依赖索引](../vllm_ascend_hotreload/live/dependencies.py)找到 B、C 和 Python 入口 D、E。解析器补入未修改的相关源码核对调用关系。B、C 可能内联了旧 A，需要重建。D、E 进入验证范围，只有仍指向旧对象的绑定才需要改写。
3. **判断图影响。** [调用路径分析](../vllm_ascend_hotreload/live/reachability.py)结合实际对象检查初始化、模型前向和推理步骤。D 从模型前向可达，按可能影响图处理。若 E 仅从普通步骤可达，则无需单独为它重捕。若两条路径都能到达 E，则按图相关处理。实际是否重捕还取决于 Worker 持有的图及编译边界。
4. **核实执行。** [临时探针](../vllm_ascend_hotreload/live/joint.py)确认 B、C 的非预热发射、旧实现调用数和编译产物标识。涉及设备图时还要核对录制和回放。A 被内联时没有单独的发射次数。调用关系只能预测影响范围，实际命中需要执行证据。

可对照[共享辅助函数测试](../tests/test_joint_revision.py)、[引用恢复测试](../tests/test_live_bindings.py)与[多图测试](../tests/test_graph_runtime.py)。

## 哪些资源要保留，哪些需要重建

| 层级 | 更新动作与恢复方式 | 仍存在的问题 |
|---|---|---|
| L0 Python | 优先保留函数身份。对象替换时检查已有引用，按修改位置保存旧值，回滚前核对所有权 | 构造函数的副作用、任意对象结构和持久状态迁移仍缺通用方案 |
| L1 Triton | 按实际平台绑定追踪跨包调用，重建内联依赖和特化，隔离可识别的预热缓存。能观测 KDA 式直接执行器 | 未知注册协议、构造阶段衍生的持久状态、逃逸的执行器仍需单独分析 |
| L2 ACLGraph | 核对图对象、分段回调顺序、捕获计划及池共享关系。按可证明的归属检查录制，逐描述符验证回放 | 共享层或归属不明时扩大验证范围。分段图恢复与连续重捕的主机内存增长仍需设备复验 |
| L3 Ascend C | 按摘要复用已审阅的单文件扩展，支持多个入口和同名本地 JIT 与原生入口的连续切换 | 构建仍需外部流程。已加载映像继续占用驻留额度，达到上限需重建 Worker |

**录制和回放的范围不同。** 例如，主模型和 Draft 各有两张图。若目标只属于主模型，[录制校验](../vllm_ascend_hotreload/live/graph.py)要求两张主模型图都命中新代码，两张 Draft 图均未误用新代码。四张图仍须各自回放。主模型与 Draft 共用接收者或存在其他图所有者时，仍按完整范围验证。重捕要求 `TASK_QUEUE_ENABLE=0`，分段和混合图的图内重捕还需实验开关 `RSI_LIVE_EXPERIMENTAL_SEGMENTS=1`。编译器已内联的普通模型函数可能需要先重编译。

## 如何衡量进展

在 vLLM-Ascend 源码快照 `757d219` 上，用下列命令可在内存中逐个模拟修改显式 Triton 定义。

```bash
python -m tools.triton_coverage /path/to/vllm_ascend --check-plans > coverage.csv
```

该快照中有 323 个显式 Triton 定义。每次只在内存中给一个函数体追加 `pass`，用真实规划器分析依赖。旧版能为 313 个生成联合计划，本轮能为 316 个生成计划。剩余 7 个在本仓内缺少发射入口，涉及 Mamba、Thinking Budget 和 DFlash。可从 CSV 的 `binding_sites` 查找平台注册或赋值位置，再由运行中的 Worker 核查实际调用方。

离线计划只能说明源码路径可解析。它不证明内核编译、真实发射、图回放或性能收益。跨仓别名、共享执行器、主模型与 Draft 分图验证、原生入口连续切换已覆盖 CPU 测试。见[联合更新与资源回收](JOINT.zh-CN.md#跨层更新时检查什么)。

历史 Qwen4 TP2 实验已覆盖部分图外融合、拆分和跨层联合更新。新版本需要按[真实任务验证方法](RSI-COVERAGE.zh-CN.md)复测。跨版本、多机、P/D 分离和无改动时的性能一致性都需要各自的实测证据。
