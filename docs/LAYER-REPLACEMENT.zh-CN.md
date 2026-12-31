# 把一层的 60 个算子融合成 5 个

先确定能整体切换、验证和恢复的入口。例如 `Layer.forward` 的输入输出约定保持一致，内部把 60 次发射改成 5 次。工具需要知道哪些调用者、实现、资源和图必须一起变化。旧算子与新算子之间无需提供配对表。

| 优化动作 | 实际切换范围 | 需要保留的内容 |
|---|---|---|
| 同名内核修改 | 新实现及引用它的调用点 | 可回滚的旧实现、其他特化的合法使用者 |
| 60→5 融合或 5→60 拆分 | 层入口、跨文件导入、启动函数、内核和依赖这些调用的图 | 原版本、其他路径仍引用的共享实现 |
| 仅小批量启用融合 | 修改分支并更新相关图，分别核对各形状的发射记录 | 大批量仍使用的 60 个算子 |
| Triton → Ascend C | 入口绑定、受信任的 Host 和设备程序、相关图 | 未替换路径和可复用的 Host 映像 |

## 从修改到结论

在 `hr serve` 登记的工作区内保存所有相关文件，保持启动时的 Git 基线。Agent 可以直接运行 `hr try`。下面把操作分开，便于查看每一步。

```bash
hr reload --dry-run
hr try --benchmark 0
hr try
hr reload --trial "$TRIAL_ID" --require-gain
hr rollback
```

- `--dry-run` 预览范围。`--benchmark 0` 只做功能验证，日常用默认 `hr try` 同时测性能。每次试跑成功后自动恢复到试跑前的服务版本，保留编辑区。
- 需要发布时，将有收益的试跑返回的 `trial_id` 赋给 `TRIAL_ID`。命令行摘要也会给出可直接执行的 `apply` 和 `undo` 参数。若源码、进程或已有绑定已发生变化，需要重新验证。
- A 已发布、B 试跑、C 再试跑可以连续进行。若 A→B 已经正式发布，试跑 C 后先恢复 B，随后执行 `hr rollback` 才会回到 A。

## 怎样判断一整层确实换了

1. **冻结修改。** [Diff 和联合规划](../vllm_ascend_hotreload/managed/changes.py)对同一份工作区差异分析新增、删除和改名，保留启动基线、构建输入和调用者摘要。
2. **找活对象。** [Resolver](../vllm_ascend_hotreload/managed/definition_plan.py)向 API、EngineCore 和 Worker 查询实际对象、别名和引用。同一模块的多个定义在一次查询中共享遍历结果。重新发布试跑版本时再查一次。清单不完整时拒绝切换。
3. **切换与捕图。** 在原来的暂停窗口内核对各 Worker 资源预算，准备候选，切换绑定。按已有图计划重捕受影响范围。无需清空进程中全部 Triton 缓存。没有完整依赖证据时不能跳过捕图。
4. **核对执行。** 查看 `coverage` 和 `canary_match`。已选中的融合阶段都要有执行证据。若确认某个新增 Triton 分支未被选中，单列在 [`unexercised`](RUNTIME-RELOAD.zh-CN.md#区分版本切换与分支覆盖) 中，该分支的收益仍然未知。对私有 Triton 程序检查实际选择的编译实例，对 Ascend C 检查加载和调用记录。图模式还要核对录制与回放。逐项检查原输出和 logits，使用 `hr try --full` 查各 Worker 的证据。
5. **恢复与回收。** 先确认原有调用和图恢复，再处理退出版本独占的程序。`baseline_restored` 表示恢复验证，`device_programs.retired.private_status` 描述本轮程序释放，`performance.verdict` 给出性能结论。[三者分别判断](DEVICE-PROGRAMS.zh-CN.md)。

## 为什么换完算子还要换图

`forward` 逐次运行时，下一次调用就能看见新的绑定。已经录制的 ACLGraph 则保存了设备任务及其依赖，回放时可以跳过这段 Python。即使同名 Python 函数已经更新，旧图也可能继续发射原来的 60 个算子。

```mermaid
flowchart TD
    A["冻结整份改动并定位运行中的使用者"] --> B["暂停接单、排空、记录基线"]
    B --> C["准备候选并检查所有 Worker 的绑定和资源"]
    C --> D["切换入口<br/>原有 60 次发射 → 新的 5 次发射"]
    D --> E{"该路径进入已录制的图吗？"}
    E -->|图外| F["验证新版直接调用"]
    E -->|图内| G["同步各卡，释放或隔离旧图<br/>更新图内存池"]
    G --> H["按已有形状和分段重捕<br/>核对录制与回放"]
    F --> I["核对输出和 logits<br/>撤除临时探针，再验证一次"]
    H --> I
    I -->|发布成功| J["保留新版，恢复接单"]
    I -->|试跑结束或验证失败| K["恢复原入口<br/>图内路径重捕或接回原图"]
    K --> L["验证恢复，按所有权回收程序"]
    style D fill:#e5f7ee,stroke:#259665
    style G fill:#f0e5ff,stroke:#8652c6
    style H fill:#f0e5ff,stroke:#8652c6
    style K fill:#fff0d9,stroke:#d69735
```

### 算子切换

| 类型 | 代码路径 | 做了什么 |
|---|---|---|
| Python 调用方 | [Definitions.install / seal / restore](../vllm_ascend_hotreload/live/definitions.py) | 核对函数签名、已有代码和对象。保留原函数身份，在可兼容的定义上替换 `__code__`，让已保存的绑定方法也看到新函数体。封存时撤掉临时探针 |
| 跨文件依赖 | [Joint.install / restore](../vllm_ascend_hotreload/live/joint.py) | 准备新声明、处理导入与执行器的引用，保存每个要写入的位置及其前值，以便逆序恢复 |
| Triton | [JIT 接入](../vllm_ascend_hotreload/live/triton_programs.py) · [实际发射选择](../vllm_ascend_hotreload/live/paths.py) | 对变更依赖链创建新对象，由 Triton 复用或编译实际需要的特化。核对 `BatchKernel` 本次使用的变体。只加载、只预热、返回别的 JIT 的缓存实例都不能单独证明候选命中 |
| Ascend C | [NativeBuilder](../vllm_ascend_hotreload/managed/native_build.py) · [Revision.bind](../vllm_ascend_hotreload/live/programs.py) | 暂停前构建并冻结原生制品。`program-v1` 复用相同的 Host 映像，用 `aclrtBinaryLoadFromData` 加载设备程序，`aclrtBinaryGetFunction` 取得函数句柄，新入口把句柄交给 Host 启动器 |

### 图切换

1. [Worker 分类](../vllm_ascend_hotreload/live/worker.py)检查实际入口和运行中的图计划。[GraphInventory](../vllm_ascend_hotreload/live/graph_runtime.py)收集管理器、完整图与分段图的描述符、程序引用和图池。只看 batch size 会漏掉形状相同但归属不同的图。
2. [Graphs.prepare_recapture](../vllm_ascend_hotreload/live/graph.py)先复核图对象、描述符、捕获计划、图池及释放和捕获能力。依赖不明或无法验证图退出时阻止操作。图外路径跳过设备图切换。
3. 在已排空的 Worker 中同步设备和相关进程，按框架能力调用 `release_graphs()` 或兼容的完整图 `reset()`，复用 `AclGraphSleepWakeupManager` 清理图状态。确认旧图没有残留引用，复用 `_renew_graph_pool` 更新图池，按原计划调用 `capture_model()` 或兼容入口。默认按管理器成组重捕，不进行图内单节点指针改写。
4. [事务验证](../vllm_ascend_hotreload/live/transaction.py)分别检查录制时的目标入口、各形状的调用路径和实际回放。录制证据可限定到相关图的所有者，回放仍核对完整清单。模型权重、KV 存储和通信组的运行时标识也要与基线一致。
5. 图内试跑通常需要两次捕获，切换候选一次，恢复父版本一次。[可选原图保留](../vllm_ascend_hotreload/live/graph_checkpoint.py)只在设置 `RSI_LIVE_TRIAL_GRAPH_MIN_FREE_MIB`、所有 Worker 同意、有足够空间且符合隔离的 V2 完整图等条件时生效。新图使用独立池，恢复时仍须检查原图回放。

试跑中途失败时走撤销路径。无法确认恢复一致时，服务保持隔离，等待处理。不能把未恢复服务和资源已停止执行但仍暂时驻留混为一谈。

## 本地复现

```bash
python -m unittest tests.test_layer_flow tests.test_layer_replacement tests.test_module_inventory
python -m unittest tests.test_native_only tests.test_resource_budget tests.test_revision_resources
```

CPU 仿真使用真实的命令参数解析、工作区快照、签名计划、受控切换和回滚。传输、推理、编译器、设备驱动和捕图使用替身。Windows 上管理回执保存在内存。下表只说明这些代码路径在模拟场景下的行为。

| 场景 | 观察结果 |
|---|---|
| 跨文件 60→5 | 196 项声明和入口变化组成一个签名计划。运行时查询由 62 次减为 3 次，逐条和批量计划相同 |
| 原地改动 60 个入口 | 查询由 61 次减为 2 次，保留各入口独立的验证记录 |
| 5→60 再撤销 | 试跑后恢复已发布的融合版本，撤销发布后恢复最初对象和图 |
| 改错 1 个融合算子 | 模拟生成 token 不变，logits 变化触发拒绝，恢复后可立即重试 |
| 60 个 Triton → 5 个原生程序 | 通过登记调用补丁完成替换。第 3 个加载过程中出错时，已加载的 3 个程序都被回收，下一次能够试跑 |

查询数按一次解析经过的 `source_targets` 请求计算。长名字可能触发分包。实际通信量取决于部署拓扑，查询数不能换算成推理或热加载耗时。

## 适用边界

自动解析仍受签名包大小、具体接收位置、实际调用覆盖和已支持图管理方式约束。60 个旧内核与 5 个新内核不等于 65 个接收位置，很多层只需要切换一个 `forward`。若同时变更权重布局、不可迁移的持久状态、进程组、全局算子注册或任意动态库 ABI，需要单独的重建或迁移支持。当前会返回阻塞原因，不能把一次未验证的切换算作成功。
