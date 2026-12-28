# Verifier 使用与故障处理

## 用途与判定范围

| 场景 | 触发条件 | 可以据此判断的事 |
|---|---|---|
| OFF | 正常推理 | 不为验证注册逐 Token 回调。热替换后的必要分发和原服务接入控制仍在 |
| LIGHT | 托管服务上受支持的 Python、Triton 修改及关联 ACLGraph | 本次变更在所需 Rank、接收实例和图上确实命中，指定短样本与父版本的 Token 一致，临时观察已退出 |
| FULL | 独立研发服务及离线对照 | 逐对象正反例、完整版本的冷启动等价性、插件对照、精度和性能回归 |

`hr try` 默认不压测。同一个关闭接入窗口内安装候选、验证、恢复父版并复验，最后恢复接单。`hr reload` 验证并发布一次，`hr rollback` 撤销最近一次运行时发布。两条命令各自有独立的关闸区间。磁盘编辑区始终由开发者管理。

```bash
hr reload --target dev --dry-run
hr try --target dev --request-id experiment-01 --full
# 在确认试验通过并且需要保留候选时执行
hr reload --target dev --trial experiment-01 --request-id publish-01 --full
# 确需恢复上一个服务版本时执行
hr rollback --target dev --request-id revert-01 --full
```

`--full` 只控制输出。若需要短性能筛选，用另一个请求 ID 显式运行 `hr try --benchmark 3`。要得到完整验收结论，请使用独立 FULL 流程。要重试同一操作，请使用原始参数、同一目标、`--session`、`--expected-revision` 与相同的 `--request-id`。不要通过换 ID 重试未知状态的写入。

## 验证一次修改

Diff 冻结输入，Resolver 提供改动目标与图依赖。Executor 负责关闭接入、排空、安装、重捕、提交或逆向恢复。Verifier 负责选择样本、核对每个参与者的执行证据和输出、确认清理及恢复结果。对无法确认的状态，Executor 隔离服务。

- L0 在可用时使用 CPython 的局部入口事件，绑定代码、命名空间和具体接收实例。回退到临时函数包装时，在移除包装后再验证一轮。
- L1 在本次所需的终端 JIT 发射处核对目标、实际分块、特化标识和执行阶段。只有预热、编译或包装函数调用不足以通过。排名内核还会校验选中 Token 的排名。
- L2 复用重捕时的逐图记录。完整解码图还要在验证窗口观测对应图程序的实际回放。按图描述符组织必需批次。图外场景不因服务启用了图模式而额外遍历全部批次。
- 默认图外用一个短输入生成 1 个 Token。解码回放需要第二个 Token。离线索引可以指定有命中记录的其他样本。每条请求最多生成 3 个 Token。完整 Logits、数据集、独立重启、主动故障与压测均不进入默认 LIGHT。
- 控制器收齐同一事务全部参与者的证据并确认清理。没有命中时只允许一次有针对性的补测，且需要更新前已知的可信参考。错参数、错误输出或过期证据不能用重试覆盖。

### A5 上的解码图

- `FULL_DECODE_ONLY` 是推理时的计算图配置。服务仍使用 LIGHT。更新图外采样算子时只请求必要的分值，不进行解码图重捕。
- 模型内变更需要重捕时，先释放旧图并核实每个旧对象的弱引用。单管理器的完整图已经释放时优先回收新生代对象。仍有旧图、存在分段图、管理器复杂或到达第 32 次重捕的整数倍时执行完整回收。旧引用未消失则禁止更新图池。
- 每个图描述符都需要录制和真实回放证据。A5 的 GDN 分支在预填充时调用 Triton，在符合条件的解码图中改用融合门控。此时要求每个 Rank 的每张图逐层确认 `A_log` 对应的实际融合调用，校验门控、Beta 激活及偏置，并单独校验预填充时的新 Kernel、`ROWS` 和 Token。任意一层缺失均不能放行。临时观察器随录制退出。
- 支持 `sample.log_softmax` 的源码 JIT 更改，限定在已知发射点且签名完全兼容。此站点不提供内置变体。旧版 GDN 的固定 Sigmoid 签名和带 `OUTPUT_RAW_BETA` 的签名分别校验。

## 如何判断恢复

| 返回值 | 处理 |
|---|---|
| `TRIAL_RESTORED` | 试跑与恢复均已确认，公开版本未变化 |
| `COMMITTED` | 已发布。用原会话和返回版本跟踪后续回滚 |
| `ROLLED_BACK` | 上一版行为已复验。公开版本单调递增，比较 `restored_revision` 和目标回执 |
| `REJECTED` | 先检查拒绝发生在安装之前还是之后。发生写入时，检查 `verification.recovery`、`active_version` 和恢复证据 |
| `RECOVERY_REQUIRED` 或 `QUARANTINED` | 保留回执、日志和最后一次确认的版本。停止发版及自动重试，保持流量隔离。用独立干净实例恢复已知版本，通过验证后再接入 |

每个已发布层单独保护父版的样本、目标、参数和资源标识。撤销失败时，需回到发起撤销前仍在运行的那一版。代码身份、参与者、图、执行证据、Token 或清理状态任一无法确认，均不能宣告恢复成功。

托管的 `hr serve` 默认保留 256 个排队名额，等待上限 90 秒。变更前排空已经接收的请求，关闸期间的新请求在配额和客户端超时范围内等待。隔离状态会返回 HTTP 503。首次操作前请结合到达速率设置 `--queue-capacity` 和 `--queue-timeout`，并让调用方保留业务请求的幂等标识。服务端的热加载事务 ID 仅保证同一管理操作的幂等性。

保证范围限于受支持的可逆修改、正常设备和有界接入队列。只运行可信候选。禁止修改权重、外部持久状态或进行不可逆 I/O。静态检查和张量版本号只能拦截部分写入，推理张量可能没有版本号。独立 A5 恢复验收分块读取所有命名参数，按 Rank 比较字节摘要。普通 LIGHT 不复制整个模型。KV 内容、前缀缓存、图地址、内部分代和编译缓存可以变化。设备故障、进程崩溃、队列超限和任意副作用不在无损保证内。

## 设置和缓存

环境变量在启动服务前设置。OFF 仅描述没有验证事务的服务状态，不能作为跳过门禁的选项。

| 选项 | 含义 |
|---|---|
| `ASCEND_HOTRELOAD_VERIFICATION` | 默认 `light`。专用验收服务可用 `full`。自定义 workload、批准冷目标、外部参考或配对运行沿用相应强验证 |
| `ASCEND_HOTRELOAD_VERIFIER` | JSON 对象，包含 `accuracy` 和 `budget`。默认严格，预算按包含副本的请求集计算 |
| `ASCEND_HOTRELOAD_LIGHT_INDEX` | 指向本部署 FULL 导出的 `index.json`。索引只提供样本提示，每次仍需真实执行 |
| `ASCEND_HOTRELOAD_LIGHT_PROFILE` | 可选部署摘要。建议包含本地模型、镜像和未通过包版本体现的运行栈修改，采集和使用索引时要一致 |
| `ASCEND_HOTRELOAD_LIGHT_CACHE` | 默认 128 个短样本，设置为 0 关闭复用，仍保留当前发布链上的父版恢复点 |
| `ASCEND_HOTRELOAD_TIMINGS=1` | 按事务附带额外计时。性能对照组需同时启用，不采集普通推理 |
| `ASCEND_HOTRELOAD_FULL_FIXTURES=1` | 只给独立的 FULL 试验服务使用。开启受限的映射采集并禁止正式发布 |
| `RSI_LIVE_AUDIT_WEIGHTS=1` | 允许专用验收服务显式读取参数内容。耗时且占用接入窗口，默认关闭 |

```bash
export ASCEND_HOTRELOAD_VERIFIER='{"accuracy":{"mode":"tolerant","atol":0.00001,"rtol":0.00001},"budget":{"seconds":180,"recovery_seconds":180,"requests":256,"tokens":65536}}'
```

容差只用于支持该策略的数值验收。生成 Token 始终要求完全一致。浮点检查使用逐值 `abs(actual-reference) <= atol + rtol*abs(reference)`，拒绝非有限值。单独的 `hr verify` 从验收配置读取策略。

缓存命中要求模型和采样配置、运行栈、实例、父版本、参与进程、图入口与代次、资源、调度设置、样本和副本数一致。每条凭据最多使用 32 次或 600 秒。一次已核实恢复会产生新的凭据。首次没有参考时先采集父版，候选输出永远不能作为自己的基线。发布时清空可复用缓存，保留独立的不可淘汰恢复点。拒绝并恢复时清空缓存。过期后重新采样若与已知父版输出冲突，则中止。

## FULL 的使用步骤

1. 预先冻结模型、运行参数、发布内容、短样本、完整精度请求集和性能阈值。参考 [A5 样例](../benchmarks/acceptance/a5.json) 与 [AISBench 输入](../benchmarks/acceptance/requests.jsonl)。这里的工作负载和等价修改用于验收工具。真实业务版本需要替换相应的输入、变体、期望值和数据摘要。
2. 在独立的 TP2 试验服务上设置 `ASCEND_HOTRELOAD_VERIFICATION=full` 和 `ASCEND_HOTRELOAD_FULL_FIXTURES=1`，用 `hr serve` 启动。使用新的干净编辑目录或已核对的基线，保持服务进程从已安装的原始包导入。分别执行 Eager 和完整解码图采集。目录需可写且未有同名结果。
3. 对现场启用的内核，FULL 在合成输入窗口中观察真实调用和终端发射，取全部 Rank 的命中交集，生成 `functions/index.json`。从磁盘清单、导入状态、真实命中到实际修改通过是四个不同阶段。只有通过了对应变体的试验才能认定该修改类型受验。未触发对象和缺少安全变体的对象应单列。
4. 从新服务采集原生 V1、独立冷启 V2、插件 V1、热更新 V2、回滚 V1。最后三个角色必须属于同一托管实例。插件效应比较原生与插件 V1，重启等价比较冷启与热更新 V2，恢复比较原始与回滚后的插件 V1。采集时逐一核对进程、版本、配置、文件摘要和输入。精度请求固定种子、贪心解码，比较每步 Token ID 与对齐的 top-k 对数概率，重复采样验证稳定性。
5. 每个角色的离线精度采集完成后，在相同服务上单独运行 AISBench。此时确认临时探针已经清理。测完后重新确认同一实例、接入状态与 Worker 身份。离线报告重读原始逐请求结果并复算阈值。均值和 P95 的热加载对照使用单独的 Agent Loop 脚本。

```bash
CONFIG=/path/to/benchmarks/acceptance/a5.json
OUT=/absolute/path/to/new-result
hr verify --config "$CONFIG" --check
hr verify --config "$CONFIG" --check-aisbench
# 仅在全新 FULL 试验服务中执行。图模式用 --mode graph
hr verify --config "$CONFIG" --output "$OUT" --functions \
    --target dev --mode eager --workspace "$EDIT_ROOT"
# 完成两个模式及各角色采集后运行
hr verify --config "$CONFIG" --output "$OUT"
```

AISBench 优先使用 `--executable` 或 `AIS_BENCH_BIN`，也可从 PATH、注册的控制台入口或受支持的安装位置查找，并通过帮助选项校验接口。安装在另一容器时，在能访问同一推理端点和结果目录的评测环境执行。没有可比结果时返回未完成。

角色采集的具体调用见 [A5 串行驱动](../benchmarks/a5_full.py)。`--capture` 读取角色元数据并生成 `accuracy.json`，`--performance` 在评测环境执行，`--seal` 在推理容器验证测后状态。只有 `hr verify --config ... --output ...` 的离线汇总才会生成整版 `report.json` 和 `report.md`。单独的配置检查、对象采集或性能采集成功只代表对应步骤完成。

A5 样例的三个对照各需两种模式通过。每个角色每次完成 120 条测量请求，额外预热 4 条，共测 3 次。对 QPS 和输出 Token 吞吐的下降限制为 5%，TTFT 与 TPOT 增长限制为 10%，三项 P99 增长限制为 20%。主指标的对照漂移上限为 10%。阈值在配置中预先固定，按重复结果的中位数判定。任一稳定超限即失败，缺结果或基线漂移过大时需要重测。
