# A5 连续热加载与单级回滚验收

本专项只使用 LIGHT 和 OFF。这里的 `FULL_DECODE_ONLY` 是 vLLM 的解码图配置。压测和故障注入由独立验收脚本发起，普通 `hr try` 和 `hr reload` 不会运行这些测试。命令中的 `--full` 只要求完整 JSON 回执。

## 测量对象

| 工作模式 | 更新组 | 第 100 次后的操作 |
|---|---|---|
| Eager、FULL_DECODE_ONLY | 连续 100 次 `hr try`，每次复验并恢复 V0 | 发布错误版本，确认拒绝并复验 V0 |
| Eager、FULL_DECODE_ONLY | 从 V0 真实发布至 V100，中间不撤销 | 拒绝错误的 V101，确认仍可从 V100 回退 V99，随后再次回滚必须得到 `NO_HISTORY` |
| 每种模式另启无更新对照 | 版本、模型进程和图代次保持不变 | 仅运行同样的端点采样，识别环境漂移 |

每组各启一个进程组，组内不重启。四个实验组共 400 次有效更新。故障、显式撤销、可选的延长观察、预演和无更新对照不计入 400 次。前序四组速度对照另见 [LIGHT](LIGHT.zh-CN.md)。前序测试和这里的单级回滚测试应按各自的提交与清单复现。

连续更新采用 `model.language_model.model.forward`。保留原始计算，在返回点用唯一整数键构造字典、读取同一输出对象并返回。第 n 次的键为 71000000 加 n。每次确实修改并执行函数体，保持模型参数、张量运算和请求一致。V0 直接返回。V1 至 V100 的算法相同。这组实验衡量连发对服务的影响，不代表逐轮修改 Triton 分块参数的代价。独立的联合更新脚本另外覆盖 L0、L1 与关联 L2，检查 HC 的 `BLOCK_SIZE`、发射网格和编译标识。

## 证据和安全约束

- 仅在验收实例的关闸窗口开启 `ASCEND_HOTRELOAD_LIGHT_AUDIT=1` 所选择的局部入口、返回事件。检查每个 Rank 的实际输入形状、整数键、返回对象对应关系和短 Token。Eager 验证一个短样本。图内更新要求 1、2、4、8 的每个新图都具备录制和真实回放证据。每个图批次生成两个 Token。
- 不设置 `ASCEND_HOTRELOAD_HISTORY`，检查默认值为 `single`。V3 安装时仍保护 V2 和 V1。所有参与者提交确认之后再固定 V2，释放 V1 的执行资源。试跑、拒绝、显式撤销失败不得提前消费有效恢复点。缺少必要确认则隔离。
- 逐次核对服务会话、进程、设备、权重存储、KV 存储、版本与事务 ID。记录可执行版本、恢复凭据、被释放的对象弱引用、源码条目、包装层、临时工具、观察器和图代次。事务回执与后端编译缓存单列。使用 256 次重捕预算，保留正常恢复所需的余量。禁止取消原安全限制。
- 在 V0、正式发布组 V99、各组终点、故障恢复后和正式回退后，按两个 Rank 的实际参数逐字节取摘要。覆盖总计 60,179,925,640 字节。摘要核验在独立检查窗口完成，耗时不计入正常热加载。该证据不能替代每次更新后的模型质量评测。
- 错误候选返回乘以零的输出，要求出现 `ACCURACY_FAILED` 并恢复到原版。故障和正式撤销均在有长请求在途时关闸，另发一个短请求并观测排队。核对在途、排队和放行后输出的 Token 和 logprobs，确认无丢弃、过期或越过闸门。检查错误更新前后仍由同一发布记录拥有回退权。
- 每次管理面采样读取服务进程树的 RSS、PSS、FD、各卡当前和峰值 allocated / reserved、设备占用、活跃图和已销毁图数量、Triton 缓存目录、签名传递目录与审计回执占用。没有采样时不运行这些检查。普通推理窗口前后，按同一实例、Rank、图、绑定和观察状态复核 OFF。

## AISBench 协议

| 场景 | 输入 Token | 输出 Token | 并发 | 每轮预热 | 每轮计入 |
|---|---:|---:|---:|---:|---:|
| A 低并发 | 128 | 32 | 1 | 5 | 30 |
| B 长输入 | 2048 | 32 | 4 | 5 | 50 |
| C 高并发 | 128 | 128 | 8 | 5 | 50 |

只在第 0 和第 100 次执行三场景端点采样。故障恢复后 Eager 复测 A，图模式复测 A 和 C。若出现超限、接近阈值或不确定区间跨过阈值，补齐其余场景。请求使用固定输入 ID、种子 17、温度 0、忽略 EOS、流式返回 ID。单轮先预热，再以固定并发分批发送，保留最后不足一批的请求。正式样本从第一条开始至最后一条结束计时。每个请求只尝试一次。

通过 Python 包导入 AISBench 的 `VLLMCustomAPI`、`RequestOutput` 和 `DefaultPerfMetricCalculator`，不依赖工具仓库所在目录。客户端补记实际 Token ID 和首个 Token 对应的时间点。复算请求速率、输出吞吐、平均 TTFT、平均 TPOT 和端到端 P95，逐项与 AISBench 输出交叉检查。预热不进入吞吐和延迟分母。TPOT 为首个 Token 之后的生成用时除以剩余 Token 数。AISBench 采用线性插值分位数。热加载事务采用升序第 `ceil(0.95 × n)` 项。

两个端点每个场景先做两轮，按轮次中位数比较。每个点至少 100 条正式请求，因此 A 至少四轮。波动或边缘场景继续至 5 至 7 轮，对照至多 5 轮。两轮用极差，更多轮用 1.4826 倍中位绝对偏差。相对离散度达到对应上限的一半，或退化幅度距上限不足其四分之一，均触发补测。合并离散度只用于筛查，不能当成置信区间。保留全部轮次。对照漂移不从退化幅度中扣减。

冻结参数见 [stability.json](stability.json)。QPS 和输出吞吐下降最多 3%，TTFT 和端到端 P95 增长最多 5%，TPOT 增长最多 3%。失败率必须为零，Token 和恢复核对须全通过。未匹配对照、波动无法区分阈值两侧、证据不足等情况不能判为 PASS。无残留探针、额外包装或未释放的旧图。

资源上限与稳态趋势分别判断。以预热后为起点，对每个进程、每个 Rank 和进程树整体检查峰值与净增长。最后 50 次分成五个窗口，比较窗口中位数和所有两点斜率的中位数。超出晚期增长限额，或五个窗口连续上升、斜率为正且净增超过限额的八分之一，标记后续调查，并额外执行 8 次同父版试跑。延长观察保留原有告警。100 次只能证明已测深度的表现。

## 运行

使用独立的双卡容器。只向服务容器映射物理设备 2、3，容器中为 0、1。服务镜像为 `quay.io/ascend/vllm-ascend:v0.34.0rc1-a5-openeuler`。用原始只读模型、相同兼容目录、TP2、相同编译设置。准备方式见 [LIGHT](LIGHT.zh-CN.md)。服务容器使用独立网络。客户端若在另一个容器中，需共享该网络命名空间及受控的 /verify 目录，无需分配 NPU。实测客户端使用 `ghcr.io/aisbench/aisbench_benchmark:v3.1-20261013-master-openeuler24.03-py311-aarch64` 的 `ais_bench_benchmark==3.1.20261013`。两侧保持测试脚本版本一致。

在宿主机保存容器设备映射。将路径和容器名替换为本次专用实例。命令仅记录选定字段。

```bash
python3 benchmarks/stability/host.py --a5 "$A5" --ais "$AIS" --cpu "$CPU" --output "$LAB/runs/pre.json"
```

在 AISBench 容器中执行下列命令。客户端只等待该次任务，结束后自行退出。实验名需要唯一，不能覆写旧回执。

```bash
cd /verify/candidate
PYTHONPATH="$PWD" python3 -B -m benchmarks.stability.client sample01
```

在服务容器中执行下列命令。每次只允许一个驱动占用服务和编辑目录。也可以按组分别启动，客户端和服务端需使用相同实验名。短预演可添加 `--pilot`，必须使用独立实验名，不能混入正式结果。

```bash
cd /verify/candidate
unset ASCEND_RT_VISIBLE_DEVICES ASCEND_HOTRELOAD_HISTORY
export PYTHONPATH="$PWD:/verify/compat:$PYTHONPATH"
export ASCEND_HOTRELOAD_HOME=/verify/hr VLLM_USE_V2_MODEL_RUNNER=1 TASK_QUEUE_ENABLE=0
export VLLM_HOST_IP=127.0.0.1 HCCL_CONNECT_TIMEOUT=240 HCCL_EXEC_TIMEOUT=300
export VLLM_EXECUTE_MODEL_TIMEOUT_SECONDS=1200 VLLM_ENGINE_READY_TIMEOUT_S=2400
export ASCEND_HOTRELOAD_DISCOVERY_DEPTH=32 ASCEND_HOTRELOAD_DISCOVERY_OBJECTS=524288
export ASCEND_HOTRELOAD_DISCOVERY_ENTRIES=4000000
export ASCEND_HOTRELOAD_VERIFICATION=light ASCEND_HOTRELOAD_LIGHT_CACHE=128 ASCEND_HOTRELOAD_TIMINGS=1
python -B -m benchmarks.stability.run sample01 eager-control graph-control eager-try graph-try eager-publish graph-publish
python -B -m benchmarks.stability.linked kernel01
python -B -m benchmarks.stability.barriers failedUndo01
```

`barriers` 在单独的服务中使用独立故障夹具。发布三版，撤销 V3 时在 Rank 1 完成重建阶段后故意报告错误。要求两卡回到 V3，复验 Token、实参、图、权重与原退路。随后再次撤销必须到达 V2，第二次回滚应拒绝。最后对新发布丢失一份提交确认，检查服务保持隔离并实际返回 HTTP 503。该实例不参与延迟统计或 AISBench，故障夹具只处理这个测试服务的管理请求。

全部服务关闭后，在宿主机上复核相同实例和设备。

```bash
python3 benchmarks/stability/host.py --a5 "$A5" --ais "$AIS" --cpu "$CPU" --output "$LAB/runs/post.json"
```

在本版本仓库根目录执行离线审核。下列命令只读取回执。分组启动时将各实验目录一并提供。源文件或设备清单不完整时不会给出整体通过结论。

```bash
r=/verify/runs
python -B -m benchmarks.stability.audit "$r/sample01" --verify-source --hardware "$r/pre.json" "$r/post.json" --output "$r/rechecked"
python -B -m benchmarks.stability.linked kernel01 --verify "$r/kernel01"
python -B -m benchmarks.stability.barriers failedUndo01 --verify "$r/failedUndo01"
```

`summary.json` 给出分组判定与原因。`rounds.csv` 是 AISBench 各轮指标，`updates.csv` 是操作耗时，`curves.csv` 是预热和 100 轮逐次数据，`boundaries.csv` 另含故障与恢复边界，`processes.csv` 列出每个进程采样。控制器、命令耗时、关闸区间和完整 Agent Loop 分开解释。连续稳定性脚本直接生成确定性候选，因此它的命令时间不代表包含模型决策的完整 Agent Loop。
