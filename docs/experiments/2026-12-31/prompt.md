> **实验原始任务书（公开脱敏版）**　保留初稿中的时间冲突和建议脚本，整理粘贴转义，环境标识与路径用占位符替代。后续确认「每组 1 小时，三组同步」，并要求「好了，不要跑极限了，就直接开始做优化。 三个子agent开始。」实际对照采用并发 32。第六节是任务书中的共同提示词及分组追加指令。完整执行结果见 [实验报告](README.md)。

建议使用一个主 Agent 作为实验负责人，开启三个独立子 Agent，同时开展优化。每个子 Agent 使用独立容器、独立 NPU、独立源码，避免互相借鉴优化方案。



---

# vLLM-Ascend 性能极致优化与研发效率对照实验

## 一、实验目标

请对 Qwen4-35B-A3B-FP8 模型进行深度性能优化，核心目标是在保证精度和服务稳定性的前提下，尽可能提升**高并发场景的输出吞吐量（Output Throughput）**。

请开启三个独立子 Agent，分别开展三组真实优化实验。主 Agent 负责环境准备、实验协调、数据采集和最终结果分析。

| 实验组 | 优化方式 | 优化时间 |
|---|---|---|
| A：Native | 使用原生 vLLM-Ascend | 1小时 |
| B：Strict | 使用 HR Strict 模式 | 1小时 |
| C：Agent | 使用 HR Agent 自主模式 | 1小时 |

三个子 Agent 同时开展实验，独立思考、独立分析、独立优化，不得共享优化方案、源码修改及中间实验结论。

## 二、实验环境

| 配置 | 内容 |
|---|---|
| 服务器 | `<SERVER>` |
| 用户 | `<USER>`，使用已有授权连接 |
| Docker 镜像 | `<IMAGE>` |
| 可使用物理 NPU | 0～3，启动前确认空闲 |
| Native | 优先使用0号卡 |
| Strict | 优先使用1号卡 |
| Agent | 优先使用2号卡 |
| 备用及独立复测 | 3号卡 |
| 模型 | `<MODEL_DIR>/Qwen4-35B-A3B-FP8` |
| 部署方式 | 单机混部，TP1、DP1 |
| 图模式 | `FULL_DECODE_ONLY` |
| Model Runner | V2 |
| 精度 | 保持原始模型精度 |

不要使用4～7号卡，不停止其他用户的服务。

每组使用独立容器、独立源码副本、独立编译缓存和实验目录。模型权重只读挂载。

HR 使用最新本地源码：

```text
<WORKSPACE>/vllm-ascend-hotreload
```

请直接打包当前本地工作区，包括新增但尚未提交的产品源码文件。不要使用历史版本、GitHub 版本或第43轮旧压缩包。

## 三、环境准备与启动脚本

参考以下目录中的脚本：

```text
<WORKSPACE>/ascend_live_validation/round43
```

| 脚本 | 用途 |
|---|---|
| `create.sh` | 参考容器创建和设备挂载方式 |
| `install.sh` | 参考 HR 安装方式 |
| `run.sh` | 参考模型启动参数及环境变量 |
| `observer.py` | 参考请求发送及输出检查 |
| `sample.py` | 参考资源采集 |

这些脚本仅供主 Agent 准备环境使用，不要向三个优化 Agent 提供历史研发报告、历史补丁及优化经验。

原来的启动参数最大模型长度为2048、最大并发为8，无法满足本轮测试要求，需要重新调整。

优先尝试以下配置：

```bash
vllm serve <MODEL_DIR>/Qwen4-35B-A3B-FP8 \
    --served-model-name qwen4 \
    --host 127.0.0.1 \
    --port 19486 \
    --tensor-parallel-size 1 \
    --data-parallel-size 1 \
    --language-model-only \
    --tokenizer-mode qwen4 \
    --dtype bfloat16 \
    --max-model-len 18432 \
    --max-num-seqs 128 \
    --max-num-batched-tokens 8192 \
    --gpu-memory-utilization 0.90 \
    --no-enable-prefix-caching \
    --no-async-scheduling \
    --seed 42 \
    --engram-config '{"cpu_offload":false,"dp_shared_memory":false}' \
    --compilation-config '{"mode":0,"cudagraph_mode":"FULL_DECODE_ONLY","cudagraph_capture_sizes":[1,2,4,8,16,32,64,96,128]}'
```

结合实际设备显存、KV Cache 容量、模型原生支持情况及 vLLM-Ascend 官方 Recipe 调整配置。

如果无法启动，优先调整捕图档位、最大调度 Token 数及最大并发数，保留4K/2K和16K/1K两个测试场景。

正式实验开始之前，主 Agent 统一确定最终启动参数，三组保持一致。

Strict 和 Agent 分别使用：

```bash
hr serve --policy strict -- vllm serve ...
```

```bash
hr serve --policy agent -- vllm serve ...
```

## 四、测试用例

重点关注长输入、高并发场景。

| 场景 | 输入长度 | 输出长度 | 并发度 |
|---|---:|---:|---|
| S1 | 4096 | 2048 | 8 |
| S2 | 4096 | 2048 | 16 |
| S3 | 4096 | 2048 | 32 |
| S4 | 4096 | 2048 | 64 |
| S5 | 4096 | 2048 | 128 |
| S6 | 16384 | 1024 | 8 |
| S7 | 16384 | 1024 | 16 |
| S8 | 16384 | 1024 | 32 |
| S9 | 16384 | 1024 | 64 |
| S10 | 16384 | 1024 | 128 |

条件允许时，增加256并发，观察吞吐饱和点及排队情况。

核心关注64、128并发下的实际表现，同时观察不同并发度下的吞吐变化趋势。

区分客户端请求并发、引擎实际运行并发和等待队列长度。对于受 KV Cache 容量约束的场景，如实记录抢占、重计算及排队情况。

## 五、统一 Benchmark 脚本

优先使用镜像中的 `vllm bench serve`。

参考脚本：

```bash
#!/bin/bash

set -euo pipefail

MODEL=<MODEL_DIR>/Qwen4-35B-A3B-FP8
RESULT_DIR=${RESULT_DIR:-<RUN_DIR>/results}

mkdir -p "$RESULT_DIR"

run_benchmark() {
    local input=$1
    local output=$2
    local concurrency=$3
    local requests=$4

    vllm bench serve \
        --backend vllm \
        --base-url http://127.0.0.1:19486 \
        --endpoint /v1/completions \
        --model "$MODEL" \
        --served-model-name qwen4 \
        --tokenizer "$MODEL" \
        --tokenizer-mode qwen4 \
        --dataset-name random \
        --random-input-len "$input" \
        --random-output-len "$output" \
        --random-range-ratio 0 \
        --num-prompts "$requests" \
        --max-concurrency "$concurrency" \
        --request-rate inf \
        --ignore-eos \
        --temperature 0 \
        --seed 42 \
        --percentile-metrics ttft,tpot,itl,e2el \
        --metric-percentiles 50,90,95,99 \
        --save-result \
        --save-detailed \
        --result-dir "$RESULT_DIR" \
        --result-filename "${input}_${output}_c${concurrency}.json"
}

for concurrency in 8 16 32 64 128
do
    requests=$((concurrency * 3))

    run_benchmark 4096 2048 \
        "$concurrency" "$requests"

    run_benchmark 16384 1024 \
        "$concurrency" "$requests"
done
```

执行前检查镜像内实际 CLI 参数兼容性。

考虑到完整长序列 Benchmark 耗时较长，采用三级测评机制：

| 阶段 | 测评方式 |
|---|---|
| 基线测评 | 完整测试矩阵，识别吞吐饱和点 |
| 优化过程 | 选择两个输入输出场景中具有代表性的高并发点进行快速验证 |
| 最终验收 | 完整矩阵复测，重点场景至少重复3次 |

主 Agent 首先试跑，评估完整矩阵耗时，根据实际情况统一调整请求数量。确保有足够的稳态请求，避免单轮启动和收尾阶段主导测量结果。

每次测评使用独立结果目录，禁止覆盖历史数据。

## 六、三个子 Agent 的优化任务

向三个子 Agent 分别下发以下相同的任务描述，仅追加各自的工具使用条件。

> 请对 Qwen4-35B-A3B-FP8 的 vLLM-Ascend 推理服务进行极致性能优化，重点提升4K输入、2K输出，以及16K输入、1K输出场景下的高并发输出吞吐量。
>
> 通过采集和分析 Profiling，深入理解模型执行流程，定位真实性能瓶颈，自主探索优化方向，包括但不限于框架执行逻辑、CPU 下发开销、算子融合、Triton 算子优化、Ascend C 算子开发、计算图、访存优化、流水线优化、多 Stream 并行、通信计算掩盖等。
>
> 允许直接修改 vLLM-Ascend 源码，自主开发新的算子。优化方向完全由你决定，优先解决 Profiling 中发现的实际瓶颈。
>
> 持续进行分析、修改、验证和迭代，尽可能取得最大的真实性能收益。不得仅停留在分析和提出建议阶段。
>
> 禁止修改模型权重、降低精度要求、改变测评负载、减少实际输入输出长度或修改 Benchmark 统计逻辑。
>
> 正式优化时间为4小时。记录每次优化的源码差异、分析依据、耗时、测评结果、失败原因和最终结论。

### A组追加内容

> 使用原生 vLLM-Ascend 开展优化，自主决定如何编译、启动、重启和验证。

### B组追加内容

> 已提供 HR 热加载工具，请阅读产品 README，使用 Strict 模式加速优化实验。必要时允许正常重启服务。禁止修改 HR 产品源码。

### C组追加内容

> 已提供 HR 热加载工具，请阅读产品 README，使用 Agent 模式加速优化实验。自主决定更新方式、更新范围以及是否重启。禁止修改 HR 产品源码。

不要向子 Agent 透露本次实验的对照目的、其他组的执行情况和 HR 历史研发经验。

## 七、Profiling 分析要求

优先使用已有工具：

- `torch_npu.profiler`
- `msprof`
- `npu-smi`
- vLLM Prometheus Metrics
- 框架现有日志和性能统计机制

根据实际瓶颈选择采集方式，重点分析：

| 分析维度 | 采集内容 |
|---|---|
| Prefill | 耗时、主要算子、访存及计算瓶颈 |
| Decode | 单步执行耗时、热点算子、图回放 |
| CPU | 算子下发、调度开销、执行间隙 |
| NPU | AI Core、Vector、HBM 利用情况 |
| 算子 | 各类算子耗时、次数、占比 |
| Stream | 空闲间隙、同步等待及并行重叠 |
| 内存 | 内存分配、Copy、Cast、Layout 转换 |
| KV Cache | 使用率、抢占、重计算 |
| 调度 | Running、Waiting、实际 Batch Size |

正式性能测评期间关闭 Profiling，避免采集开销干扰结果。

本轮为单卡实验，通信计算掩盖仅在确实存在相关执行路径时研究，不强行制造通信优化任务。

## 八、必须采集的实验指标

### 1. 模型推理性能

| 指标 | 单位 |
|---|---|
| Output Throughput | tokens/s |
| Total Token Throughput | tokens/s |
| Request Throughput | requests/s |
| TTFT Mean/P50/P90/P95/P99 | ms |
| TPOT Mean/P50/P90/P95/P99 | ms |
| ITL Mean/P50/P90/P95/P99 | ms |
| E2E Latency Mean/P50/P90/P95/P99 | ms |
| 请求成功率 | % |
| 实际完成输入 Token 数 | tokens |
| 实际完成输出 Token 数 | tokens |
| 实际运行并发 | requests |
| 等待队列长度 | requests |
| KV Cache 使用率 | % |
| 抢占及重计算次数 | 次 |

### 2. Agent 研发效率

- 总优化时间。
- 首次完成有效优化实验的时间。
- 首次获得正向性能收益的时间。
- 提出优化方案数量。
- 实际完成源码修改数量。
- 有效优化实验数量。
- 每小时有效实验数量。
- 正收益、无收益、负收益实验数量。
- 编译失败及执行失败次数。
- 单次有效实验平均耗时及中位耗时。
- Agent Token 消耗及工具调用次数，若平台可获取。
- 人工介入次数。

### 3. 时间成本拆分

每次实验分别记录：

```text
Profiling 采集时间
Profiling 分析时间
Agent 分析与编程时间
源码修改完成时间
算子编译时间
HR 依赖分析时间
请求排空时间
候选安装时间
计算图重捕时间
服务重启时间
权重加载时间
精度验证时间
性能测评时间
回滚恢复时间
故障排查时间
获得最终实验结论时间
```

尤其关注：

**从源码修改完成，到获得可信实验结论的实际墙钟时间。**

无法独立测量的阶段标记为未知，禁止虚构耗时。

### 4. HR 工具专项指标

仅针对 Strict 和 Agent 组。

| 指标 | 说明 |
|---|---|
| 热加载尝试次数 | 所有更新请求 |
| 首次更新成功率 | 首次完成正确切换 |
| 扩大范围成功次数 | 调整范围后完成更新 |
| 规划拒绝次数 | 尚未进入执行阶段 |
| 确认误拦截次数 | 其他路线证明原修改能够热加载 |
| 自主解决次数 | Agent 自行解决规划问题 |
| 技术失败回滚次数 | 热加载机制失败 |
| 候选精度淘汰次数 | 算子数值不符合要求 |
| 候选性能淘汰次数 | 无收益或负收益 |
| 执行未命中次数 | 测试负载未覆盖修改路径 |
| 恢复成功率 | 成功恢复原始运行环境 |
| Worker 重启次数 | 包含局部进程重建 |
| 完整服务重启次数 | 包含模型权重重载 |
| 自定义脚本使用次数 | Agent 自主编排情况 |

保存每次 HR 调用的完整命令、JSON 回执、错误信息及处理过程。

严格区分：

- 热加载是否成功。
- 新实现是否实际执行。
- 候选精度是否合格。
- 候选性能是否提升。
- 基线是否成功恢复。

不能将候选无收益、候选数值错误直接归类为热加载失败。自定义脚本退出成功也不能直接认定为热加载成功。

### 5. 资源消耗

建议每秒采样一次：

- NPU HBM 使用量。
- Host DDR 使用量。
- Worker RSS。
- NPU 利用率。
- CPU 利用率。
- KV Cache 使用率。
- 编译程序及动态库常驻数量，能够获取时记录。
- 容器内存峰值。
- 服务 PID、Worker PID 及进程启动时间。
- 实际占用 NPU 卡时。

分析连续实验过程中是否存在资源泄漏、资源持续增长及热加载耗时逐轮增加的现象。

## 九、每次实验记录格式

三组统一维护 `experiments.jsonl`，每次实验一条记录。

```json
{
  "experiment_id": "EXP-001",
  "group": "Agent",
  "optimization": "",
  "profiling_evidence": "",
  "modified_files": [],
  "patch": "",
  "update_method": "",
  "source_ready_time": "",
  "result_ready_time": "",
  "compile_seconds": null,
  "reload_seconds": null,
  "graph_seconds": null,
  "restart_seconds": null,
  "benchmark_seconds": null,
  "rollback_seconds": null,
  "total_seconds": null,
  "runtime_updated": null,
  "execution_hit": null,
  "accuracy_passed": null,
  "throughput_before": null,
  "throughput_after": null,
  "gain_percent": null,
  "worker_restarted": null,
  "baseline_restored": null,
  "accepted": null,
  "failure_reason": "",
  "conclusion": ""
}
```

完整保留每次源码补丁，包含失败、无收益以及最终未保留的方案。

## 十、公平性及可信度要求

1. 三个子 Agent 使用相同模型和推理强度。
2. 三组使用相同版本的推理框架、启动配置、测评脚本和输入数据。
3. 正式计时前统一完成环境准备及基线预热。
4. 每组拥有完整4小时优化时间，环境准备和最终统一复测单独计时。
5. 每组独立编译缓存，保证初始条件一致。
6. 注意同机并行实验的 CPU、DDR、磁盘及编译资源争用。
7. 不允许三个子 Agent 互相访问源码和实验记录。
8. 不得在实验期间临时修改 HR 工具解决问题。
9. 保留失败案例，包括工具本身引起的问题。
10. 最终将三组最优源码分别应用于干净的原生 vLLM-Ascend 环境，在同一物理卡上依次冷启动复测，消除插件和不同物理卡带来的影响。

如果随机负载用于吞吐测评，还需使用统一的真实文本样本进行独立精度检查，不能仅依据随机 Token Benchmark 判定模型正确性。

## 十一、最终实验报告

### 表一：研发效率对比

| 指标 | Native | Strict | Agent |
|---|---:|---:|---:|
| 正式优化时长 | | | |
| 有效优化实验数量 | | | |
| 每小时有效实验数量 | | | |
| 单次实验平均耗时 | | | |
| 源码修改至实验结论中位耗时 | | | |
| 正收益方案数量 | | | |
| 总重启次数 | | | |
| 总编译耗时 | | | |
| 总热加载耗时 | | | |
| 总测评耗时 | | | |
| Agent Token 消耗 | | | |
| 单次有效实验 NPU 卡时 | | | |

### 表二：最终输出吞吐对比

| 输入/输出 | 并发 | 原始基线 | Native | Strict | Agent |
|---|---:|---:|---:|---:|---:|
| 4K/2K | 8 | | | | |
| 4K/2K | 16 | | | | |
| 4K/2K | 32 | | | | |
| 4K/2K | 64 | | | | |
| 4K/2K | 128 | | | | |
| 16K/1K | 8 | | | | |
| 16K/1K | 16 | | | | |
| 16K/1K | 32 | | | | |
| 16K/1K | 64 | | | | |
| 16K/1K | 128 | | | | |

### 表三：HR 使用效果对比

| 指标 | Strict | Agent |
|---|---:|---:|
| 热加载尝试次数 | | |
| 热加载成功次数 | | |
| 首次成功率 | | |
| 技术失败回滚率 | | |
| 误拦截次数 | | |
| 自主解决次数 | | |
| 更新平均耗时 | | |
| 计算图重捕平均耗时 | | |
| 恢复成功率 | | |
| 完整重启次数 | | |
| HBM 净增长 | | |
| DDR 净增长 | | |

同时输出以下可视化图表：

- 三组累计有效实验数量随时间变化曲线。
- 三组最优吞吐量随时间变化曲线。
- 不同并发下的吞吐量及延迟曲线。
- 优化时间成本构成图。
- HBM、DDR 变化曲线。
- HR 使用问题及阻塞原因分布图。

最后回答以下问题：

1. HR 是否真正提高了 Agent 的研发效率？
2. 单位 NPU 时间获得的有效优化结论增加了多少？
3. Strict 和 Agent 哪种模式更适合真实研发？
4. 哪些 HR 限制阻碍了真实优化？
5. Agent 能否自主解决 Strict 难以处理的问题？
6. 哪些能力应当继续完善，哪些机制可以删除？
7. 最终模型获得了多少经过独立复测的真实性能收益？

所有报告、源码、补丁、原始测评数据和 Profiling 记录统一归档。实验结束后释放本次占用的服务器资源，不提交 GitHub。

---

**补充提醒：** 上述启动参数和高并发 Benchmark 是根据此前实验环境设计的建议配置，尚未在该模型上实际验证。尤其需要先确认16K输入、1K输出时的 KV Cache 容量。建议先完成统一的容量探测，再开始1小时正式计时，避免将环境配置问题混入研发效率对比。