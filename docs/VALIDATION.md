# V4 验收记录与判定规则

> 下列实机记录来自[目录重构前的 V4 快照](https://github.com/EnsoleileMMR/vllm-ascend-hotreload/tree/99eabecc4b76323401da39502324889a5b0d4942)。离线复算验证历史证据。目录迁移后的设备适配需要另行复测。

[最终结论](V4-SUMMARY.md)　·　[多卡复测](QUEUE.md)　·　[实测汇总](V4-results.json)

本轮在单台昇腾机器的物理卡 4～7 上做隔离实验，每次只映射分配给该容器的卡。镜像 aa3c8b28c555，模型 Qwen3-8B BF16，模型目录只读。未执行权重量化或 KV 量化切换。V4 是独立实验集成，未合并到 vLLM 或 vllm-ascend 上游。下列数据用来回答“这次到底测了什么”，不能用站点数推算通用兼容率。

## 框架门禁

| 顺序 | 检查 | 失败处置 |
|---|---|---|
| 1 | 业务与管理凭据隔离，模型、实例、请求号、期望版本、站点、签名、制品摘要和历史可回退性 | 拒绝请求，不能以文件路径或源码文本调用 |
| 2 | 独占引擎暂停接单、排空现有工作，记录各 rank 的版本、TP 组、权重和 KV 地址、图计划 | 发现漂移则隔离 |
| 3 | 采集旧版本输出，逐 rank 准备新制品，核对摘要和受影响的绑定 | 任何一方失败均不提交 |
| 4 | 安装实例级方法，按需释放并重录图，重验证资源、各站点调用及回放 | 失败尝试恢复旧方法和旧图并重测 |
| 5 | 固定探针逐 token 比较生成 ID、top-3 对数概率及全词表浮点值摘要 | 代码变化要求完全一致，精度不一致拒绝 |
| 6 | 完成所有 rank 提交和持久化回执；相同请求重放旧结果 | 状态不确定或回退失败则隔离，服务监护路径可尝试从已提交检查点重启 |

对主机钩子只检验实例调用和可观测结果。对模型代码，短探针的预填充输入长 11，批量 1、2、4、8，每次贪心生成 5 个 token。回放统计在每个批量开始时清零，所以单次提交后快照通常只保留末次 batch=1 的计数。代码中每个批量都会检查命中与回放。运行时监控参数指针、形状和 dtype；全量逐字节参数摘要由额外验收脚本在组合更新前后计算。

## 可复核的试验

| 记录 | 测试组合 | 结果与解释 |
|---|---|---|
| [api1](../benchmarks/evidence4/api1-signed.jsonl) | TP1，真实签名、独立凭据、监护进程、Unix socket 上的 HTTP | 88 次请求，24 次聊天返回同一结果，10 次预期错误响应，最终 epoch 26。覆盖篡改包、错签、撤销依赖、只改 Triton helper、移除一个站点、更新准入和预算、批量绑定、幂等及未批准的分块差异 |
| [graph1b](../benchmarks/evidence4/graph1b-coverage.jsonl)、[eager2b](../benchmarks/evidence4/eager2b-coverage.jsonl) | TP1 FULL_DECODE_ONLY 与 TP2 Eager | 两组分别 48 次成功提交或撤销，错误调度钩子被拒绝。8 个主机入口都命中，KV 从 227→219→227、455→447→455。早期阈值门禁只看短请求，缺陷见下文 |
| [final2](../benchmarks/evidence4/final2-coverage.jsonl) | TP2 FULL_DECODE_ONLY，加入长请求分块门禁 | 48 次提交或撤销，拒绝错误钩子及未批准的分块变更。使用试验签名的专用基线后允许切换，撤销后恢复 |
| [all1](../benchmarks/evidence4/all1-sweep.jsonl)、[all2](../benchmarks/evidence4/all2-sweep.jsonl)、[piece1](../benchmarks/evidence4/piece1-sweep.jsonl) | TP1 FULL_DECODE_ONLY、TP2 FULL、TP1 breakable PIECEWISE | 每组 6 次批量更新和 6 次撤销。每个 rank 累计活跃入口数依次为 2、38、128、218、220、257。最终有 255 个图关联绑定在重捕阶段被调用。分段图 4 个规格各 37 段。组合前后全量参数摘要一致 |
| [negpw](../benchmarks/evidence4/negpw-sweep.jsonl) | TP1 可分段 PIECEWISE，第 0～35 层全部换为显式 MLP 实现 | 在 257 处组合基础上分别把模型输出仅在 1、2、4、8 行时置零。预填充不走错误分支。四次均因 canary mismatch 被拒绝，版本保持 6，再逐次撤销到 12 |
| [build4](../benchmarks/evidence4/build4.log) | Ascend C 与 C++ 两种构建变体 | 两个不同制品，各一次构建、一次缓存命中。构建验证与服务加载验证是不同试验 |
| [warm3](../benchmarks/evidence4/warm3-warm.jsonl) | TP1 Eager，驻卡权重，重启改变上下文长度 | 拒绝错误代际及越界配置。1024→512→1024 分别约 11.54、8.29 秒。291 个参数地址全部复用，16,381,470,720 字节的完整摘要三次一致。每次检查 75 个旧对象弱引用。时间含内部校验，不含外部逐字节复核 |
| [tp6](../benchmarks/evidence4/tp6-topology.jsonl) | TP1→TP2→TP1，PP 恒为 1 | 约 58.76、41.32 秒。每个布局匹配自身独立冷启动基线。另一个布局的输出可能不同，见下文 |
| [ppchange](../benchmarks/evidence4/ppchange-topology.jsonl) | PP1→PP2→PP1，TP 恒为 1 | 约 55.49、40.69 秒，6 条固定探针的 token 和 top-3 摘要一致。已确认实际 rank 组为 PP2 |

冻结的早期记录和后续加强试验分别保留。all1、all2、piece1 对部分 L2 站点使用透传包装。negpw 和后续强化试验在全部 36 层执行显式 MLP 调用，并加入按解码规格置零的反例。最初的 3 组 sweep 成功不能抵消后来遇到的卡死。

## 发现的真实差异

- **L4 调度改变精度。** 两条 130 token 的输入，阈值 0 时首轮 [130,130]，阈值 64 后为 [64,64]、[64,64]、[2,2]。生成 token 一样，所选 token 对数概率最大绝对差在 TP1 为 0.041986，在 TP2 为 0.123118。撤销后恢复。现已加入长请求独立门禁，未签名批准时拒绝这种漂移。基线只约束这组输入，不能代表业务数据集。
- **L6 跨 TP 不能保证 token 一致。** 输入 32 个 token ID 111，贪心生成 5 个 token，TP1 输出 [8,220,16,13,220]，TP2 输出 [8,220,17,15,16]。初版 4 条探针漏掉了该差异，已扩成 6 条。测试明确允许测量跨布局差异，正式调用默认对跨布局 token 变化拒绝切换并尝试恢复。TP 改变分片与归约路径，现有记录不足以定位具体数值来源。
- **L5 有延迟释放。** 两次初版尝试在重启前发现旧 Runner 存活，引用来自 RuntimeGuardProcessor、检测器及执行器。现在先关闭旧监控异步任务，要求旧引擎、模型和 KV 在重建前释放，等新 Runner 接管单例后再检查旧 Runner 释放。没有跳过最终弱引用检查。
- **L1 存在签名包装差异。** 早期在第 35 层把合法激活包误判为缺少 x。固定该站点的单张量 ABI 后两种执行方式均通过。
- **TP2 连续重捕存在阻塞风险。** 初次强化试验在第 5 版后反复等待共享内存广播；跟踪复跑在第 6 版已完成 257 处绑定，第一次错误版本重捕约 120 秒后隔离，未产生成功回执。增加 CPU 进程组同步点后，在错误版本撤销后的 batch=4 验证再次阻塞。共享内存等待是上层现象，现有栈不足以认定是 HCCL、图缓存或某个算子的缺陷。详见 [异常记录](failure-notes.md)。

## 复验命令

使用全新工作目录。V4 不附模型、设备库、原生二进制、令牌或签名私钥。真机实验必须在指定镜像、挂载只读模型 /model、确认物理卡映射并独占设备后执行。每次使用不同结果目录，TP1/TP2 在同一设备组上串行执行。实验会刻意制造错误制品和精度漂移，请勿连接业务实例。

```bash
# 只读复核已交付的原始记录，不依赖加速器
python -B audit_v4.py
# 镜像内 CPU 单测，不加载 NPU 驱动
TORCH_DEVICE_BACKEND_AUTOLOAD=0 python -B -m unittest discover
# 构建及硬件验收
bash native/build.sh
python -B native/incremental.py /lab/cache4 1 1 alt alt
RSI_EXTENDED=1 bash run.sh http4 0 1 signed_test
bash run.sh owner4 0,1 2 coverage_test
VLLM_USE_BREAKABLE_CUDAGRAPH=1 TEST_MODE=PIECEWISE bash run.sh pw4 0 1 sweep
bash run.sh warm4 0 1 warm_test
bash run.sh tp4 0,1 2 topology_test
TEST_PP=1 bash run.sh pp4 0,1 2 topology_test
```

CPU 单测本轮 46 项通过。CPU 验证覆盖注册表、签名范围、协议、重复站点、错误代际、钩子重复调用、模拟拓扑失败恢复及持久化损坏等。CPU 测试不能证明硬件恢复能力。

## 还需要什么才能上线

1. 在目标服务形态上验证异步引擎、SSE、取消、排队上限、重试幂等、峰值并发与 P99 停顿。当前业务请求在同步实例内串行。
2. 对代表性业务数据，覆盖长上下文、跨块边界、批量与采样策略，比较 token、logits、概率分布、任务分数和延迟。任何容许差异都需业务先确定阈值。
3. 用设备侧内存检查、极限形状、错误尺寸和异步释放压力测试确认越界与生命周期。当前保护区加摘要不能替代硬件内存检查。
4. 复现并定位多卡重捕等待，跨日重复应用、撤销、异常注入，监控 HBM、RSS、句柄、图池和 JIT 缓存趋势。要检查超时进程及所有子 rank 被回收，被隔离的实例不再承接请求。
5. 补上编译图、多进程持久恢复、DP/EP 与多机拓扑，以及常驻 HTTP 管理面和 L5/L6 之间的状态交接。