> [三组对照](../../README.md) · [逐次实验数据](experiments.jsonl) · [一小时资源采样](resources.csv)
>
> 以下为子 Agent 的独立实验报告（环境信息已脱敏）。文中脚本、补丁和日志路径指向本地实验归档，部分复现命令含占位符。吞吐增幅需按各自的基线和波数解读。

# Strict 单卡优化实录

执行窗口为 2026-12-31 06:04:00–07:04:00 UTC。物理卡 1，容器隔离后逻辑卡 0。服务沿用 run.py，TP1、DP1、V2、FULL_DECODE_ONLY、BF16、FP8 原权重与原有图档位。所有数据保留在 /lab，性能均指 vLLM 报告的 output_throughput，单位为输出 token/s。

## 同波数输出吞吐

一波参照 ref；三波参照原版 matrix。结果逐行按同波数计算，单位为输出 token/s。acold 即 a2，final3 和 repeat 沿用 a2。中间版本 h2、s1 的组合有相对原生的收益，但未作为增量保留。

|版本|波数|4K 原始|4K 候选|4K 增益|16K 原始|16K 候选|16K 增益|
|---|---:|---:|---:|---:|---:|---:|---:|
|q4|1|985.619|1024.792|+3.97%|550.956|561.874|+1.98%|
|c1|1|985.619|1034.306|+4.94%|550.956|560.670|+1.76%|
|h2|1|985.619|1023.612|+3.85%|550.956|557.876|+1.26%|
|m3|1|985.619|1038.093|+5.32%|550.956|568.120|+3.12%|
|s1|1|985.619|1040.234|+5.54%|550.956|567.672|+3.03%|
|m4|1|985.619|1049.900|+6.52%|550.956|566.339|+2.79%|
|a2|1|985.619|1073.608|+8.93%|550.956|573.223|+4.04%|
|final3|3|976.342|1072.379|+9.84%|549.416|574.359|+4.54%|
|repeat|1|985.619|1081.565|+9.73%|550.956|577.482|+4.81%|

## 测试口径

一波对照按 32 并发、32 请求、固定随机数据和种子分别执行 4096→2048、16384→1024。run.py 验证完成数、失败数、总长度、逐请求输入输出长度及指标。真实文本精度以原始 results/1798694989483251070-accuracy-75290138/texts.json 为准，逐个检查六条贪心输出的文本及每条完整 32 token 序列。两种长度均关闭 profiling。所有命令、原始输出路径与起止时间参见 test.sh、exp/ref.log、exp/*.test、exp/*.compare、results/*/ 及 experiments.jsonl。三波历史基线单独比较，不能直接用于一波涨幅。16K 缓存接近满载，原生 649 blocks，原始一波收尾见 2 次抢占，重启后块数一致。

## 采集和判断

- 首先尝试连接既有服务 PID 1471，msprof 动态接口未找到有效 PID，详见 profp、profd 和 exp/{p,d}.log。随后用 HR 部署临时 torch_npu.profiler Level1 作用域，仅包裹一次目标步，不跨请求保留对象。探针经过两次规划拒绝，第三版成功，退出后证据为 EVALUATED_RESTORED、rollback_code=ROLLED_BACK、baseline_restored=true。探针不进入交付补丁。
- 采集目录 control 是 HR 自身的 32-token 校验，不用于性能估计。prefill 与 decode 为另行发起的 16K 请求。msprof 导出 op_summary，profops.py 按任务时长汇总，step.py 输出顺序，文件在 exp/*.ops 和 exp/*.timeline。Profiler 提示结束时仍在 RECORD，可能存在不完整数据。按可见首尾任务计算，流间可能重叠，间隔含采集开销，不等同于线上延迟或 CPU 纯耗时。
- 8192 行 prefill 的 1459 项任务覆盖 381.51 ms 窗口。TextGatedResidual 81 次、均值 1314.73 μs，占窗口 27.91%，另有 80 次 HC combine 占 4.87%。hc1 尝试复用已有分解 NZ 路径，HR 全量 logits 指纹不一致，候选拒绝，恢复后的哈希与基线相同。
- 32 并发 decode 的 1464 项任务覆盖 32.84 ms，首个主图流任务在 10.79 ms 附近。前 180 项包含两次 token_to_req、反复的请求位置、可见块、槽位索引和工作表构建。原生 Ascend 指定通用 Torch 路径。q4 利用每请求仅一个 token 且无 padding 时的恒等索引与单个压缩工作项，用同一 Triton 模板分别处理环形缓冲区和压缩块，保留 null page、边界、非法槽位、整数位宽及通用回退。validate_q4.py 覆盖 9 个批量、3 种布局，27 组逐元素一致。HR 对模块绑定返回 STRUCTURAL_CHANGE，遂正常停止旧 API 并按原参数重启 Strict。exp/q4.restart 与 exp/q4.wait 记录原进程退出、应用、启动和就绪时刻。service.q4.log 中可见 32 行双路径。重启耗时约 180.69 秒，包含旧服务退出 11.04 秒、模型加载 75.85 秒和图捕获 4 秒。
- 主图中的 GroupedMatmulSwigluQuantV2、GroupedMatmul、RecurrentGatedDeltaRule、GenericBlockSparseAttention 分别占 13.49%、6.77%、6.69%、6.50%。每个 MoE 层还要将路由计数转换成前缀和。c1 尝试让本地 MXFP8 分发直接产生累计结束位置，显式通知后续 GMM 输入格式。另试图让共享专家与路由分支重叠时，HR 规划出现 MANAGEMENT_ERROR。堆栈见 exp/m1.traceback，HR 产品源码未改动。

## 证据说明

调试脚本及指令记录见 exp/commands.log、invoke、save、save2、restart、ready 及 exp/*.py。每次 HR 入口由 invoke 保存同一名称的 .log 和 .json，含 dry-run、失败、recovery 及回滚。补丁以原版为起点累计，exp/*patch 中包含未采纳版本。experiments.jsonl 中 source_ready_time 到 result_ready_time 的墙钟差可能包含排队；分项可重叠，开发和分析时间按操作区间估计，无法分离的字段留空。planned 及拒绝记录不能当作线上命中。服务重启前后的日志分别为 service.log 和 service.q4.log，samples.jsonl 持续写入。

## 最终判断

同波数三波复测中，4K 的平均 TPOT 从 31.902 ms 降至 28.971 ms，16K 从 49.959 ms 降至 47.754 ms。平均 TTFT 分别为 1757.772→1751.436 ms、6403.008→6393.534 ms，主要收益落在连续输出。16K 的 P99 ITL 从 414.007 ms 变为 414.492 ms，尾部没有明显改善；混合 prefill、抢占和固定缓存容量仍限制该指标。三波仅完成一组同口径对照，未计算置信区间。

最终真实 4K trace 位于 trace_best，冷启动最佳版本仅挂接采集探针。exp/trace_best.timeline 67–78 号任务中，流 16 进行路由，流 14 并行执行上投影、SwiGLU、下投影及门控投影。按 exp/stream.py 对每层 HC gate 完成与共享专家加和之间双流任务区间求交，40 层约有 994 μs 重叠。该值不是端到端节省量。任务总数 1286，主图前仅 42 项，QSA 融合核 2 次，Cumsum 为 0。c1 的独立 4K trace 为 1293 项，主图前 49 项。最终性能测试均在此次探针加载前完成。HR 回执 proof_best 为 EVALUATED_RESTORED，status_final 为 READY、revision 2、pending_recovery 为空。回滚后补验结果在 exp/acc_after.log 和 results/1798700484154902860-accuracy-ba1914fc，文本、192 个 token 及对应对数概率完全相同。

按实际客户端更新请求统计 11 次，其中 5 次发布和 4 次带外部负载试验正确切换，1 次精度拒绝，1 次已有版本导致安装前阻止。安装后的通过率 9/10。显式回滚 5 次、试验自动恢复 4 次、精度失败自动恢复 1 次，已核对 10/10。dry-run 独立计 18 次。若将规划异常计入需排障记录，m1 是唯一管理器异常，未证实误拦截。HR 的组合源码切换使多条候选在同一 Worker 内得到检验；此记录没有证明相同修改每次都能在线安装。

### 剩余瓶颈

按最终 4K 一次真实前向的可见任务窗口，443 次 MatMulV3 汇总占 27.38%，两类分组矩阵乘合计 26.97%，RecurrentGatedDeltaRule 占 7.53%，GenericBlockSparseAttention 占 6.75%。共享专家阶段发生重叠，因此不能把这些比例相加当成串行占比。当前主要剩余成本仍是投影、路由专家矩阵乘以及 16K 下的预填充和抢占。一次局部微测无法预测整模型收益，h2 的端到端回退即为例证。

### 更新成本

5 次 COMMITTED 请求的回执耗时中位数 19.187 秒，含排空、安装、重捕和校验。两次正常重启从停止旧服务到新服务健康约 180.69 和 179.25 秒。各次代码范围不同，不能把两者的比值当成严格配对的开发提速。4 次 EVALUATED_RESTORED 的采集工作与恢复尾段如下，外评计时来自 run.py，尾段按结果文件写完至回执保存的墙钟估计，包括评测收尾，不等同于精确回滚耗时。

|探针|HR 总秒数|安装及校验事务秒数|采集外评秒数|外评后尾段秒数|
|---|---:|---:|---:|---:|
|probe3|125.180|22.134|90.793|11.538|
|proof_c1b|132.278|25.811|91.304|14.070|
|proof_m3|130.255|25.670|89.958|13.062|
|proof_best|120.235|21.594|88.537|9.350|

启动日志保留可选 torchcodec 缺失和 Qwen4 原生聊天编码的启动探测告警。指定的 /v1/completions 文本精度和 benchmark 已独立完成。未测试其他 API。

## 最终实现与部署

最终版本为 a2。acold 是该累计补丁在原生源码安装并正常重启后的测量标签。保留 q4、c1、m4 及输入适配器复用，每层上下文只复用本次前向内的调度对象，不跨步缓存动态长度。仅在非量化、无额外请求计划、布局相同的完整解码组跳过重复准备。每请求单步且没有 padding 时，GBSA 直接读取序列长度。保留其他布局的原分支。日志中 QSA reused 的两种提示及 32 行两类 ring 均存在。1 波冷启动后 a2 的两个目标均超过 m4。中间版本的 accepted 表示阶段入选，最终交付只以 best.patch 为准。筛选同时观察两个负载相对原版的增益和等权几何平均，未将单次小幅波动视作独立稳定收益。

- 正常整服重启 2 次，连带 Worker 更换 2 次，另行仅重启 Worker 为 0 次，HR 自动重启 0 次。采样进程 PID 50 未停止。第一次 s-c9xk9or0 → s-wk8r7hkz，158/1471 → 63204/64453。第二次 s-wk8r7hkz → s-gnv4h1wf，63204/64453 → 109272/110505，179.25 秒含退出 11.04 秒、模型加载 76.25 秒、捕图 4 秒。冷重启记录为 exp/{q4,acold}.{restart,wait}，服务日志为 service.log、service.q4.log、service.acold.log。每次仅对旧 API 发送 TERM 并确认旧 API、EngineCore 均退出后，按原参数执行 python run.py serve --policy strict。重启没有改变 649 块缓存容量。
- 热更新均在 HR 返回的 edit 内进行。q4 需要重新绑定上游模块，a2 涉及 HR 未确认图范围的输入适配器，分别正常启动一遍。最终安装以 q4 为基础加 exp/acold.patch。exp/native_check.log 证明从原生 git 版本 b5af8db03326c36e5d6997da1d0dc495a4ba757c 导出的全新 vllm_ascend 目录通过 git apply --check 和 git apply。5 个文件逐个与实际原生源码及最后 HR 冷启动工作树比对字节、编译 Python 语法并记录哈希。
- 完整补丁 SHA256 为 ab92891d998cd22970d55419c1305322198c060134c3030f92680555b65a21db。涉及 input_adapter.py、qsa.py、shared_experts.py、token_dispatcher.py 及新增 decode_metadata.py。目标为当前 A5 设备、TP1/DP1、V2、FULL_DECODE_ONLY 和所给 Qwen4 权重。未评估其他架构、并行度或混合动态采样任务，不应由本次结论外推。
- 原始 exp/*.timeline 的首行间隔曾错误引用末行，独立更正版 exp/*.fixed 将首个间隔置零。操作时长、任务计数与 exp/*.ops 统计直接来自 CSV，不引用该首行间隔，官方 bench 结果亦不受影响。工具的首轮源码及环境检查通过等价脚本或日志保留，exp/commands.log 自 06:05:02 记录后续远程指令；起初一波基准的完整测量命令见 exp/ref.log。

### 复现

以下在同环境、同容器隔离配置、原生源码干净且服务端口可用时执行。当前容器已安装，不重复应用。

```bash
cd WORKSPACE/vllm-ascend
git apply --check RUN_DIR/best.patch
git apply RUN_DIR/best.patch
cd /lab
source hr.env
python run.py serve --policy strict
```

服务就绪后在另一个会话中运行下列命令。所有测试关闭临时探针；每次 run.py 自动创建独立结果目录。回退可在服务正常退出后执行 git apply -R RUN_DIR/best.patch 并以同一命令重启。

```bash
cd /lab
source hr.env
python run.py accuracy --ref RUN_DIR/results/1798694989483251070-accuracy-75290138/texts.json
for waves in 1 3; do
    python run.py bench --length 4096 --clients 32 --waves "$waves"
    python run.py bench --length 16384 --clients 32 --waves "$waves"
done
```

## 原始结果定位

每个目录均在 RUN_DIR/results，下层 4096_2048_c32 或 16384_1024_c32 子目录内含 command.json、cli.log、timing.json、result.json 和 validated。每项均为 32 并发。表内时延单位为毫秒。

|版本|输入|波数|输出吞吐|平均 TTFT|平均 TPOT|P99 ITL|结果目录|
|---|---:|---:|---:|---:|---:|---:|---|
|原版|16384|3|549.416|6403.008|49.959|414.007|1798694996096795280-matrix-dee34f04|
|原版|4096|3|976.342|1757.772|31.902|32.984|1798694996096795280-matrix-dee34f04|
|ref|4096|1|985.619|3466.732|30.700|32.570|1798697040290378090-bench-5c2a16cc|
|ref|16384|1|550.956|13736.838|42.162|412.268|1798697126825027880-bench-b5a6846c|
|q4|4096|1|1024.792|3721.027|29.327|31.076|1798697811454761370-bench-5768e137|
|q4|16384|1|561.874|13739.555|41.190|413.025|1798697895464440190-bench-ad513608|
|c1|4096|1|1034.306|3507.580|29.152|30.615|1798697998353656670-bench-a7a5b96d|
|c1|16384|1|560.670|13707.908|41.370|412.815|1798698081948873310-bench-fa813a2e|
|h2|4096|1|1023.612|3492.561|29.485|30.306|1798698408271136950-bench-7b32d3f4|
|h2|16384|1|557.876|13736.406|41.610|413.706|1798698492411323270-bench-9b80107f|
|m3|4096|1|1038.093|3471.659|29.058|30.401|1798698637634820860-bench-cd1005df|
|m3|16384|1|568.120|13704.295|40.657|412.804|1798698720335420490-bench-19cb4cce|
|s1|4096|1|1040.234|3494.129|28.985|30.270|1798699022705048320-bench-24e7e69d|
|s1|16384|1|567.672|13790.687|40.655|413.448|1798699105401989390-bench-385b012a|
|m4|4096|1|1049.900|3509.880|28.694|29.879|1798699224594244430-bench-cdc4e24a|
|m4|16384|1|566.339|13763.152|40.784|413.712|1798699307137197410-bench-1d2cc149|
|acold|4096|1|1073.608|3560.197|27.992|29.368|1798699601714346300-bench-63d3efd1|
|acold|16384|1|573.223|13769.343|40.195|412.417|1798699682812056010-bench-50cb6b42|
|final3|4096|3|1072.379|1751.436|28.971|29.512|1798699766378801930-bench-c0c747bd|
|final3|16384|3|574.359|6393.534|47.754|414.492|1798699972221088820-bench-103d659e|
|repeat|4096|1|1081.565|3463.639|27.827|28.744|1798700179623555620-bench-1766fc33|
|repeat|16384|1|577.482|13748.018|39.814|412.486|1798700260249631450-bench-fd67189e|

### 真实文本复核

附带比较生成 token 的返回对数概率。数值仅作辅助，不以该比较替代 run.py 的逐 token 验证。

|实验|提示与文本一致|相同 token 数|最大绝对 logprob 差|目录|
|---|---|---:|---:|---|
|q4|True|192/192|0|1798697807453688780-accuracy-cc141688|
|c1|True|192/192|0|1798697994677699480-accuracy-b33b11ae|
|h2|True|192/192|0|1798698404454026720-accuracy-9d3dc40e|
|m3|True|192/192|0|1798698634091006790-accuracy-94bce151|
|s1|True|192/192|0|1798699019001828570-accuracy-fef00471|
|m4|True|192/192|0|1798699220958314560-accuracy-1280f2e6|
|acold|True|192/192|0|1798699597892406780-accuracy-e26ee23f|
|final3|True|192/192|0|1798699762891387880-accuracy-8288c9ff|
|repeat|True|192/192|0|1798700176137071300-accuracy-13a80f7a|

## HR 请求审计

以下按客户端入口逐条计数。每行的命令原文和回执分别在 exp/名称.log 和 exp/名称.json。计时单位为秒。重建列取 HR timings.rebuild，包含管理耗时；L0 不代表设备图重捕。调用数取 active.stats.calls，仅用于核实入口。查询与帮助不计入切换。

查询 DEPLOYMENTS 4 次、规划 PLAN_UNRESOLVED 9 次、规划 PLANNED 7 次、切换 EVALUATED_RESTORED 4 次、切换 REJECTED 1 次、规划 INVALID_SOURCE 1 次、规划 MANAGEMENT_ERROR 1 次、切换 COMMITTED 5 次、切换 ACTIVE_REVISION 1 次、回滚 ROLLED_BACK 5 次。

切换请求 11、切换通过 9、进入安装 10、需恢复 10、已恢复 10。自动恢复和显式回滚各按一次事务计，不将主动试验恢复算成故障。

|名称|类别|命令|结果|诊断|总耗时|排空|安装|重建|调用|请求 ID|
|---|---|---|---|---|---|---|---|---|---|---|
|init|查询|hr|DEPLOYMENTS|-|0.014|–|–|–|–|–|
|planprobe|规划|hr reload --dry-run --full|PLAN_UNRESOLVED|PERSISTENT_WRITE|0.418|–|–|–|–|–|
|planprobe2|规划|hr reload --dry-run --full|PLAN_UNRESOLVED|UNSUPPORTED_METHOD|0.32|–|–|–|–|–|
|planprobe3|规划|hr reload --dry-run --full|PLANNED|-|0.637|–|–|–|–|–|
|probe3|切换|hr try --full -- python run.py bench --length 16384 --clients 32 --waves 1|EVALUATED_RESTORED|-|125.18|0.142|0.103|0.112|51|58298d1e2bc149f0884ff56ba8146d48|
|planhc1|规划|hr reload --dry-run --full|PLANNED|-|0.409|–|–|–|–|–|
|hc1|切换|hr reload --full|REJECTED|ACCURACY_FAILED|26.653|0.144|0.104|4.734|–|3d5a1a46d068499392a24166b2c78bba|
|planq1|规划|hr reload --dry-run --full|INVALID_SOURCE|-|0.071|–|–|–|–|–|
|planq2|规划|hr reload --dry-run --full|PLAN_UNRESOLVED|NO_COMPLETE_WORKER_SCOPE|0.672|–|–|–|–|–|
|planq3|规划|hr reload --dry-run --full|PLAN_UNRESOLVED|STRUCTURAL_CHANGE|0.236|–|–|–|–|–|
|planq4|规划|hr reload --dry-run --full|PLAN_UNRESOLVED|STRUCTURAL_CHANGE|0.208|–|–|–|–|–|
|q4|查询|hr|DEPLOYMENTS|-|0.013|–|–|–|–|–|
|planm1|规划|hr reload --dry-run --full|MANAGEMENT_ERROR|-|0.194|–|–|–|–|–|
|planc1|规划|hr reload --dry-run --full|PLANNED|-|3.137|–|–|–|–|–|
|c1|切换|hr reload --full|COMMITTED|-|16.357|0.143|0.002|3.678|1120|17978d5525f04e01bb4dd9fb4cb663e0|
|proof_c1|切换|hr try --full -- python run.py bench --length 4096 --clients 32 --waves 1|ACTIVE_REVISION|-|0.797|–|–|–|–|69fdc328213c403eb7cca07760c95df7|
|undo_c1|回滚|hr rollback --full|ROLLED_BACK|-|11.384|0.032|0.003|3.781|–|eec93748eadb4d6488fc6a8b44bef225|
|proof_c1b|切换|hr try --full -- python run.py bench --length 4096 --clients 32 --waves 1|EVALUATED_RESTORED|-|132.278|0.256|0.221|4.142|1330|f4c0a5dae81741c6a49676f505cfb7fb|
|planh2|规划|hr reload --dry-run --full|PLANNED|-|1.585|–|–|–|–|–|
|h2|切换|hr reload --full|COMMITTED|-|26.846|0.437|0.379|6.032|2089|5385e6823f6e446ebfd8febc13e2d895|
|undo_h2|回滚|hr rollback --full|ROLLED_BACK|-|16.703|0.031|0.287|4.783|–|0cf8276ca25c4d969f58a450ac4632a2|
|planm2|规划|hr reload --dry-run --full|PLAN_UNRESOLVED|STRUCTURAL_CHANGE|0.233|–|–|–|–|–|
|planm3|规划|hr reload --dry-run --full|PLANNED|-|0.964|–|–|–|–|–|
|m3|切换|hr reload --full|COMMITTED|-|18.395|0.264|0.209|4.779|3360|baf61d2ed3394251a32463314a1e8fa6|
|undo_m3|回滚|hr rollback --full|ROLLED_BACK|-|12.898|0.032|0.003|4.81|–|2bc2d4ca1de84516ba6e1093af609c8b|
|proof_m3|切换|hr try --full -- python run.py bench --length 4096 --clients 32 --waves 1|EVALUATED_RESTORED|-|130.255|0.376|0.311|5.008|3429|51632c05dcd042f1b2c9456a5df3ebba|
|plann1|规划|hr reload --dry-run --full|PLAN_UNRESOLVED|NO_COMPLETE_WORKER_SCOPE|0.875|–|–|–|–|–|
|plana1|规划|hr reload --dry-run --full|PLAN_UNRESOLVED|NO_COMPLETE_WORKER_SCOPE|1.009|–|–|–|–|–|
|plans1|规划|hr reload --dry-run --full|PLANNED|-|1.7|–|–|–|–|–|
|s1|切换|hr reload --full|COMMITTED|-|23.083|0.528|0.476|4.76|3390|f8c99e879f0e49a39510739f4ac367cc|
|undo_s1|回滚|hr rollback --full|ROLLED_BACK|-|13.205|0.031|0.278|4.804|–|4c4aa9d376af4264bb8e4b819a66ac46|
|planm4|规划|hr reload --dry-run --full|PLANNED|-|0.926|–|–|–|–|–|
|m4|切换|hr reload --full|COMMITTED|-|19.187|0.243|0.211|5.124|3360|0d467f1dd6524c4fa1138ac1a4430263|
|undo_m4|回滚|hr rollback --full|ROLLED_BACK|-|13.113|0.031|0.003|4.901|–|c15b116068aa4e8ab86d2cae709233c3|
|plana2|规划|hr reload --dry-run --full|PLAN_UNRESOLVED|NO_COMPLETE_WORKER_SCOPE|0.992|–|–|–|–|–|
|acold|查询|hr|DEPLOYMENTS|-|0.013|–|–|–|–|–|
|proof_best|切换|hr try --full -- python run.py bench --length 4096 --clients 32 --waves 1|EVALUATED_RESTORED|-|120.235|0.146|0.102|0.11|90|5840ebcc4515461599035271e39bd1a4|
|status_final|查询|hr|DEPLOYMENTS|-|0.003|–|–|–|–|–|

### 从回执到性能验收

- 实验窗口开始时服务已运行，初始 HR 会话 s-c9xk9or0，API 158、Worker 1471。首次正确运行时切换是 probe3 的 L0 采集探针。它没有持久化 Worker 对象，服务探针与评测退出均正常。首个经 HR 直接切换且有双长度正收益的优化是 c1。q4 的安装来源是正常重启，不能算成 HR 热更新。
- 扩大范围时，c1 触及 MoE 分发及 L2 九档图。h2 引入 HC 的 JIT 调用点，m3、m4 同时更新分发和各层共享专家，s1 加入两个贪心采样分支。proof_c1b、proof_m3 是图内与图外联合探针，使用独立负载后自动回滚。查询见 init、q4、acold，另有 help.json 保存 CLI 帮助文本。
- 规划拒绝与恢复分别统计。probe 的 PERSISTENT_WRITE、probe2 的 UNSUPPORTED_METHOD 通过局部上下文和模块导入解决。q1 生成脚本误插入嵌套定义引起 INVALID_SOURCE，调整为模块级单一匹配后 q2 仍然 NO_COMPLETE_WORKER_SCOPE。q3 和 q4 的初始化绑定以及 m2 新增数据类是 STRUCTURAL_CHANGE。n1、a1、a2 仅定位到部分作用域。输入适配器 a2 后续正常冷启动可工作，但未证明能安全在线替换，未计为确定误拦截。m1 为管理器自身异常，独立于候选准确性。采用共享专家执行器入口 m3 成功覆盖原意。
- proof_c1 的 ACTIVE_REVISION 是活动版本叠加受限。先显式 undo_c1 后用累计工作树 proof_c1b 提交成功。hc1 的 ACCURACY_FAILED 为唯一红线淘汰，管理器自动恢复，证据包含旧版完整 logits 哈希和恢复后的相同哈希。h2 在局部核对照中 2048 列有益，完整服务性能反而下降。其联合回执标记 partial，实际改动的图内 gate 路径在 32 档有 81 次录制，未覆盖的是未改动的大行数 row_block。没有一次已发布优化收到 NOT_HIT。n1 等规划未执行的候选不计入命中统计。
- c1 对比 trace_c1b 中 QSA 元数据只需两次 _qsa_decode_metadata，主图前操作由 180 降至 49，Cumsum 不再出现。原始 trace 在 16K，后测在 4K，此处只作任务结构解释。m3 独立 4K 观测在 exp/trace_m3.timeline 第 74–85 号任务，流 126 的 MatMul/SwiGLU/MatMul 与流 22 路由重叠。m4 继续将 expert_gate 投影移入侧流，在消费共享结果前主流等待事件。s1 两个采样核各 30 次命中，收益过小且 16K 不稳定，未纳入后续候选。
- HR 每次切换都使用 Strict 默认自动规划；无自主 Worker 操作、外部 agent-action 或 runtime-spec。自写脚本只负责改动候选源码、组装命令、外部真实负载、比对、采集解析和按原参数重启。正常服务重启与 HR 的恢复率分开算，不更改 hr-src 或 pkg。

## 计时与限制

完整分项和不确定值以 experiments.jsonl 为准。HR 回执中的 seconds 可能含排空、验证、回滚或外部评测，不能累加到各分项上。编译、JIT 缓存及捕图经常重叠，无法单独归因时记 null。单次测速不提供显著性保证。下表基准时间为 CLI 进程墙钟累计，含初始化，服务端实际吞吐以官方结果文件为准。空白用 – 表示。

|实验|部署方式|热更新秒|重启秒|精度秒|基准秒|回滚秒|源码就绪→结果秒|
|---|---|---:|---:|---:|---:|---:|---:|
|ref|none|–|–|–|169.12|–|169.34|
|attach|msprof|–|–|–|–|–|83.64|
|probe|hr reload --dry-run --full|–|–|–|–|–|0.52|
|probe2|hr reload --dry-run --full|–|–|–|–|–|0.42|
|probe3|hr try --full -- python run.py bench --length 16384 --clients 32 --waves 1|22.13|–|–|–|–|130.73|
|hc1|hr reload --full|26.65|–|–|–|4.64|33.14|
|q1|hr reload --dry-run --full|–|–|–|–|–|0.17|
|q2|hr reload --dry-run --full|–|–|–|–|–|0.77|
|q3|hr reload --dry-run --full|–|–|–|–|–|0.34|
|q4plan|hr reload --dry-run --full|–|–|–|–|–|0.31|
|q4|Strict 规划拒绝模块绑定，按原参数重启 strict|–|180.69|4.00|165.54|–|392.07|
|m1|hr reload --dry-run --full|–|–|–|–|–|0.64|
|c1|hr reload --full|16.36|–|3.68|165.29|11.38|332.60|
|proof_c1|hr reload --full|0.80|–|–|–|–|1.24|
|proof_c1b|hr try --full -- python run.py bench --length 4096 --clients 32 --waves 1|25.81|–|–|–|–|132.71|
|micro|NPU graph microbenchmark, no service mutation|–|–|–|–|–|31.32|
|hc_prefill|NPU graph microbenchmark, no service mutation|–|–|–|–|–|23.41|
|h2|hr reload --full|26.85|–|3.82|166.07|16.70|213.76|
|m2|hr reload --dry-run --full|–|–|–|–|–|0.66|
|m3|hr reload --full|18.39|–|3.55|163.28|12.90|193.84|
|proof_m3|hr try --full -- python run.py bench --length 4096 --clients 32 --waves 1|25.67|–|–|–|–|130.70|
|n1|hr reload --dry-run --full|–|–|–|–|–|1.31|
|a1|hr reload --dry-run --full|–|–|–|–|–|1.45|
|s1|hr reload --full|23.08|–|3.71|163.50|13.21|196.47|
|m4|hr reload --full|19.19|–|3.64|162.85|13.11|187.41|
|a2|hr 规划后正常重启 Strict|–|179.25|3.83|160.57|–|349.19|
|final3|existing strict deployment|–|–|3.49|408.30|–|412.08|
|repeat|existing strict deployment|–|–|3.49|160.53|–|164.23|
|proof_best|hr try --full -- python run.py bench --length 4096 --clients 32 --waves 1|21.59|–|–|–|–|120.66|
|after|restored service|–|–|3.57|–|–|3.57|
