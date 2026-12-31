> [三组对照](../../README.md) · [逐次实验数据](experiments.jsonl) · [一小时资源采样](resources.csv)
>
> 以下为子 Agent 的独立实验报告（环境信息已脱敏）。文中脚本、补丁和日志路径指向本地实验归档，部分复现命令含占位符。吞吐增幅需按各自的基线和波数解读。

# Native｜单卡 Qwen4-35B-A3B-FP8 实验记录

固定 0 号卡，原生命令 python run.py serve。保持 TP1、DP1、V2、FULL_DECODE_ONLY、禁用异步调度和前缀缓存，未更改权重、数值精度、输出长度、采样和校验。计时窗口 2026-12-31 06:04–07:04 UTC。

## 结果

选用 **e6**。表中吞吐取自 validated 对应 result.json 的 output_throughput，单位为输出 token/s。单波每种长度 32 条，三波每种 96 条；三波相对已有 matrix 的同并发原始数据。

|实验|4K→2K|增幅|16K→1K|增幅|准确性|命中|
|---|---:|---:|---:|---:|---|---|
|ref|1027.87|—|561.16|—|—|—|
|e1|1019.74|-0.79%|599.63|6.85%|通过|通过|
|e2|1018.81|-0.88%|596.33|6.27%|通过|通过|
|e3|1017.70|-0.99%|599.30|6.80%|通过|通过|
|e4|1068.35|3.94%|619.01|10.31%|通过|通过|
|e5|1105.85|7.59%|629.11|12.11%|通过|通过|
|e6|1119.49|8.91%|634.33|13.04%|通过|通过|
|e7|1129.03|9.84%|629.86|12.24%|通过|通过|
|e6-3waves|1108.78|10.11%|635.54|13.37%|通过|通过|
|e6-repeat|1117.01|8.67%|632.59|12.73%|通过|通过|

## 证据和适用边界

- 原始单波 16K 在 service.log 06:06:44 抢占两次，KV 使用达到 98.8%。E1 将 PLE 独立状态存储与具备相同管理策略的 GDN 复用同一块表，保留各层物理张量，调度组由 6 减为 5。649 个池块不变时，18432 长度容量由 30.90 增至 32.45。E1、E4 运行日志可核查。
- msprof 容器动态附加两次均无法识别 PID，见 p0。改用临时 instrument.patch，E1 在独立 4K 流量下收集六个 32 行 decode 步。torch_npu 提示停止时可能不完整，实际可见 240 组 MoE、180 个 GDN、60 个 GBSA，符合六步层数。原始记录见 traces，汇总见 anal.txt 和 trace_stats.txt。时间并集约 23.05 ms/步，MatMulV3 两流重叠，按起始先后去重约 6.53 ms；两类分组乘累计约 7.55 ms。小 BA 与大 QKVZ 并行约 60 μs 的观测未转化成串行收益。E2 启动阶段恰逢独立微测退出，非 torch 显存记为负值，这组不采纳。NZ 布局独立试验出现两种 prefill 结果并非完全相等，未上线。
- E3 另一次独立流量用 cpu.patch 采集 40 步，见 engine.pstats 和 engine.txt。带采集开销共 1.356 秒，其中输出事件同步 0.820 秒，调度器 0.144 秒，注意力准备 0.217 秒。QSA 两类元数据每步两次总计 86 ms。嵌套耗时不可相加。路由直接产生累计偏移通过单测但无额外吞吐收益，已撤回。
- E4 用 Triton 处理每请求正好一个 token 的无额外填充场景，统一生成请求索引、位置、可见块、环形或压缩槽位及工作项。其他形状回退原 torch 路径。check_meta.py 和 check4.py 对比原函数，含空值、页边界及被掩码槽位。两轮共 48 组全部逐元素一致。e4.service 中 ratio=1/4 均已命中。真实文本检查仅覆盖 run.py 定义的六条提示及每条 32 token。
- 全部正式测试均在采集停止后执行，E4 起工作树也完全移除两个采集补丁。测试中原服务的采样器持续运行，见 samples.jsonl。保留每次评测独立的 results 子目录，不覆盖历史记录。

## 时间与尝试

秒数取自 launch、test、service、rc 和 timing.json。重启包含排空、装载和捕图；装载包含权重读取。总计从补丁就绪至结果可用，包含等待上一轮测试，不能与各阶段直接相加。编程与分析时长按操作时间估算。无法分离的 Triton JIT 与启动开销在 experiments.jsonl 记为 null。Python 源码原地部署，无额外安装。

|实验|排空|装载|权重读取|捕图|重启|精度|性能命令|总计|
|---|---:|---:|---:|---:|---:|---:|---:|---:|
|ref|—|—|—|—|—|—|165.16|165.16|
|e1|15.05|73.23|62.96|4.00|181.16|4.23|162.46|582.49|
|e2|15.05|71.98|62.36|3.00|168.68|6.01|162.42|326.97|
|e3|14.05|72.06|62.35|4.00|155.60|4.07|162.43|510.20|
|e4|13.05|73.20|63.10|4.00|172.52|3.79|158.05|334.67|
|e5|15.06|72.15|61.85|4.00|157.07|3.83|154.38|430.97|
|e6|15.05|72.62|62.72|4.00|172.49|3.79|153.16|419.73|
|e7|14.04|71.98|61.72|3.00|171.10|3.76|153.14|328.27|
|e6-3waves|—|—|—|—|—|3.78|386.84|390.93|
|e6-repeat|—|—|—|—|—|3.46|153.71|157.40|

- **ref** one-wave native reference。Original, successful. bash pair >ref.log 
- **p0** msprof --dynamic=on --pid=1070 --duration=1。No traces from dynamic attach. Fall back to in-process torch_npu on E1. no valid pid values
- **profile1** Six decode iterations of torch_npu.Profiler Level1。Stop warning. Verified six complete sets of 40 MoE, 30 GDN and 10 QSA. Profiling stopped before test and instrumentation reverted in tree. 
- **e1** Coallocate PLE/GDN scheduler table only。16K capacity addressed, 4K below baseline. Retain as component for further trials. 4K not faster standalone
- **micro** BF16 NZ layout graph microbench。Mixed results and nonidentical prefill in two cases. Do not deploy based on this test. 
- **route_test** Cumulative route offsets microbench。Matches exact reference. No measured 32-row benefit in isolated test, investigate full graph. 
- **e2** E1 + serialize small packed GDN projections。No incremental benefit vs E1. Removed this GDN change before E3. 4K below raw. Startup memory measurement affected by separate route_test ending during initialization (-0.49 GiB non-torch); do not select.
- **cpu** Worker cProfile 40 steps in second independent profiling run。QSA builder 0.086 s, scheduler 0.144 s, attention preparation 0.217 s. Profiling disabled before official test and removed from source. 
- **e3** E1 + cumulative expert offsets directly in fused MXFP8 dispatch。No net benefit over E1. Return to counts. 4K below original and E1
- **qsa_unit** Independent NPU differential vs torch fallback at 8 row counts × raw/compressed。All returned metadata and work arrays equal. Cases include page boundaries, zero and masked slots. 
- **e4** E1 plus fused Triton QSA raw/compressed metadata for one-token decode。4K and 16K improved with true-text accuracy and no preemption. First qualifying version. Verified clean application in e4.verify. 
- **qsa_unit4** Extended metadata differential checks, 8 row counts x 4 geometry choices including ratio 4。32 comparisons pass exactly, including ring capacities 4/8 and ratios 4/8. 
- **e5** E4 + checked append within allocated scheduler pages。Both lengths faster than E4. Same tables checked live at each append. Admission, page boundary and non-running cases use original allocation. 
- **e6** E5 + per-step reuse of identical QSA metadata and raw visibility counts for GBSA。Both lengths faster vs E5. No reuse across steps. Full-graph BF16 and identical references and geometry only. 
- **ple_unit** Differential test for PLE history gather, 6 batch sizes x 3 widths。18 exact matches including inactive slots and short history. 
- **e7** E6 + Triton PLE gather with inactive rows filled by EOS。Return to E6. Improvement was not consistent vs E6. No simultaneous gain vs E6
- **restore-e6** Restore best E6 after E7 trade-off。Restored E6 with all hit markers. Continue to 3-wave validation. 
- **e6-3waves** Paired 3-wave validation against native matrix c32。Validated 96 complete requests per length. Original matrix c32 {'16384': 560.5798559840877, '4096': 1006.952471761504} 
- **e6-repeat** E6 fresh one-wave replication after three waves。Repeated paired one-wave test, no changes to worker. 

## 部署与复现

仅在对应的干净 vllm-ascend 工作树应用一次。现有实验容器保留服务，避免重复启动。基准版本为 b5af8db03326c36e5d6997da1d0dc495a4ba757c。

```bash
cd WORKSPACE/vllm-ascend
git apply --check RUN_DIR/best.patch
git apply RUN_DIR/best.patch
cd /lab
python run.py serve
```

在同容器的另一终端等服务健康后运行以下命令。

```bash
cd /lab
python run.py accuracy --ref $(ls RUN_DIR/results/*accuracy*/texts.json | head -1)
python run.py bench --length 4096 --clients 32 --waves 1
python run.py bench --length 16384 --clients 32 --waves 1
```

三波改用 --waves 3。回退时先停止对应服务，再到源码根执行 git apply -R RUN_DIR/best.patch 并用原命令重启。全部候选补丁均按原生基准生成，不能叠加。原始参照路径见 ref.log、results/*matrix*/*c32，候选见对应 .test；启动 .launch、.service，验证 .rc，正式命令、详细日志、时间、原始指标和校验标记在 results。采集另见 e1.prof、e3.prof、p0.log。commands.log 和各脚本记录实施操作，首轮参照由 bash pair >ref.log 2>&1 运行。

## 最终方案细节与限制

- E5 在单机、同步、禁前缀缓存、无投机和无外部传输条件下，检查每个运行中请求各组的实时块列表。仅当一条新增 token 已落在所有组的已分配容量内，且状态管理器不回收中间块时复用空分配结果。准入、重算、页边界、回收和任何额外参数仍走原路径。命中日志为 `existing KV capacity`。
- E6 对单步内指向完全相同主、原始、压缩元数据对象且头布局等参数相同的 BF16 解码层只构建一次调度信息；原始索引器压缩比为 1，已得到每行有效长度，GBSA 直接读取该结果。日志为两条 `Reusing`。E7 另外尝试用 Triton 合并 PLE 历史取数和无效行填充，最终是否包含以本报告选用版本和 best.patch 为准。
- 所有纳入候选均通过 run.py accuracy 原始参考的六条真实文本与 token 比对。随机长文本另见 compare.txt（日志、场景、请求数、全文相等条数、总字符数），并非逐条完全相等。原始服务两次 16K 测试也只有 10/32 全文相同，第二次动态附加失败，没有采到设备数据。不能据此认定随机长文本完全一致，未将随机吞吐用例当作准确率证明。
- 相邻候选多数只有一轮配对，小幅变化可能含运行噪声。结果仅适用于本机、本模型和测试形状。三波如已完成，其基准为并发 32 原始 4K 1006.9525、16K 560.5799，见表内带 3waves 的记录。

## 最终文件校验

对应原生基线执行 `git apply --cached --check`，校验日志见 best.verify。

当前报告生成时间为 2026-12-31T07:03:33.053950+00:00。

## 复核索引

- 原生单波使用 ref.log 中的两组路径。三波 E6 对应 e63.test 与 restored.service，后者从 E7 回退后重新启动，运行中保留服务 PID 见 restored.pid。E6 在两种长度的三波结果均有正收益，恢复后日志未观察到抢占。
- 首次部署 E6 的时间见 e6.launch / e6.test，真实回退重新拉起同一版耗时见 experiments.jsonl 的 restore-e6。准备阶段以及上一轮尚未结束时写入源码的等待已计入总时长。e1/e3 采集运行与同版本正式运行进程相同，单独记录采集和正式计时。
- audit.txt 对不同 experiment_id、启动参数、准确性文件、逐项 validated 和补丁哈希独立复核。服务层日志及脚本存于 /lab。E7 虽在 4K 更快，16K 相对 E6 略低，因此最终选择 E6；无需应用 E7 的改动。

