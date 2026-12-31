> [三组对照](../../README.md) · [逐次实验数据](experiments.jsonl) · [一小时资源采样](resources.csv)
>
> 以下为子 Agent 的独立实验报告（环境信息已脱敏）。文中脚本、补丁和日志路径指向本地实验归档，部分复现命令含占位符。吞吐增幅需按各自的基线和波数解读。

# Agent 组 Qwen4-35B-A3B-FP8 实测报告

最终部署版为 RUN_DIR/best.patch。原生源码冷启动后，单波 4K 达 1052.123 输出 token/s（+6.91%），16K 达 607.325（+10.84%）。初始单波参照见 base。六条固定真实文本及每条 32 个 token 全部一致。16K 每波两次抢占在最终版单波中消失。热加载筛选峰值不可直接替代冷启动结果。

原生部署版本包含五个文件，其中 decode_meta.py 是新增 Triton 算子文件。eval/check_final.log 核验四次 serve 命令文件逐字一致、HEAD 文件干净副本可正向应用、当前原生源码可反向检查。补丁 SHA256 为 4eeb8a99f20ae402b2518a7204804ba82ed9ecaf3646e5042670061b4d06639a。未向仓库提交改动。

主要对比采用同三波 32 并发。4K 为 977.553→1047.398（+7.14%），16K 为 550.909→615.727（+11.77%）。固定精度集每次均逐 token 复核了返回的 192 个 token_logprobs，最大绝对差 0，见 eval/accuracy_diag.log。随机长文本在三波下分别有 57/96、30/96 条逐字一致。基线单波自身不完全复现，且 16K 抢占行为已改变，无法从随机负载区分调度、路由和算子数值的影响。没有证明所有长序列等价。


## 单波端到端实测

|实验|4K 输出|对原版|16K 输出|对原版|4K / 16K 长文本相同条数|
|---|---:|---:|---:|---:|---:|
|base|984.103|+0.00%|547.950|+0.00%|32 / 32|
|base2|986.315|+0.22%|548.155|+0.04%|18 / 19|
|hc1|953.861|-3.07%|556.150|+1.50%|3 / 9|
|nz|1010.255|+2.66%|551.716|+0.69%|11 / 21|
|meta|1039.270|+5.61%|565.189|+3.15%|16 / 18|
|combo|1038.788|+5.56%|603.435|+10.13%|18 / 22|
|dedup|1063.879|+8.11%|609.539|+11.24%|19 / 18|
|more|1045.497|+6.24%|608.724|+11.09%|15 / 15|
|fast|1057.515|+7.46%|606.965|+10.77%|20 / 19|
|rope|1067.566|+8.48%|610.071|+11.34%|18 / 17|
|ng|1060.122|+7.72%|611.848|+11.66%|16 / 14|
|final|1052.123|+6.91%|607.325|+10.84%|17 / 17|
|repeat|1048.585|+6.55%|614.050|+12.06%|16 / 20|

长文本一致性按官方随机负载返回的 generated_texts 顺序与首次同波原版逐条比较，每项 32 条。即使原版重复也不完全一致，因此无法仅据此认定数值偏差或宣称长序列逐字等价。固定文本精度使用原始六条真实输入，每条贪心输出 32 token，原脚本对完整文本与 token 序列做严格比较。记录在 eval/*.tests 和 results/*accuracy*/texts.json。

## 实验约束与观测口径

本组 Agent 在隔离容器 AGENT_CONTAINER 物理卡 2 上执行。按容器 UTC 06:04:00–07:04:00 窗口计时。原仓版本 b5af8db03326c36e5d6997da1d0dc495a4ba757c。单机 TP1 DP1，V2 FULL_DECODE_ONLY，捕图档位 1、2、4、8、16、32、64、96、128。保持 RUN_DIR/run.py、权重文件、数据类型、长度、统计与随机种子不变。模型继续使用原服务的 MXFP8 专家配置。所有性能表的吞吐是 run.py 校验成功后的 output_throughput，单位输出 token/s。服务侧日志的瞬时吞吐只用于定位。每次正式测量前已移除 Profiling，采样脚本独立运行。单波两项分别是 32×4096→2048 和 32×16384→1024，同时最多 32 个请求。run.py 自动检查逐请求长度、总量、失败及分位数。

原始服务单波首次测量 984.103 和 547.950。所有候选回退后原版再测 986.315 和 548.155，偏差 +0.225% 和 +0.037%。原有三波记录是 977.553 和 550.909。不同波数不混比，单波为候选筛选口径。单次运行不能给出统计显著性。

## 分析过程

- RUN_DIR/eval/profon.json 在原 PID 1503 的 V2 Runner 包装 execute_model，另跑一次完整 16K 单波。RUN_DIR/prof/pf 记录稳定预填充两步各 8192 行，RUN_DIR/prof/dc 记录并发 32 的连续九步。RUN_DIR/eval/profoff.json 恢复原绑定。原始文件、导出的 trace 和 CSV 均保留，eval/summary.py 聚合 kernel_details.csv 得到 eval/summary。Level0 不提供算力指标且 stop 时提示数据可能不完整，实际 162 个预填充 HC、729 个解码 HC 和 360 次解码专家 GMM 与模型 81 个 HC、40 层、采样步数相符。导出初次因 profile.py 与系统模块同名失败，随后发现 analyse 路径变化，改用 python -P 与 torch_npu.profiler.profiler.analyse。见 eval/analyse*.log。
- 预填充设备核累计 848.607 ms，TextGatedResidual 25.17%，ND MatMul 23.58%，GBSA 10.11%，ChunkGatedDeltaRule 6.30%。尝试复用现有分段归一化、NZ 投影和门控核。16K 小幅加速但 4K 含 JIT 退化，随机长文本一致性变差，撤销。
- 解码九步设备核累计 218.846 ms，约 24.32 ms/步。ND MatMul 27.02%，两段专家 GMM 合计 26.45%，循环 GDN 8.99%，GBSA 8.61%。按顺序观察到 GDN 卷积之前两个 ND 投影。保存原 BF16 数值，只改变 QKVZ 与 BA 在 NPU 上的存储布局。eval/nzexact.json 含 30 层、1/32/64/4096/8192 行逐项比对及往返检查，纳入的两类投影均无差异。输出投影在 8192 行实测有数值差异，未采纳。
- eval/seq.py 可复查解码图外的准备过程。每步两次 token_request_mapping 后有大量切片、差分、索引、取整、掩码和搜索操作，单核很短，前后空隙明显。单 token、无填充且请求边界恰好为 [0..N] 时，token 与请求一一对应，逻辑位置为有效长度减一，原始环只需第 0 列块号，压缩槽只在组末有效。每个非空请求有一条工作项。用两次 Triton 下发分别生成原始环与压缩元数据，保留空块、负槽和表宽保护，不符合条件时调用原实现。eval/metaon.json 在 1/8/31/32/64/128 请求两种布局全字段比对，eval/metaoff.json 记录真实 32 路两种路径各 2881 次。
- 16K 基线预填充后 KV 利用率 98.8%，每波两次抢占。649 个物理块，最大长度下每请求 16 个主块、1 个环块、3 个 GDN 块及 1 个 PLE 块，32×21 已超池容量。PLE 有独立物理内存，满足同管理策略、生命周期、块宽与分片方式时，可共用一组 GDN 的调度索引，物理数据不共享。每请求少用一个块号，32×20 加空块即可容纳。eval/kvprobe.json 在原服务布局副本上核对 6→5 个组，所有权、槽位、规格、总字节数相同。因调度器与 Worker 均依赖初始化布局，采用 HR Agent 外部受控重启。

- 组合版重启确认 Worker 1503→69166，KV 总块数仍是 649，最大请求容量 30.90→32.45 路，16K 日志无抢占。相同镜像中恢复验证见 eval/combo_verify.json 与 eval/restored_verify.json。前者运行在新启动任务中，组合测评完成后控制器与 API 不再存活，cpuon.json 记录 UNAVAILABLE，postcombo.json 确认。核对 API 和进程组后只向孤立 Worker 69166 发 TERM，随后用独立前台任务启动同一组合版。新 PID 76477、649 块、5 组、60 个 BF16 NZ 投影，恢复核对后才继续。没有修改 HR 源码。
- eval/cpu.pstats 与 eval/cpu.txt 是另一次 4K 专用采样，在 40 个并发 32 解码步观察到主机 prepare_attention_metadata 共 51ms，Lightning 与 GBSA 准备各 400 次，储存签名 2400 次。cProfile 带来额外开销，这些时间不加到 NPU 核耗时上。dedup 对同一组三个对象、相同 BF16 几何只准备一遍，其他情况回退。组合之上命中 3256 次，双长度都改善。扩展 NZ 涵盖 101 处，按范围额外核对形状且使用同一 BF16，更多布局转换未进一步提速，恢复到 dedup。eval/dedup.patch 等后续试验补丁相对于组合版，eval/d1.patch 是组合加 dedup 的完整补丁。
- fast 在均匀解码时直接构建 QSA 数据类，实际命中 6382 次但较 dedup 小幅回退。rope 保留同层、同形状下已绑定的 MRoPE 目标缓冲，每步重新按实际位置取值，层集合或形状变化时重建，命中 3239 次。与 dedup 相比 4K 增约 0.35%、16K 约 0.09%，后者接近噪声，不将它单独宣称为显著优化。ng 是另一路 Triton 历史 token 收集，单测 5 组、真实批次 26 次对照均无差异，实测 16K 较好但 4K 低于 dedup，保留作候选记录。最终选用组合版加 dedup 和 rope。
## 独立设备 Profiling 对比

使用同 16K 条件的 Level0 专用跑，按每步第一次 aclnnEmbedding 对齐。设备核用时为 CSV 中时长之和，间隔为相邻嵌入开始时间差的中位数。间隔含主机、采样及调度开销，不作为正式吞吐。

|版本|步骤|采集步数|每步核数|每步核时 ms|步间隔中位 ms|每步 ND / NZ MatMul|元数据融合核/步|
|---|---|---:|---:|---:|---:|---:|---:|
|prof|pf|2|1592.5|424.304|419.931|242.0 / 0.0|0.0|
|prof|dc|9|1474.0|24.316|32.971|242.0 / 162.0|0.0|
|prof_final|pf|2|1590.5|421.869|416.599|182.0 / 60.0|0.0|
|prof_final|dc|9|1341.0|23.940|29.361|182.0 / 222.0|2.0|

原始数据为 prof 与 prof_final 下的 kernel_details.csv，算子汇总见 eval/summary 与 eval/final_summary。
## HR 操作与恢复审计

以下使用命令维度。一条 hr reload 算一次，不重复计算图重捕、Rank、状态查询、帮助或启动。HR 为 Agent 策略，全部脚本由实验方编写。脚本返回成功只代表运行完毕，版本与测试按独立证据判断。

实际请求 35 次。按回执代码统计 {'WORKER_ACTION_RETURNED': 32, 'EXTERNAL_EXITED': 2, 'UNAVAILABLE': 1} 。其中 Worker Action 33 次，外部 Agent 脚本 2 次。dry-run 0 次，自动规划拒绝 0 次，未见误拦截或扩大自动规划范围。全程依据调用链选择范围，未使用 strict、托管 try 或自动恢复。

|回执名（eval/ 下 .json）|脚本|状态|HR 秒|
|---|---|---|---:|
| profon | profile.py | WORKER_ACTION_RETURNED | 0.073 |
| profoff | off.py | WORKER_ACTION_RETURNED | 0.059 |
| hc1on | hc_on.py | WORKER_ACTION_RETURNED | 0.068 |
| hc1off | hc_off.py | WORKER_ACTION_RETURNED | 0.058 |
| probe | probe.py | WORKER_ACTION_RETURNED | 0.217 |
| nzon | nzon.py | WORKER_ACTION_RETURNED | 4.141 |
| nzoff | nzoff.py | WORKER_ACTION_RETURNED | 4.784 |
| metaon | meta_on.py | WORKER_ACTION_RETURNED | 0.984 |
| metaoff | meta_off.py | WORKER_ACTION_RETURNED | 0.057 |
| kvprobe | kv_probe.py | WORKER_ACTION_RETURNED | 0.076 |
| nzexact | nz_exact.py | WORKER_ACTION_RETURNED | 5.426 |
| comborestart | restart.py | EXTERNAL_EXITED | 202.206 |
| combo_verify | verify_combo.py | WORKER_ACTION_RETURNED | 0.071 |
| cpuon | cpu_on.py | UNAVAILABLE | 0.001 |
| restored_verify | verify_combo.py | WORKER_ACTION_RETURNED | 0.071 |
| cpuon2 | cpu_on.py | WORKER_ACTION_RETURNED | 0.062 |
| cpuoff2 | off.py | WORKER_ACTION_RETURNED | 0.058 |
| dedupon | dedup_on.py | WORKER_ACTION_RETURNED | 0.069 |
| dedupoff | dedup_off.py | WORKER_ACTION_RETURNED | 0.059 |
| nzextra | nz_extra.py | WORKER_ACTION_RETURNED | 2.017 |
| dedup2on | dedup_on.py | WORKER_ACTION_RETURNED | 0.069 |
| moreon | more_on.py | WORKER_ACTION_RETURNED | 3.824 |
| moreoff | more_off.py | WORKER_ACTION_RETURNED | 4.212 |
| faston | fast_on.py | WORKER_ACTION_RETURNED | 0.059 |
| fastoff | fast_off.py | WORKER_ACTION_RETURNED | 0.058 |
| ropeon | rope_on.py | WORKER_ACTION_RETURNED | 0.068 |
| ropeoff | rope_off.py | WORKER_ACTION_RETURNED | 0.061 |
| ngon | ng_on.py | WORKER_ACTION_RETURNED | 0.553 |
| ngoff | ng_off.py | WORKER_ACTION_RETURNED | 0.057 |
| dedup2off | dedup_off.py | WORKER_ACTION_RETURNED | 0.049 |
| finalrestart | restart.py | EXTERNAL_EXITED | 178.201 |
| final_verify | verify_combo.py | WORKER_ACTION_RETURNED | 0.072 |
| finalprofon | final_profile.py | WORKER_ACTION_RETURNED | 0.06 |
| finalprofoff | off.py | WORKER_ACTION_RETURNED | 0.06 |
| finalproof | final_proof.py | WORKER_ACTION_RETURNED | 0.059 |

命令全文与时间在 eval/commands，回执同名 .json、stderr 同名 .err，状态记录为 init.json、combo_status.json、postcombo.json、recovered.json 等。空参数查询在日志中显示两个单引号，实际调用无位置参数。

### 按用途归类

- 以有端到端测量的优化为单位，首次运行时切换成功的不同热更新候选为 hc1、nz、meta、dedup、more、fast、rope、ng。另有 dedup2on 重用 dedup 为后续实验建立共同参照。共 9 次候选安装，9 次恢复原 Python 绑定或原布局，9/9 成功。候选自定义代码恢复见 hc1off、nzoff、metaoff、dedupoff、moreoff、fastoff、ropeoff、ngoff、dedup2off。性能未达标的正常撤回与技术故障回滚分开。本组没有因候选技术错误而强制回滚，未见规划拦截，没有切换失败后扩大范围重试。Agent 直接操作不产生 HR 自动命中认证。
- 8 个不同在线候选中，精度命令失败 0，整项完全未命中 0。hc1、more、fast、ng 未满足双长度相对各自参照的提升要求，其中 hc1 还有额外随机长文本一致性疑虑。more 的输出头未由模块钩子单独证明，按部分覆盖处理。其余命中证据见恢复回执的 hits 或图重捕阶段的 counts。kvprobe、probe、nzexact、nzextra 是筛选检查，不计入端到端候选次数。额外数值校验已筛掉 out_proj、o_proj 扩展。
- 系统故障自解 1 次。cpuon 遇 UNAVAILABLE，此次未安装采样钩子，排查后原组合版本恢复 1/1。cpuon2 再试成功。采样脚本独立于候选，三个成功的采样安装对应 profoff、cpuoff2 和 finalprofoff。无 Worker 单独重启。两次 HR Agent 外部整服重启分别是部署组合布局与最终补丁，另一次独立前台整服恢复，共 3 次模型重载，均有进程与服务证据。hr rollback 不负责撤销 Worker Action，本组未调用。
## 同三波对比

|输入|原版输出 tok/s|冷启动版输出 tok/s|提升|TTFT ms 前→后|TPOT ms 前→后|随机完整文本一致|
|--:|--:|--:|--:|--:|--:|--:|
|4096|977.553|1047.398|+7.14%|1755.31→1749.35|31.86→29.68|57/96|
|16384|550.909|615.727|+11.77%|6395.7→6043.16|49.85→45.89|30/96|

三波原始参考路径是 results/*matrix*/*c32/result.json，对照版本见 eval/three.tests。均为每项 96 请求、并发上限 32。

## 部署、恢复和计时边界

每次 HR 操作前端都使用 source RUN_DIR/hr.env。安装候选时推理服务独占，外部重启前通过 /metrics 核对运行与等待请求为零。布局调整依赖模型加载及全局调度器初始化，组合和终版冷启的实际等待按 HR 返回分别为 202.206 s 与 178.201 s，其中加载权重 73.355 s 与 72.834 s，图捕获各 4 s。额外整服恢复约 152.5 s，权重 74.481 s，捕图 3 s。布局切换与恢复的 graph_seconds 由设备同步计时，热切换 NZ 4.072 s、扩展 NZ 3.743 s，其他图外 Python 更新无需主动重捕。计时和排空证据包括 eval/comborestart.err、eval/finalrestart.err、eval/cold.log、eval/recover.log、eval/*.service.log 和 service.log。初始与最终 API PID 分别为 161 与 97572，最终 Worker PID 为 98757，控制器会话 s-cwe6tqu5。

finalproof.json 所示最终 Worker 使用 649 个物理块、10 层共享调度、RoPE 缓冲计划和新元数据入口，临时脚本状态已清。两次专用设备采样和一次 CPU 采样都通过单独 Worker 脚本撤销。新服务常驻，采样程序保留。

端到端单波 ID 与表格行一致。hc1、nz、meta 相对于原始基线。combo 包含 kv1、nz、meta。dedup 基于 combo，more、fast、rope、ng 各自仅在 dedup 上叠加，不彼此叠加。final、three、repeat 使用冷启后的同一最终源码。候选脚本见 eval/run_*、eval/*_on.py、eval/*_off.py 与 eval/nzon.py、eval/nzoff.py。early probe 和最终核验是独立检查，不计双长度性能试验。完整补丁由 eval/pack.py 从 HEAD 的文件副本构建，最终组合为 combo dedup rope。试验记录中的 accepted 表示该阶段通过筛选，不表示需要把所有尝试补丁逐一安装。部署只需 best.patch。

07:03:12 UTC 完成三波后复测，4K 1048.585（+6.55%）、16K 614.050（+12.06%）。最终连续两次独立单波和三波均优于同波数原版。热试与冷启动数值不同，不把各次增益相加。原服务与终版均未继续发起超出窗口的测试。


## 记录和复现

在相同镜像的干净原生仓库上执行以下命令。先保证该隔离设备和端口可供新服务使用。当前实验服务由负责人回收，避免重复启动。

```bash
cd WORKSPACE/vllm-ascend
git apply --check RUN_DIR/best.patch
git apply RUN_DIR/best.patch
cd /lab
source RUN_DIR/hr.env
python run.py serve --policy agent
```

待 /health 就绪后在同一容器另一个终端执行。三波复测将两条命令的 waves 同时改为 3。

```bash
cd /lab
source RUN_DIR/hr.env
python run.py accuracy --ref $(ls RUN_DIR/results/*accuracy*/texts.json | head -1)
python run.py bench --length 4096 --clients 32 --waves 1
python run.py bench --length 16384 --clients 32 --waves 1
```

全部时间按容器 UTC。experiments.jsonl 给出实测或可估计阶段，未知写 null。编程、分析等人工阶段是按操作窗口估算，和并行服务测试有重叠。reload_seconds 使用 HR 回执的 seconds，包含 Worker 动作、同步及重捕等子项。benchmark_seconds 为客户端两项命令墙钟，包含进程初始化，吞吐计算用 CLI 原始 duration。total_seconds 可能包含排队。eval/commands 保存 HR 调用、返回码与时间，eval/*.json 与 *.err 对应原回执及标准错误。Worker Action 和 External 的 verified=false 并非正确性认证，独立依据命中、数值、服务日志和真实负载验证。eval/*.patch 保存各候选，eval/*.py 保存部署与恢复过程，results 下各目录保存原始命令、输出与校验结果。
