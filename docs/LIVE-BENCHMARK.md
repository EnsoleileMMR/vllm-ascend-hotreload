# 如何验收一次在线更新

先按[使用指南](LIVE.md)启动独占实例。所有测试固定模型版本、分词器、镜像、设备和推理配置。保留基准和候选的进程、模型、输入及时间证据。以下示例沿用服务名 `demo`，需要在仓库根目录执行。

## 1. 先验证测评本身能发现错误

| 维度 | 通过条件 | 负例与局限 |
|---|---|---|
| 可重复性 | 基准连续两次生成的 token、Top-k 集合及各项对数概率一致 | MoE 改变组合批次可能改变结果。基准漂移时终止，不自动放宽容差 |
| 生效 | 实际使用的 owner 和摘要匹配，真实请求后调用或回放计数增加 | 提前编译成功、接口 200、显存变化都不能单独作证 |
| 精度 | 每个 Worker 的完整 logits 摘要相等且全为有限值。另比生成序列和固定前缀对应概率 | 在测试实例引入错误输出，必须拒绝并恢复。调度改变分批时按请求单独比较 |
| 图与别名 | 各 rank 都命中预期调用者。每个完整图桶都录到候选且有回放。撤销后捕获计划一致 | 注入新别名、替换图管理器、仅预热未录制、漏一个桶都应失败 |
| 存储与边界 | 核对参数和 KV 张量地址、形状、步长、设备及进程组。原生探针核对前后保护区、输入、输出和异常参数 | 哨兵无法发现所有越界读或瞬时写。额外的完整参数读回不覆盖 KV 内容、非参数缓冲区或设备内部临时状态 |
| 生命周期 | 更新后和撤销后分别采样 RSS、分配量、保留量、峰值和 FD，报告预热后趋势 | 峰值是进程级历史峰值。保留内存和当前已分配内存分别统计。仅看一次首尾差无法证明不会泄漏 |
| 并发及恢复 | 已开始的 SSE 流继续发送，新请求受限，版本冲突拒绝，管理端断开可查回执 | 测试实例注入单 rank 拒绝。提交结果不明或恢复验证失败时，入口应保持关闭 |
| L4 预算 | 并发和每步 token 峰值命中目标，真实请求执行总量正确，越界为零 | 长预填充阈值在两个以上请求竞争时检查。对照旧配置、独立冷启动目标和回滚结果 |
| L4 KV 配额 | 各阶段必须拒绝 Q+1、能领取 Q 个不重复空闲块并原数归还。真实请求分配不能触碰保留块 | 验证 `物理块数 = 1 个系统块 + 已持有块 + 可分配额度`。物理地址和容量保持不变 |

## 2. 在线循环和证据复算

示例使用加载后确实命中的站点。换模型先查 `sites`，按其输出选取候选。新目录和请求 ID 不能与旧试验重复。

```bash
cat > cases.json <<'JSON'
[
  {"kind":"python","site":"runner.sample","variant":"observe"},
  {"kind":"triton","site":"sample.token_ranks","variant":"tile4096"},
  {"kind":"python","site":"model.forward","variant":"clone"}
]
JSON
python -m benchmarks.live_cycle --url http://127.0.0.1:8000 --model demo \
  --token-file "$RSI_LIVE_TOKEN_FILE" --specs cases.json --output run-a \
  --length 31 --tokens 6 --rounds 60 --teacher --max-rss-growth-mib 256 --max-fd-growth 8
python -m benchmarks.live_summary run-a --rounds 60 --warmup 6 \
  --require-serving --require-teacher --require-recordings --max-fd-growth 0 \
  --max-allocated-growth-bytes 0 --max-rss-growth-kb 131072 --output summary.json
```

`live_cycle` 循环执行申请、实际推理、查状态、撤销、再次推理。即使业务核对失败也会尝试撤销已确认提交的本次变更。写入版本前先将请求 ID 和版本条件存入 `requests.jsonl`。传输中断后用同一个 ID 查回执，只有撤销请求查无记录时才原样重试一次。结果仍不明确时停止试验，核对实例、回执和当前版本。配置的运行时内存阈值按初始化状态计算，完成回滚后超限则停止下一轮。离线汇总另以预热后的采样点计算趋势，仍验证预热中的每一次变更。示例阈值需要按部署要求设定。只有同一候选的有效时间样本达到 20 个才报告 p95。

`--teacher` 对第一轮每种候选固定基准输出的历史前缀，逐步查询下一 token 的对数概率。若目标 ID 不在 Top-k 内则判失败。其后各轮继续核对自回归输出和内部探针。固定前缀重算与增量解码具有不同的计算路径，两者的差值单列，不能用它来放宽版本间阈值。原始响应保留每个候选的第一轮及出错轮，完整事务记录保留在 `cycles.jsonl`。日志可能含运行标识，只发布脱敏汇总。

完整权重审计在服务空闲时使用 `ascend-hotreload ... audit`。分别在整组实验前后运行，比对同一 rank 的 `content`。耗时独立计量，不混入每次在线更新。

### 同一算子的不同分支

有些调用点会按形状选择多个内核。单次候选的 `active.stats.probe_launches` 是离线或合成预检次数，`launches` 是绑定后的调用次数，`recorded_launches` 只计实际流内录制。没有命中的声明分支列入 `not_observed`。单条内部探针会尝试 64 token 预填充和短解码，长度受上下文限制。另用边界长度和不同批量的真实请求检查其他分支。

汇总的 `kernels_by_rank` 分列每个分支有实际调用的轮数、录制过的轮数和外部请求产生额外 Python 分发的轮数。回放已录入的图不会再次触发 Python，图执行仍由桶级回放计数另行核对。加 `--require-branches` 会拒绝包含只做过合成预检分支的试验。某些设备策略不会选择全部分支，报告需明确未覆盖的符号。早期日志未细分录制符号时，符号级录制计数为零，只能按原有证据说明覆盖。

### 聊天接口与流式输出

```bash
python -m benchmarks.live_chat --url http://127.0.0.1:8000 --model demo \
  --token-file "$RSI_LIVE_TOKEN_FILE" --specs cases.json --output chat.json --tokens 12
```

在模型原生聊天模板和分词器可用时测试 `/v1/chat/completions`。默认每个候选对中、英两条输入分别发送非流式与 SSE 请求，依次测两份基线、候选和撤销后的服务，共 16 次请求。可通过 `--prompts` 指向 UTF-8 JSON 字符串数组。对同一种输入及传输方式分别核对可见文本、推理内容、token、Top-5 概率和结束原因，检查 SSE 结束标志与数量。报告保留摘要、计数和用时。不要把模板缺失、流式截断或缺少概率当作有效样本。

## 3. 独立冷启动对照

对索引 1 的候选，在一套干净的服务进程中让 Worker 首次捕获前就安装相同代码。使用与热实例完全相同的模型、TP、分词器、内存和编译配置。不要激活热更新 endpoint，也不要同时指定两个 Worker 扩展。

```bash
mkdir -m 700 cold
export PYTHONPATH="$PWD:${PYTHONPATH:-}"
export RSI_COLD_RESULTS="$PWD/cold"
export RSI_COLD_SPEC="$PWD/cold/spec.json"
python -c 'import json,sys; print(json.dumps(json.load(open("cases.json"))[1]))' > "$RSI_COLD_SPEC"
vllm serve "$MODEL" --host 127.0.0.1 --served-model-name demo --port 8001 \
  --tensor-parallel-size "$TP" --max-model-len 4096 --max-num-seqs 8 \
  --max-num-batched-tokens 2048 --no-async-scheduling --no-enable-prefix-caching \
  --enforce-eager --worker-extension-cls benchmarks.cold_worker.ColdExtension
```

上例是 Eager。对图模式将 `--enforce-eager` 换为与热实例相同的 `--compilation-config` 并保留 `TASK_QUEUE_ENABLE=0`。原生包、签名和审批目录也必须一致。另一个终端在服务就绪后测量。

```bash
python -m benchmarks.live_cold measure --run run-a --cold cold --url http://127.0.0.1:8001
```

正常关闭该冷实例，等 Worker 的结束证据写盘，再执行下列命令。校验会检查摘要、调用次数、热更新和回滚记录、五份响应及固定前缀得分。每一种候选使用独立目录。API 进程的方法和调度参数不能使用这个 Worker 扩展做冷对照。

```bash
python -m benchmarks.live_cold check --run run-a --cold cold --index 1
```

计时分开记录从启动命令到健康检查、首请求、稳态服务、更新事务、回滚和额外审计。不要只计算赋值、编译或重捕时间。硬件首次初始化、编译缓存和并发环境均会影响比较。

## 4. 并发、负例和长期稳定性

```bash
python -m benchmarks.live_faults --url http://127.0.0.1:8000 --model demo \
  --token-file "$RSI_LIVE_TOKEN_FILE" --tokens 160 --output http-check.json
python -m benchmarks.live_load run --base-url http://127.0.0.1:8000 --model demo \
  --lengths 11,31,127 --stream --output stream.json
```

故障注入仅限专用试验。服务启动前设置 `RSI_LIVE_TESTING=1` 并给 `live_faults` 加 `--test-faults`，需要至少两个 rank。测试观察 BUSY、断开管理连接、核对并发写被拒绝、确认实际流仍在发送、查回执并验证恢复。普通部署不要打开测试开关。

默认每个 Worker 的完整图重建预算为 256，申请新试验时为撤销预留一次重捕。额外故障恢复也会消耗预算，已生效版本的撤销不受预算阻挡。用 `RSI_LIVE_MAX_REBUILDS` 调节，`RSI_LIVE_MAX_RSS_MIB` 可以为每个 Worker 设置绝对 RSS 上限，默认为 0 即不额外设限。监控超限要先恢复、下线和更换实例，不能用提高上限掩盖持续增长。

### 由独立进程监测整条服务链

在 `live_cycle` 已产生 `initial.json` 和 `cycles.jsonl` 后，从与服务相同的 Linux PID 命名空间另开终端。将 `API_PID` 设为实际 API 服务进程号。

```bash
python -m benchmarks.live_processes run-a --api-pid "$API_PID" \
  --interval 60 --timeout 14400 --output memory.jsonl > memory-summary.json
```

脚本从实验记录读取 Worker PID，用启动时间和进程父子关系核验归属。它只读 `/proc`，每次独立记录 API、EngineCore、Worker 的 RSS、PSS、匿名页、私有脏页、映射数量、线程和文件句柄。单卡 EngineCore 和 Worker 在同一进程时合并计数。异常退出、更换进程、超时、试验结束仍有活动候选都会令汇总失败。进程级样本可能落在更新中间，不能替代每轮回滚后的稳定状态采样。跨进程相加 RSS 会重复计算共享页。

## 5. 参考实现与本项目的选择

[RSInfer 的协调器](https://github.com/open-agent-infra/RSInfer/blob/96e74decdb603de9a6fb595290f4c46247418f84/engine/core/change/coordinator.py) 提供了多参与者准备和决策记录的参考。这里按 API、EngineCore 与 Worker 的实际所有者分别处理。多卡更新先记录决定，再通知各 rank 提交，结果无法确认就保持隔离。日志便于调查，重启后不会自动重放任意候选。

[RedRSI-Serve 的评测实现](https://github.com/redai-studio/RedRSI-Serve/blob/3fe886c99e183d4bc37497876c088717d0f8f9e3/redrsi_serve/runtime/evaluation.py) 提供了固定前缀下比较概率的参考。这里另加生成序列、内部完整 logits、各 rank 的实际调用或录制、独立冷启动和回滚对照。两者均无需安装为服务依赖。
