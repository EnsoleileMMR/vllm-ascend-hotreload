# 双卡连续重捕的异常与处置

[最终结论](V4-SUMMARY.md)　·　[多卡复测](QUEUE.md)　·　[实测汇总](V4-results.json)

测试在完全独立的实验进程运行。不得从任意一次成功推断适用于所有设备拓扑或长期服务。观察数据保存在 [进程阶段摘要](../benchmarks/evidence4/faults.json)。本页的“第几版”均为该次实验的本地事务编号。

| 试验 | 做了什么 | 直接观察 | 能下的结论 |
|---|---|---|---|
| [negfull](../benchmarks/evidence4/negfull-sweep.jsonl) | TP2 FULL，36 层激活、显式 MLP、其他 forward 逐批替换 | 5 次提交后没有下一个回执。主进程出现 10 次共享内存广播等待。实验容器达到限时后退出 | 最后一个确认版本为 5，后续事务结果未知。不能声称回滚成功 |
| [diagfull](../benchmarks/evidence4/diagfull-sweep.jsonl) | 另一对卡，记录引擎和各 rank 阶段 | 6 次成功，257 个 Worker 入口被命中。第一个错误候选进入 rebuild 后未正常返回，约 120.49 秒后进入 QUARANTINED | 两个 rank 都收到了重建命令，隔离成功，未验证可原地恢复 |
| [fence](../benchmarks/evidence4/fence-sweep.jsonl) | 新增 Gloo CPU 组同步点，旧图释放前、新池准备后、新图录制后会合 | 到版本 6，第一个错误候选触发撤销，两个 rank 均完成 graph_captured。引擎在恢复验证的 generate 4 等待，未收到结束回执。实验超时退出 | 单独同步无法消除问题。文字日志只显示上层等待，不足以定位哪个硬件调用出错 |
| [noqueue](../benchmarks/evidence4/noqueue-sweep.jsonl) | 保留同步点，进程启动前设置 TASK_QUEUE_ENABLE=0，TP2 FULL | 257 个入口均命中，4 个按解码形状置零的错误版均被拒绝，12 次提交或撤销完成。两个 rank 的权重摘要前后一致 | 在此配置中通过。调度时序、卡对、运行次序等也可能影响复现，不能宣称根因已经消除 |

**当前处理**　多卡私有 HTTP 启动脚本默认显式设置 TASK_QUEUE_ENABLE=0，若需复现实验可用 RSI_TASK_QUEUE_ENABLE 覆盖。它与关闭 vLLM 的 async_scheduling 是两项独立配置。禁用设备任务队列可能改变吞吐和尾延迟，当前没有量化其性能代价。原始 run.sh 用于复验，需在命令行显式设置该变量。生产评估必须保留独立监护进程，不能仅依赖 Worker RPC 超时。镜像会把过短的 execute_model 超时提升到 3000 秒，内部 generate 等待可能超过事务 RPC 的 120 秒。

**复验命令**　下列命令需在两张已独占的获准设备上运行，先在独立目录准备签名用测试制品和编译所需原生库。诊断文件只写本次实验目录。

```bash
TASK_QUEUE_ENABLE=0 RSI_TRACE=/lab/repro4 TEST_MODE=FULL bash run.sh repro4 0,1 2 sweep
```

只有返回成功、末行 passed 为 true、四个错误版本均被拒绝、全量权重和初始状态均已恢复，才判定单轮通过。历史异常不因后续重试成功而从统计中删除。