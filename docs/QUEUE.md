# 多卡运行与复测

## 启动差异

镜像 aa3c8b28c555 预置 TASK_QUEUE_ENABLE=1。仅使用 shell 的 `TASK_QUEUE_ENABLE=${TASK_QUEUE_ENABLE:-0}` 不能覆盖这个值。早期 HTTP 双卡复验中进程实际继承 1，在第 11 次提交并完成聊天后，下一条更新等待并触发监护超时。现有 [serve_local.sh](../serve_local.sh) 对多个逻辑设备默认显式设置 0，打印启动值。仅为独立复现问题时才应使用 RSI_TASK_QUEUE_ENABLE 覆盖。单卡不变。

运行多卡独立基准时，直接用 `TASK_QUEUE_ENABLE=0` 前缀；它们不经过服务启动脚本。关闭队列和停用 vLLM 的异步调度相互独立。此次更改根据真实复验选择，不能证明是卡死的唯一原因。需要再评估对性能的影响。

## 反向测试

先安装全部 257 个 Worker 站点，再让模型只在某一个批量下把隐藏状态置零。短提示的预填充行数至少是 11，只有对应解码规格会命中错误分支。要求每次都因数值不一致拒绝，保持旧版本和旧候选摘要，重建旧图后再次验证，最后逐次撤销 6 项批量更新并检查完整参数摘要。

| 模式 | TP | 运行记录 | 1、2、4、8 行错误版本的拒绝及恢复耗时，秒 |
|---|---:|---|---|
| 可分段 PIECEWISE | 1 | [negpw](../benchmarks/evidence4/negpw-sweep.jsonl) | 5.41、5.26、5.34、5.47 |
| FULL | 2 | [noqueue](../benchmarks/evidence4/noqueue-sweep.jsonl) | 5.03、5.05、5.06、5.02 |
| FULL_DECODE_ONLY | 2 | [noqueue2](../benchmarks/evidence4/noqueue2-sweep.jsonl) | 5.06、5.16、5.13、5.09 |

以上均是隔离试验单次观测，含准备、重捕、验收及失败撤销。不能用作线上停顿 SLA。两个 TP2 实验显式关闭设备任务队列，并使用 Gloo CPU 组同步点。初版未显式关闭任务队列时多次等待，详见 [异常记录](failure-notes.md)。

```bash
TASK_QUEUE_ENABLE=0 RSI_TRACE=/lab/full4 TEST_MODE=FULL bash run.sh full4 0,1 2 sweep
TASK_QUEUE_ENABLE=0 RSI_TRACE=/lab/decode4 bash run.sh decode4 0,1 2 sweep
```

## 验收口径

- 265 个入口指 8 个主机钩子和 257 个 Worker 入口。8 个主机钩子同时生效的试验和 257 个 Worker 入口同时生效的试验分开进行。不能将两者相加声称 265 处一次原子更新。
- 36 个 Triton 入口来自同一激活算法在不同层的调用。37 个原生入口共用同一 ABI。覆盖层号不等于覆盖所有内核类型。
- 255 个图关联入口是 36 个激活、182 个 forward 和 37 个原生站点。负例确认模型输出的各解码规格能被检测；没有逐个站点、逐个形状注入独立错误。
- 镜像、模型、卡型或并行参数改变后需要重新跑验收。