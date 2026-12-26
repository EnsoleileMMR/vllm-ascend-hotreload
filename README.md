# vLLM-Ascend Hot Reload (RSI V4)

[总体架构设计稿](ARCHITECTURE.md) 描述后续规划。当前实现以本文和实测记录为准。

独立运行的昇腾推理引擎热更新框架。通过私有 HTTP 接口切换已批准的 Python、Triton 和原生算子实现，按需重新捕获 ACLGraph，验证候选并支持回滚。

[最终结论](V4-SUMMARY.md)　·　[多卡复测](QUEUE.md)　·　[实测汇总](V4-results.json)

**推荐先读 [L0～L6 源码与能力边界](L0-L6.md)，再看 [验证记录](VALIDATION.md) 和 [双卡异常](failure-notes.md)。** V4 适用于隔离环境中的 Qwen3-8B BF16，仍有阻止生产上线的风险。未经验证的变更不应接入用户流量。

- [bindings.csv](bindings.csv) 列出 265 个有名称的代码站点，以及配置和独立生命周期入口。可按下方命令在本地生成源码检索页。
- [V4-results.json](V4-results.json) 由 [audit_v4.py](audit_v4.py) 离线复算，证据来自 evidence4 目录的分阶段记录。保留了失败试验。
- [HTTP.md](HTTP.md) 给出私有服务的签名、启动及调用示例。V4 增加了主机钩子、多层绑定、批量请求和长预填充门禁。原先的单站点请求格式继续使用。
- L5 由 [warm.py](warm.py) 负责，L6 由 [topology.py](topology.py) 负责。这两个入口的生命周期和 HTTP 主服务相互独立。
- 管理接口没有“给任意 Python 文件打补丁”的权限。每个候选要经过代码审查、签名、部署、批准和实测。签名证明来自可信发布者，无法消除代码逻辑错误。

## 目录指引

```text
rsi_sites.py             所有代码入口、层号、实际对象路径
inspect_change.py        离线 AST 差异审查
source_map.py + map.html 桌面快照的目录、文件、方法索引
registry_export.py       导出 bindings.csv
rsi_api/
  protocol.py            HTTP 请求体和可用站点
  release.py             签名制品与精度批准
  serving.py             规划、应用、撤销和恢复
  journal.py             事务意图、回执、检查点
  supervisor.py          超时、隔离和有限重启
host_sites.py            主机 L0 方法和 L4 长预填充
runtime.py + worker.py   多 rank 事务、版本和图重捕
native/                  Ascend C、C++、离线构建缓存
physical.py + budget.py  KV 物理容量、准入及 token 预算
warm.py + topology.py    L5 驻卡重挂和 L6 并行布局变更
evidence4/               验收记录，包含未完成试验
```

## 快速复核

```bash
python -B audit_v4.py
python -B registry_export.py
python -B source_map.py "/path/to/vllm源码-1214" ../rsi-map
```

服务使用独立新目录。默认图模式 FULL_DECODE_ONLY。可以在启动前显式设置 RSI_GRAPH_MODE 为 EAGER、FULL 或 PIECEWISE；PIECEWISE 启动脚本会启用运行时分段。默认不启用 torch.compile。不同模式下的证据请按试验表分别核对，不能把单卡结果推广到任意 TP。带任务队列的 TP2 连续重捕曾复现多次等待，多设备私有启动脚本默认覆盖镜像的 TASK_QUEUE_ENABLE=1，显式设置为 0。

早期源码快照可从 Git 提交历史查看。当前版本的实验操作及适用范围见 [验证记录](VALIDATION.md)。
