# 实验与复核

先阅读[测评方法](../docs/BENCHMARK.md)、[实机验收](../docs/VALIDATION.md)和[失败记录](../docs/failure-notes.md)。所有命令均从仓库根目录执行。`python -B audit_v4.py` 使用已归档的 [V4 证据](evidence4/)，不会启动设备。

| 入口 | 用途 |
|---|---|
| `signed_test` | 私有 HTTP、签名、组合更新、拒绝错误制品和撤销 |
| `coverage_test` | 入口、调度参数及 KV 物理容量覆盖 |
| `sweep` | 批量绑定、图规格、错误候选与逐次撤销 |
| `warm_test`、`topology_test` | 独立生命周期原型 |
| `lab` | 隔离实验夹具，仅用于可信开发环境 |

在专用昇腾镜像中使用 `bash run.sh <新目录> <逻辑设备列表> <TP> <入口>`。按测试说明先构建原生包并检查设备分配。对比不同实现时使用相同权重、输入、图模式、采样策略和计时区间，区分更新总耗时、暂停时间、首请求以及稳态性能。
