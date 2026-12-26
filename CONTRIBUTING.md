# 参与共建

先阅读[项目范围](README.md)、[路线图](ROADMAP.md)与[上游落位](docs/UPSTREAM.md)。设计讨论使用 [Issue](https://github.com/EnsoleileMMR/vllm-ascend-hotreload/issues)，按任务编号搜索后再认领，避免多人重复实现。

## 一次贡献的流程

1. 在 Issue 写明变更入口、基线、参与 Rank、失效的资源和不能支持的场景。涉及协议、共享状态或 ABI 时，先写清兼容和恢复方案。
2. 从最新 main 创建短分支，例如 `feat/l2-graph-plan` 或 `fix/l0-dispatch-hit`。一次 PR 聚焦一个可独立验收的行为。更新公开接口时同步修改文档和负例。
3. 在独立 Linux 测试环境按[首页](README.md)运行单测。提交前执行 `python -B -m unittest tests.test_repository` 和 `git diff --check`。只有 CPU 检查时，明确列出未测设备路径。
4. 设备实验必须在分配给自己的隔离实例上运行。提交流程、输入摘要、关键结果与拒绝/恢复证据。不要提交模型、密钥、内部主机名、用户请求、二进制和临时输出。
5. 按 PR 模板申请评审。影响多卡、计算图或 ABI 时，建议邀请对应模块和测评方向的同事交叉检查。公开署名由参与者确认。

## 改动放在哪里

| 改动 | 目录 | 最小证据 |
|---|---|---|
| 协议与事务 | `vllm_ascend_hotreload/api/`、`runtime.py` | 重复请求、过期版本、故障恢复 |
| Worker 与设备 | `vllm_ascend_hotreload/worker.py`、`native/` | 真实命中、回滚、每 Rank 及图规格检查 |
| 入口与候选 | `rsi_sites.py`、`candidates/` | 更新入口表、等价版本和错误版本 |
| 测评与工具 | `tests/`、`benchmarks/`、`tools/` | 正例、负例、独立参考结果和复现命令 |

## 从平铺目录迁移

所有命令都从仓库根目录运行。`python -B audit_v4.py`、`bash run.sh`、`bash serve_local.sh` 和 `bash native/build.sh` 保持原入口。现有私有实例应先结束实验，在新目录启动。

| 旧入口 | 当前入口 |
|---|---|
| `from product import open_runtime` | `from vllm_ascend_hotreload.product import open_runtime` |
| `worker.AscendExtension` | `vllm_ascend_hotreload.worker.AscendExtension` |
| `python -m rsi_api.release` | `python -m vllm_ascend_hotreload.api.release` |
| `python registry_export.py` | `python -m tools.registry_export` |
| `python source_map.py ROOT OUT` | `python -m tools.source_map ROOT OUT` |
| `python test_protocol.py` | `python -m unittest tests.test_protocol` |

历史证据固定在 `benchmarks/evidence4/`。新实验使用独立目录，例如先创建 `.runs/`，再将 `.runs/experiment-01` 作为运行目录。新增测评请记录基线、样本量和失败轮次，避免覆盖历史记录。
