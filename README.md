# vLLM-Ascend Hot Reload

在常驻昇腾推理引擎上试验代码与配置变更，检查新实现是否参与计算，并在验收失败时尝试恢复旧版本。项目面向团队共建，目标是将验证成熟的设备侧能力分批贡献到 vllm-ascend。

[参与共建](CONTRIBUTING.md) · [认领任务](ROADMAP.md) · [上游文件落位](docs/UPSTREAM.md) · [架构提案](docs/ARCHITECTURE.md) · [使用管理 API](docs/HTTP.md)

> **适用范围**　当前为独立的 V4 实验实现，需要专门启动同步独占实例。请仅在隔离环境使用经过审查的候选。当前不能接管已启动的 `vllm serve`，也未验证生产流式并发。双卡连续重捕曾阻塞，详见[故障与复测](docs/QUEUE.md)。

## 哪些能力已经验证

实机记录来自目录调整前的 Qwen3-8B BF16 单机场景。下表的数量表示模型调用位置。各场景分开验证，不能按入口数推算全仓覆盖率。

| 层级 | 已验证范围 | 关键边界 |
|---|---|---|
| L0 | 8 个主机包装入口和 2 个采样方法 | 不能任意迁移队列或替换所有缓存引用 |
| L1 | 36 层同一激活算子及显式 Helper 依赖 | 不自动发现任意内联调用者 |
| L2 | 182 个前向入口，指定 ACLGraph 模式 | 部分只测试绑定与恢复，未支持 torch.compile 内联重编译 |
| L3 | 37 个位置加载同一种 Ascend C 算子接口 | 不支持任意动态库和在线卸载 |
| L4 | 并发、每步预算、长预填充分块与 KV 容量 | 受启动容量和精度约束 |
| L5 / L6 | 单卡权重复用与单机 TP、PP 切换原型 | 独立生命周期实验，尚未接入常驻管理事务 |

详见[能力边界](docs/L0-L6.md)、[入口清单](docs/bindings.csv)、[验收记录](docs/VALIDATION.md)和[历史结果](docs/V4-SUMMARY.md)。

## 第一次运行

从仓库根目录使用 Python 3.12。只复核历史记录无需安装设备库或下载模型。

```bash
python -B audit_v4.py
python -B -m unittest tests.test_repository
```

在独立 Linux CPU 测试环境运行完整单测。已有昇腾环境请保留匹配的 torch、torch_npu、CANN、vLLM 和插件，勿在其中安装 CPU 版 torch。

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -e '.[test]'
python -m pip install torch --index-url https://download.pytorch.org/whl/cpu
TORCH_DEVICE_BACKEND_AUTOLOAD=0 python -B -m unittest discover
```

在受控 NPU 环境使用源码检出目录，按 [HTTP 指南](docs/HTTP.md)准备制品、公钥与独立运行目录。`serve_local.sh` 启动私有服务，`run.sh` 执行隔离实验。脚本与原生构建依赖仓库中的示例、测试数据和源码，单独的 Python 包不包含这些内容。

## 代码导航

| 位置 | 从哪里开始 |
|---|---|
| [运行时](vllm_ascend_hotreload/) | `runtime.py` 协调事务，`worker.py` 处理实例绑定和计算图，`rsi_sites.py` 定义已注册入口 |
| [管理 API](vllm_ascend_hotreload/api/) | `protocol.py` 定义请求，`serving.py` 规划与执行，`journal.py` 管理持久状态 |
| [候选](candidates/) 与 [原生算子](native/) | 可审查的示例、负例、Ascend C 源码及构建脚本 |
| [单测](tests/) 与 [Benchmark](benchmarks/) | CPU 回归、实机用例、历史记录和验收方法 |
| [开发工具](tools/) | `python -m tools.registry_export`、`python -m tools.inspect_change`、`python -m tools.source_map` |

目录调整前的源码可从 [V4 快照](https://github.com/EnsoleileMMR/vllm-ascend-hotreload/tree/99eabecc4b76323401da39502324889a5b0d4942) 复核。现有脚本的模块路径迁移见[贡献指南](CONTRIBUTING.md)。
