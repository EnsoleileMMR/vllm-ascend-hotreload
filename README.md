# vLLM-Ascend Hot Reload

在昇腾 NPU 上保持模型权重驻留，替换指定位置的推理代码或调整调度参数。适合在隔离实例中反复测试候选实现，核对各个 Worker 的执行结果，并在验证失败时尝试恢复旧版本。

[运行示例与管理 API](docs/HTTP.md) · [支持范围](docs/L0-L6.md) · [测评方法](docs/BENCHMARK.md) · [实机记录](docs/VALIDATION.md)

> **运行限制**　当前版本需要单独启动同步独占实例，仅支持非流式聊天。无法接管已启动的 `vllm serve`。双卡连续重捕曾阻塞，详见[故障与复测](docs/QUEUE.md)。

## 一次热更新如何验证

以替换第 0 层的激活算子 `layer0.activation` 为例。服务只加载已签名清单批准的制品，管理请求使用入口名和制品摘要。

1. 调用 `POST /v1/rsi/plan` 预览改动。如果 Triton 算子位于已捕获的 ACLGraph 内，还要重新捕获计算图。
2. 调用 `POST /v1/rsi/apply` 执行更新。用相同输入发起推理，通过 `GET /v1/rsi/status` 核对版本、绑定和各 Worker 的命中记录。图模式下还要核对重捕和回放记录。
3. 调用 `POST /v1/rsi/rollback` 撤销最近一次更新，再用相同输入核对旧实现的输出。撤销成功会产生新版本号。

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

完整列表见[入口清单](docs/bindings.csv)，各场景的结果和限制见[实验汇总](docs/V4-SUMMARY.md)。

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

目录调整前的源码可从 [V4 快照](https://github.com/EnsoleileMMR/vllm-ascend-hotreload/tree/99eabecc4b76323401da39502324889a5b0d4942) 复核。
