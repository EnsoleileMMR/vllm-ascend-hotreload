# 如何把能力贡献到 vllm-ascend

[返回项目](../README.md) · [总体架构](ARCHITECTURE.md) · [任务清单](../ROADMAP.md)

以下是迁移建议。对照基线为 [vllm-ascend 80165694](https://github.com/vllm-project/vllm-ascend/tree/80165694a645750004f9178d22a1c51ff2fc6164)。提交前要用目标分支重新核对源码与测试注册规则。现有 V4 设备记录来自不同源码版本。

## 第一份 PR 从图生命周期开始

把 [Worker 的 Slot.recapture](../vllm_ascend_hotreload/worker.py) 依赖的通用图操作下沉到 V2 Worker。先抽取共享能力，保持现有故障恢复调用者行为。该 PR 不提供新 HTTP 接口，不启用任意代码注入，不要求上游依赖本仓库。

```text
vllm-ascend/
├── vllm_ascend/worker/
│   ├── v2/
│   │   ├── graph_lifecycle.py                建议新增，共享图计划和重建操作
│   │   ├── aclgraph_utils.py                 已有，图捕获和回放
│   │   └── model_runner.py                   已有，Runner 提供 capture_model
│   └── sentinel/
│       └── graph_recovery.py                已有，保留故障恢复协调和 MC2 路径
├── tests/ut/worker/
│   ├── v2/test_graph_lifecycle.py            建议新增，覆盖正常和失败路径
│   └── test_hbm_recapture_port.py            已有，保护原故障恢复行为
└── tests/e2e/pull_request/
    ├── one_card/aclgraph/                    单卡重捕与回放
    └── two_card/aclgraph/                    双卡同步与异常
```

1. 从 [graph_recovery.py](https://github.com/vllm-project/vllm-ascend/blob/80165694a645750004f9178d22a1c51ff2fc6164/vllm_ascend/worker/sentinel/graph_recovery.py) 的 `_recover_v2_graphs`、`_recapture_model` 和 `_renew_graph_pool` 确认实际依赖。抽取捕获描述符快照、图池更新、静态输出引用清理、重新捕获和计划比对。只在具备条件的模式检查真实回放。
2. [aclgraph_utils.py](https://github.com/vllm-project/vllm-ascend/blob/80165694a645750004f9178d22a1c51ff2fc6164/vllm_ascend/worker/v2/aclgraph_utils.py) 的 `ModelAclGraphManager` 继续持有图和回放状态。[model_runner.py](https://github.com/vllm-project/vllm-ascend/blob/80165694a645750004f9178d22a1c51ff2fc6164/vllm_ascend/worker/v2/model_runner.py) 负责实际捕获。先复用现有方法，确有必要时再扩展公开接口。
3. HBM 故障专属校验、MC2 和 HCCL 恢复保留在 Sentinel。不能为了换激活算子就调用完整故障恢复。保留上游已有的投机解码相关图管理与原有校验，不从 V4 的限制反推上游应该禁用的场景。
4. 单测验证 Eager 跳过、原计划恢复、重捕中途失败、漏图拒绝和旧调用者回归。参考 [现有 HBM 测试](https://github.com/vllm-project/vllm-ascend/blob/80165694a645750004f9178d22a1c51ff2fc6164/tests/ut/worker/test_hbm_recapture_port.py) 与 [ACLGraph 单测](https://github.com/vllm-project/vllm-ascend/blob/80165694a645750004f9178d22a1c51ff2fc6164/tests/ut/worker/v2/test_aclgraph.py)。设备测试参考[双卡回放用例](https://github.com/vllm-project/vllm-ascend/blob/80165694a645750004f9178d22a1c51ff2fc6164/tests/e2e/pull_request/two_card/aclgraph/test_aclgraph_capture_replay.py)，核对图规格、回放、权重与 KV 存储，保留失败记录。
5. 按[上游贡献说明](https://github.com/vllm-project/vllm-ascend/blob/80165694a645750004f9178d22a1c51ff2fc6164/AGENTS.md)及[测试规则](https://github.com/vllm-project/vllm-ascend/blob/80165694a645750004f9178d22a1c51ff2fc6164/tests/AGENTS.md)核对新增用例的 `estimated_times.yaml` 和适用的 A5 `test_config.yaml` 注册。首份重构与后续热更新功能分开评审。

## 后续代码放在哪里

下表的路径相对官方仓库根目录。标为“拟新增”的文件需要社区评审，现有目录名不代表已提供热更新能力。

| 本仓库的实现 | 建议上游落位 | 需要提取的能力 |
|---|---|---|
| [Worker 扩展](../vllm_ascend_hotreload/worker.py) | `vllm_ascend/worker/worker.py`，拟新增 `vllm_ascend/worker/hot_reload/manager.py` | NPUWorker 负责接入与转发。管理器只处理本 Rank 的准备、绑定、验证与撤销 |
| [入口表](../vllm_ascend_hotreload/rsi_sites.py)、[版本集合](../vllm_ascend_hotreload/revision.py) | 拟新增 `vllm_ascend/worker/hot_reload/registry.py` 和 `binding.py` | 从实际模型发现持有对象，报告共享引用和能力。去掉 Qwen3 与 36 层固定假设 |
| [Triton 依赖](../vllm_ascend_hotreload/api/link_triton.py)、[制品加载](../vllm_ascend_hotreload/catalog.py) | `vllm_ascend/ops/triton/`、[ascend_jit_warmup.py](https://github.com/vllm-project/vllm-ascend/blob/80165694a645750004f9178d22a1c51ff2fc6164/vllm_ascend/ops/triton/ascend_jit_warmup.py)、[triton_kernel_overrides.py](https://github.com/vllm-project/vllm-ascend/blob/80165694a645750004f9178d22a1c51ff2fc6164/vllm_ascend/triton_kernel_overrides.py) | 设备专门化、预热和实际分派引用。离线源码打包继续留在本仓库 |
| 编译图适配，尚未完成 | `vllm_ascend/compilation/`，参考 `compiler_interface.py` 和 `breakable_aclgraph.py` | 识别编译产物、分段图和内联的失效需求。无法安全重编就拒绝 |
| [原生包](../vllm_ascend_hotreload/native_package.py) | 拟新增 `vllm_ascend/ops/native_loader.py`，具体算子遵循 `csrc/` 既有布局 | 版本化 ABI、设备检查、工作区与引用生命周期。示例算子和反例不直接搬入 |
| [物理 KV](../vllm_ascend_hotreload/physical.py) | `vllm_ascend/worker/v2/model_runner.py` 和 `vllm_ascend/device_allocator/` | Runner 管理张量与块映射，分配器提供内存能力。调度侧块管理仍由 vLLM 协调 |
| [L5](../vllm_ascend_hotreload/warm.py)、[L6](../vllm_ascend_hotreload/topology.py) | 暂留独立原型 | 先解决进程和资源所有权问题，分别评估设备驻留与通信组重建 |
| [单测](../tests/)、[设备用例](../benchmarks/) | `tests/ut/worker/`、`tests/ut/ops/`、`tests/ut/compilation/` 与对应 E2E 目录 | 只贡献稳定、可重复、能隔离单项行为的回归。跨项目对照与原始日志留在共建仓库 |

## 谁管理一次完整更新

- **vLLM 通用层**负责请求排空、EngineCore 调度状态、跨 Rank 事务与通用 API。当前实验用本地协调器提供这些能力，未来对齐 [RFC #73184](https://github.com/vllm-project/vllm/issues/73184) 和实际可用接口。
- **vllm-ascend**负责 NPU 进程内的绑定与设备资源恢复。默认路径不要求引入本项目，不额外启动服务。
- **共建仓库**保留私有 HTTP 服务、候选构建与签名、Agent 试验、通用测评和原始结果。每迁移一个模块，就将外部实现替换为调用上游能力的薄适配，并对相同候选重新验收。

**下一步衔接**。图生命周期接口完成后，先用图外采样验证真实分派引用，再分别接 Triton 和原生包。向正式服务开放前，需要独立证明所有前端已排空、失联 Rank 不再服务、旧图可恢复以及原生服务无默认路径性能回退。
