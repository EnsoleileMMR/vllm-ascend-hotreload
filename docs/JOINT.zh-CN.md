# 一次更新 Python 调用方和 Triton 算子

在隔离的 Linux 研发服务上使用。编辑区和原生制品都必须可信，候选在推理进程内执行。下例沿用原生启动参数，在已安装包以外创建编辑区。示例代码取自 V2 Model Runner 的填充掩码场景，用于演示真实命中和回滚，性能收益需要测量。

```bash
hr serve --name exp --workspace /tmp/edits -- vllm serve "$MODEL" "${NATIVE_ARGS[@]}"
```

在另一终端编辑 `/tmp/edits`。若当前版本包含 `vllm_ascend/worker/v2/model_runner.py` 中的 `NPUModelRunner.prepare_padding_mask`，且原来是两段 `fill_`，可以新建同目录的 `_rsi_mask_v3.py`。

```python
from vllm.triton_utils import tl, triton


@triton.jit
def _padding_mask_kernel(mask, valid, total, BLOCK: tl.constexpr):
    idx = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    tl.store(mask + idx, idx >= valid, mask=idx < total)


def write_padding_mask(mask, valid, total):
    if total:
        _padding_mask_kernel[((total + 255) // 256,)](mask, valid, total, BLOCK=256)
```

在 `model_runner.py` 顶层加入 `from vllm_ascend.worker.v2._rsi_mask_v3 import write_padding_mask`，保留原方法的签名和返回值。在取得 `mask` 视图后，将两段填充改为 `write_padding_mask(mask, num_tokens, num_tokens_after_padding)`。不要在编辑区中运行服务或切换 Git HEAD。

```bash
hr reload --target exp --dry-run
hr try --target exp --request-id mask-1
# 检查 TRIAL_RESTORED、canary_match、coverage 和性能结论后再决定是否保留
hr reload --target exp --trial mask-1
hr rollback --target exp
```

日常优化直接运行 `hr try` 即可。输出的 `apply` 和 `undo` 是绑定会话与版本的参数数组。加 `--benchmark 0` 只验证功能。加 `--full` 可取得[离线统计](RSI-COVERAGE.zh-CN.md)所需的完整回执。

## 如何判断是否生效

1. `snapshot` 包含修改、新增、删除和相关辅助文件的摘要。Git 忽略文件不参与。移动文件按删除与新增记录。冷启动镜像也使用同一份字节。
2. `changes` 记录新增、替换、删除和需要重新绑定的声明。工具沿引用找到 Python 入口、JIT 内联调用方和实际发射的终端核。内联函数没有独立发射计数。
3. 两个 Worker 的例子中，`coverage.hit_workers` 应等于 2，`coverage.launches` 中每个终端核应有两项正数，`retired_calls` 应为 0。完整回执还包含逐个辅助函数的命中数、编译产物标识及探针撤除状态。命中记录来自封闭验证窗口。
4. 需要重捕图时检查每个图桶的实际录制和回放。只在图外准备输入时无需重捕。取下探针后重新验证，再决定是否开放接入。
5. `TRIAL_RESTORED` 表示试跑后已恢复。性能仍看 `performance.verdict`。`INCONCLUSIVE` 不能作为提速证据。`RECOVERY_REQUIRED` 表示无法确认恢复，请先隔离检查。

## 支持边界

可组合处理普通 Python 函数体、辅助函数的增删与部分签名变化、顶层导入、新的叶子模块、`@triton.jit` 和带 `do_not_specialize` 的声明。部分多核融合、拆分、共享内联函数和跨文件调用已用 CPU 模拟覆盖。该模式要求有可验证的运行时入口。新的模块不能包含未知初始化副作用。不能证明旧引用已退出、存在未知编译依赖、改变持久化状态或删除整个模块时，保留原版本并报告阻塞。

普通 Worker 函数体可在保持相同数值语义、无需重捕且覆盖上一轮所有目标时继续发布。每轮重新发现对象并核查前一版的代码身份。撤销按相反顺序逐层返回，最多保留 16 层，另受源码驻留预算限制。联合声明、冷启动授权和重捕版本需要先执行 `hr rollback`。回滚只改变运行时，编辑区始终由开发者管理。

每轮默认用固定输入的 token 与 logits 摘要验证。允许改变输出时请遵循[独立启动对照](RESTART_EQUIVALENCE.zh-CN.md)，不要放宽校验来消除差异。
