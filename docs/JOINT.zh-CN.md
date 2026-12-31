# 一次更新 Python 调用方和 Triton 算子

要把一层的多个算子融合、拆分或换到其他后端，可以直接提交一份完整修改。参见[跨文件 60→5 的执行路径替换](LAYER-REPLACEMENT.zh-CN.md)和[试用后如何判断资源是否释放](DEVICE-PROGRAMS.zh-CN.md)。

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
# 检查 TRIAL_RESTORED、canary_match、coverage 和恢复结论后再决定是否保留
hr reload --target exp --trial mask-1
hr rollback --target exp
```

日常优化直接运行 `hr try` 即可。输出的 `apply` 和 `undo` 是绑定会话与版本的参数数组。默认只验证功能并复验恢复结果。加 `--benchmark 3` 开启性能测量。加 `--full` 可取得[离线统计](RSI-COVERAGE.zh-CN.md)所需的完整回执。

## 如何判断是否生效

1. `snapshot` 包含修改、新增、删除和相关辅助文件的摘要。Git 忽略文件不参与。移动文件按删除与新增记录。冷启动镜像也使用同一份字节。
2. `changes` 记录新增、替换、删除和需要重新绑定的声明。工具沿引用找到 Python 入口、JIT 内联调用方和实际发射的终端核。内联函数没有独立发射计数。
3. 两个 Worker 的例子中，`coverage.hit_workers` 应等于 2，`coverage.launches` 中每个终端核应有两项正数，`retired_calls` 应为 0。完整回执还包含逐个辅助函数的命中数、编译产物标识及探针撤除状态。命中记录来自封闭验证窗口。
4. 需要重捕图时检查每个图桶的实际录制和回放。只在图外准备输入时无需重捕。取下探针后重新验证，再决定是否开放接入。
5. `TRIAL_RESTORED` 表示试跑后已恢复。性能仍看 `performance.verdict`。`INCONCLUSIVE` 不能作为提速证据。`RECOVERY_REQUIRED` 表示无法确认恢复，请先隔离检查。

## 跨层更新时检查什么

比如把一个 Triton 算子换成已审阅的原生入口，且启动时已捕获解码图。先用 `hr reload --dry-run` 核对范围，再用 `hr try --full` 验证。Agent 不需要指定 L1、L2 或 L3。重点检查每个 Worker 的结果。

| 修改与调用链 | 更新时发生什么 | 怎么确认生效 |
|---|---|---|
| 分块常量 → 局部变量 → grid 与内核参数 | 追踪直接赋值、`triton.cdiv` 和关键字参数。只改分块也会查找已加载的跨模块调用方 | `coverage.parameters` 记录实际参数。出现 `parameter_misses` 时检查分支和传参 |
| 共享辅助函数 → 外层 JIT → 平台导入或调度入口 | 追踪内联调用，检查 Worker 上的实际别名。另一个包的调用方可以来自已安装源码，安装文件保持不变 | `coverage.launches` 中各终端内核在每个 Rank 都有命中。平台表里存了函数本身不能证明调用发生 |
| 层对象 → 执行计划 → `executor(key)` → 调用 `compiled[grid]` | 识别 KDA 式缓存协议。共享执行器只重建一次已有编译键，按层临时观测实际发射 | `coverage.executor_calls` 按接收者列出各 Rank 调用次数。`compiled_programs` 统计各 Worker 去重后的程序数之和。只查表或预热不会增加调用次数 |
| Python 入口 → 已审阅扩展 → 设备调用 | 每个导入单独核对授权，同一映像按摘要复用 | `coverage.native_calls` 与各 Worker 的 `joint.native` 分别给出成功返回次数和摘要 |
| 模型入口 → 录制 → 完整图或分段图回放 | 先核对所有者、描述符和旧程序，等待旧图引用释放，再按原池共享关系重建 | `coverage.capture_owners` 存在时表示已缩小录制命中范围。仍需检查 `replayed_programs` 覆盖 `graph_programs`，以及每个 Rank 的逐描述符记录 |

**状态保留与回收**

- 解析器只在管理操作时查找引用。优先采用模型原有层路径，也检查 `static_forward_context` 中未列入模型树的对象。层名含点号时，`model._ctx_…` 是稳定标签，不会被当成 Python 表达式执行。
- 新旧 Triton 执行器缓存分开。撤销恢复原缓存和已登记的别名。已验证的键不能被换成另一个程序，允许后续按需增加新键。若两个旧实现合并到同一个原生函数，发布后新保存的别名可能无法唯一反推，此时工具会停止撤销，避免错误重绑。
- 图只保留描述符、标识和弱引用。旧程序仍有外部引用时，`graph.pending_retirements` 会大于零。无法验证句柄寿命时检查 `graph.opaque_graph_handles`。重捕失败后先检查恢复状态，不能依据图表已清空就认定显存已释放。
- 原生映像可能被设备程序引用，回滚只恢复绑定。管理状态的 `memory` 中，`active_extensions`、`staged_extensions`、`rollback_extensions`、`unclaimed_extensions` 和 `failed_extensions` 分别表示当前使用、准备中、仅供回滚、无版本引用和加载失败的映像数。`resident_image_bytes` 是制品字节数，不能用作 RSS 或显存读数。`coverage.min_extension_slots_free` 表示各 Worker 中最少的剩余扩展槽位。

新路径已用 CPU 回归覆盖调用关系、版本切换、异常恢复和证据缺失。真实设备的编译、回放和内存回收仍需在目标部署验证。

### 直接调用预编译程序时调整分块

以 KDA 的 `StateCopyJitKernel` 为例，执行器缓存每个编译键对应的程序和常量，调用方用 `compiled[grid](..., *constants)` 发射。可以在 `compile` 中调整编译参数，或同时给 Kernel 增加尾部 `tl.constexpr` 参数，并返回匹配的新常量元组。涉及 Grid 的变化也需要同步修改正常的调用逻辑。

热加载会在私有执行器中重建所有已有编译键，借助 Triton 的 `program.src.fn`、`signature` 和 `constants` 核对新声明、常量位置、值和类型。实际发射时再次核对参数。旧表保留用于恢复。任一键缺少新常量的编译证据、调用方还在传旧值或外部保存了无法迁移的裸程序时，工具会拦截相应操作。初始化阶段固化的网格、编译键结构和外部注册状态需要分别处理。

这条路径已核对镜像内 KDA 源码，并用 CPU 模拟完成重建、发射和逐层恢复。尚未在真实 KDA 负载上验证。

## 调度器源码

直接修改编辑区里的调度器方法，如一次读取调度配置、把循环不变量移出构造请求数据的循环。运行 `hr try --benchmark 0`。工具按实际对象找到各 EngineCore 中的调度器。派生类通过 `super()` 调用基类时，修改指向基类函数，保留派生类的策略选择。若输入没有走到那条分支，试跑会撤销修改。

检查 `coverage.hit_engines` 与 `coverage.engines` 是否相同。完整结果的 `evidence.engines` 包含各进程的版本和逐方法调用数，`evidence.workers` 记录参与校验的设备进程。调度行为可能影响组批和输出。当前源码路径要求采样与原版本一致。调度器上限变更另有[独立启动校准](MANAGED.md#independent-scheduler-calibration)。

## 同时修改调度器和 Worker

把两侧的源码改动保存在同一编辑区，一次执行 `hr try`。计划中的 `owner=mixed` 表示两侧在同一个接单暂停窗口内先准备再安装。仅 Worker 处理算子声明、编译和捕图。两侧都完成后才发送验证请求。管理接口查询请求数不会计入命中。

同时核对 `hit_engines` 和 `hit_workers`。完整回执按角色记录进程、目标、调用数及版本。各侧之前可能做过不同次数的试验，内部版本计数可以不同。两侧激活的源码摘要和发布链必须一致。收到可恢复的失败时，两侧都尝试撤销并重新验证。任一侧无法确认恢复时保持隔离。

该路径允许调度器方法和独立的 Worker 源码一起修改。两侧共享且要同时重绑的模块声明、无法确认归属的引用、需要迁移的调度器状态会阻止发布。复用试跑结果时重新检查源码和运行时依赖。

## 采样器和 Triton 分块

当改动涉及模块级大写整数和本模块的 JIT 内核时，可直接执行 `hr try`。支持新建或修改正整数字面量或其乘积。整数须直接作为具名参数传给本模块的内核，同一启动函数中还可用它作为 `triton.cdiv` 的除数。新名称在运行时必须尚未绑定，已存在的常量需保持启动参数对应关系。核对 `coverage.parameters` 中每个 Worker 实际收到的参数、`coverage.launches` 中每个内核的发射次数。未命中、参数不一致、仍调用旧内核都会阻止发布。不要把它用于改变初始化参数、外部已经复制的整数或 Workspace。

[vLLM-Ascend #18613](https://github.com/vllm-project/vllm-ascend/pull/18613) 的三文件兼容重放同时修改了惩罚处理逻辑、分块计算、Triton 内核和测试。执行器从 Runner 找到采样器，沿普通列表的遍历调用找到处理器的 `apply` 方法，再核实 Ascend 覆盖的函数。默认负载为 `NOT_HIT` 并恢复。使用[惩罚采样样例](WORKLOAD.zh-CN.md#命中采样惩罚路径)后，Qwen4 TP2 每卡发射 4 次，分块均为 4096。试跑、保留、撤销、重新独立启动的生成结果均一致。基准结果为 `INCONCLUSIVE`。

[vLLM-Ascend #21188](https://github.com/vllm-project/vllm-ascend/pull/21188) 将归一化改成单次扫描并修改分块。V2 在采样器上通过 vLLM 平台分发器调用模块函数。在 `--full` 的 `plan.source.definitions[].processes[].dependencies` 中可查看识别出的调用链。引擎检查已加载的分发器身份和实际指向的函数，不把任意 `__call__` 当成推理步骤。

在线归约会改变浮点运算顺序。此次 TP2 简化复验中，完整 logits 一致，返回的概率摘要与旧版有差别。默认校验拒绝了更新并恢复旧版本。用同一快照独立启动的新版两次均得到候选摘要。只有经过审核的独立参考才能用于批准这种差异。

## 编译图中的独立算子

有些编译图保留了形如 `torch.ops.vllm.unquantized_gemm(...)` 的独立调用。若改变的是注册给该调用的 Python 函数体，设备实现可原地切换，已有 ACLGraph 则需要重新捕获。编辑源码后直接运行 `hr reload --dry-run` 和 `hr try --full`。保持模型原有的编译与捕图配置。

1. 看 `plan.source.definitions[].processes`。Worker 应报告相同的 `dispatcher` 签名。API Server 和 EngineCore 即使导入了同一模块，也只有在与 Worker 的进程分离、签名吻合、未发现额外调用引用、设备尚未初始化或 Torch-NPU 分配器报告所有可见设备占用均为零的情况下才视为只持有注册。此检查不覆盖第三方分配器和任意动态调用。
2. 看 `plan.runtime.actions` 的 `verify_dispatch_schema` 和 `recapture_plan`。要求已加载的 vLLM 直接注册函数、明确的 `PrivateUse1` 设备实现、独立的 fake 实现，以及不变的签名。工具保留调度注册和编译调用点，按需替换 Python 与 Triton 实现。直接内联到编译图的修改、注册方式或签名改变仍需要其他路线。
3. 看 `evidence.workers[].recordings` 和 `graph.replays`，确认每个形状都在实际捕图期间进入了新实现，并在移除探针之后回放。修改 Triton 时还要检查 `active.stats.joint.recordings` 和旧核调用数。任何一项缺失都不能算完整命中。

在 950DT、Qwen4-35B-A3B、TP2、AOT 编译和 `FULL_DECODE_ONLY` 下，GEMM 的无偏置路径修改每卡每形状录制 241 次。修改 HC 调用方的分块和 Triton 内核时，每卡每形状录制 80 次。形状为 1、2、4、8。两轮都完成试跑、发布和撤销，8 个外部位置的分值一致。仅在形状 1 捕图时加入数值偏差，生成 token 相同而完整 logits 改变，试跑拒绝更新并恢复。实验使用原有的 `TASK_QUEUE_ENABLE=0`，插件不会替用户更改该值。其他设备队列模式的重捕尚未验证。

### 撤销被拒绝后的图恢复

若撤销进入重捕阶段后校验失败，目标是回到撤销前仍在提供服务的版本。此时恢复已发布的代码，在暂停接单期间临时重建探针，按形状取得新图命中记录，再移除探针并复核已发布版本的输出。查看失败回执的 `recovery_capture`、`aborted`、`before` 和 `restored`。不能确认则保持隔离。

隔离实验在一次 TP2 联合修改的撤销阶段注入校验拒绝。两卡都恢复了版本 1，所有 4 个桶各记录 80 次 HC 主机入口调用。恢复接单后分数与版本 1 一致，再次撤销成功。另一次主机内存诊断中，40 次试验含 80 次重捕，即使定期归还空闲堆页，每个 Worker 的匿名内存从第 4 次到第 80 次仍增加约 88 MiB。根因未确认。保留图次数和内存预算，使用完整回执观察每卡 `memory.rss_anon_kb`。

## 同时修改 Runner 的私有方法和调用方

托管的单卡 L0 试跑还会把缓冲区保护延长到最后一次验证完成。适用条件、额外的快照预算和拒绝原因见[试跑期间的状态恢复](TRIAL-STATE.zh-CN.md)。

改动图外私有方法的形参时，把所有直接调用方放在同一次编辑里。执行 `hr reload --dry-run` 核对计划，再执行 `hr try`。当前支持同类中的直接位置参数调用，要求运行时能确认同一组 Worker、对象和入口。动态转交给回调、漏改调用方、调用方作用域不一致或已经保留此类版本时，先处理阻塞原因。

对于 [vLLM-Ascend #23492](https://github.com/vllm-project/vllm-ascend/pull/23492) 一类把逐项写入改为 NumPy 批量写入的变更，执行器核对 `input_buffers` 和 `req_states` 的一维、连续、可写 CPU 整数镜像，确认新旧代码写入同一存储。每卡最多备份 4 MiB。计划列出 `checkpoint_cpu_mirrors`，回执在 `coverage.private_calls` 和 `coverage.checkpoint_bytes` 报告私有方法调用及备份大小。恢复时先检查张量、数组和地址仍归本次更新所有，再写回并校验。该机制仅用于可在排空后恢复的暂存数组。

在 b5af8db03 上逆向应用该补丁的运行时修改作为兼容基线，再正向重放全部 7 个文件。Qwen4 TP2 的两张卡分别触发新方法 12 次、备份 64 字节。未请求重新捕图，试验、发布、撤销后外部对照的 8 个位置分数一致。五轮单流基准的增益约 0.016%，小于测得的 0.306% 基线漂移，无法判断性能收益。此结果单列为兼容重放，不计入原始父提交的复现数。

独立启动同一候选后，两次冷参考及试跑、保留的输出与 logits 摘要一致，外部 8 个位置分数与热更新版一致。把目标数组改为另一字段时，规划器返回 `PERSISTENT_WRITE` 并保持原版可用。没有在该实机负载下验证投机、PCP 和 PP 分支。

## 支持边界

可组合处理普通 Python 函数体、辅助函数的增删与部分签名变化、顶层导入、新的叶子模块、`@triton.jit` 和带 `do_not_specialize` 的声明。Qwen4 TP2 的图外输入准备路径已验证过双核融合、单核拆分、共享内联函数和跨文件调用。该模式要求有可验证的运行时入口。新的模块不能包含未知初始化副作用。不能证明旧引用已退出、存在未知编译依赖、改变持久化状态或删除整个模块时，保留原版本并报告阻塞。

## 在已保留的版本上继续调优

保留上例中的 256 分块版本后，可把 `total + 255`、`// 256` 和 `BLOCK=256` 一起改为 `total + 511`、`// 512` 和 `BLOCK=512`。执行 `hr try`，工具将与当前生效的 256 版本对照并在试验结束时恢复到 256。发布 512 后执行 `hr rollback` 回到 256。此时恢复点已消耗，再次请求回滚将得到 `NO_HISTORY`。回滚只改变运行时，编辑区始终由开发者管理。

每轮重新发现对象并核查前一版的代码身份。连续更新需覆盖上一轮的目标，并保持已有绑定和验证语义兼容。联合修改可在满足这些条件时增加目标。涉及重捕时还要保留前一版的捕图范围，并预留撤销所需的重建次数。若无法确认版本关系，先检查当前回执及 `rollback_target`。默认只保留一个回退点。启动服务时显式设置 `ASCEND_HOTRELOAD_HISTORY=multi` 可启用原有多级策略，仍受 16 层上限、源码驻留和重建预算限制。

反复验证相同版本时，未公开接单、没有执行额外负载且验证回滚成功的图外试跑可以复用独立的 `@triton.jit` 内核。每个 Worker 最多暂存 4 个，只保留单设备且最多 8 个特化的内核。包含 JIT 辅助函数依赖、环境或目标版本变化时重新准备。复用仍走 Triton 的参数特化和实际发射，在 `coverage.reused_jit` 中按 Worker 列出命中的内核。

托管服务默认对短请求核对 Token 和每个受影响对象的执行证据。允许改变输出时请遵循[独立启动对照](RESTART_EQUIVALENCE.zh-CN.md)，不要放宽校验来消除差异。

两次图外对照均在 Qwen4-35B-A3B、TP2、启用 AOT 和 `FULL_DECODE_ONLY` 的服务上轮换 4 份分块改动，各执行 1,000 次 `hr try --benchmark 0`。每轮两卡各发射新内核 12 次，去除探针后复核并恢复。下表统计第 4 轮到第 1,000 轮的两卡 Worker 合计资源变化。两次实验分时执行，未测吞吐。

| 版本 | 整轮中位数 | 更新中位数 | 主机匿名内存增量 | NPU 已分配及保留增量 | 文件描述符增量 |
|---|---:|---:|---:|---:|---:|
| 先前未复用 JIT 的版本 | 4.748 秒 | 0.397 秒 | 132,840 KiB | 均为 0 | 0 |
| 有界复用 | 4.771 秒 | 0.397 秒 | 3,328 KiB | 均为 0 | 0 |

开启复用后前四轮各准备一个候选，后续共观察到 1,992 次 Worker 复用。该结果只覆盖四个候选反复轮换，不能推断持续引入全新特化时的资源占用，也不能用于估算重捕图的成本。

## 联动原生扩展和调用方

适用于受信任的单文件 CPython 扩展。先在独立的私有目录构建和审阅代码。服务通过 `--native-dir` 信任该目录内的同名摘要文件对。仅在需要原生扩展的隔离开发服务上开启该选项。每次编辑后，Agent 用同一条 `hr try` 提交调用方、算子和依赖的完整变化。

```bash
# 服务终端，编辑区与构建目录分开
hr serve --workspace "$EDIT" --native-dir "$BUILDS" -- vllm serve "$MODEL" "${NATIVE_ARGS[@]}"

# 开发终端，在热加载仓库根目录。此例使用随仓库提供的 HC 扩展。
bash native/hc_build.sh "$BUILDS" 512
KEY=$(python -c 'import json,sys; print(json.load(open(sys.argv[1]))["kernels"][0]["package"])' "$BUILDS/hc512.json")
mkdir -p "$EDIT/hr-ops"
cp "$BUILDS/$KEY.json" "$EDIT/hr-ops/rsi_hc.json"
# 在 $EDIT 中加入下述导入和实际调用后执行
hr reload --dry-run
hr try --request-id hc-joint
```

在修改的 Python 文件顶层加入 `from rsi_hc import apply_into as hc_native_into`，在真实函数中直接调用 `hc_native_into(x, block, scales, result)`。HC 示例的输入和输出均是当前 NPU 上连续、32 字节对齐的 FP32 张量。形状分别是 `[R,C,P]`、`[R,P]`、`[R,C]`、`[R,C,P]`，P 是 8 的倍数。输出独立分配，结果按原逻辑转换到残差类型。保留不符合条件时的原有实现。

同样的 Python 调用也可使用 [分离式设备程序构建](DEVICE-PROGRAMS.zh-CN.md)，直接修改源码并运行 `hr try`。此时由可信配方输出 `.hrp` 和清单，Worker 复用 Host 入口并管理逐版本的设备程序。

其他算子可自行提供 `rsi_` 前缀的独立模块和任意直接入口，无需修改插件。构建端在 `$BUILDS` 放置仅所有者可读写的 `<sha256>.so` 与 `<sha256>.json`。编辑区 `hr-ops/<模块名>.json` 保存相同的清单。示例中要将占位值换为二进制的 64 位小写十六进制 SHA256。

```json
{"module":"rsi_hc","entry":"apply_into","abi":1,"kind":"hc_combine_final","tile":512,"sha256":"<sha256>"}
```

同一份扩展有多个函数时，两份清单都可将 `"entry":"apply_into"` 改成 `"entries":["apply_into","reduce_into"]`，两种字段只能选一种。示例假设制品实际导出这两个函数。使用 `from rsi_hc import apply_into, reduce_into`，在真实路径中分别调用。每个导入都要有授权和命中记录。发布端按绑定分别签发包含制品的授权，合并大小上限为 64 MiB。

若迭代时需要从本地 JIT 切换到原生实现，保留原符号名，将本地定义改为顶层直接导入，并把原有的 `kernel[grid]` 发射方式改成符合扩展 ABI 的直接调用。切回 JIT 时同步恢复发射语法和对应的工作区清单。每版都需覆盖上一版已接管的调用点，且原始定义摘要、当前绑定和回滚目标可核对。

模块应导出 `abi=1`、`kind` 和所声明的原生函数。可选的 `tile` 必须与模块值一致。若本轮在编辑区新增或修改了 C++、Ascend C 文件，构建端还需在两份清单的 `inputs` 对象中记录每个变更文件的仓库相对路径和内容 SHA256。所有实际变更须与该集合吻合。构建端负责确认编译输入、工具链、设备架构、依赖库与输出的关系。摘要验证不替代这一步。工作区里的动态库、删除原生输入、修改全局算子注册或改动未关联的构建文件会阻止热更新。

计划阶段核查所有文件与签名，准备阶段才在 Worker 载入。每个 Rank 的 `coverage.native_calls` 统计验证期间成功返回的原生入口调用。完整回执还列出制品摘要、录制时各尺寸的调用及图回放。主机入口计数不能当成设备指令计数。签发独立新版参考时，给 `--boot-worktree` 同时指定同一份 `--native-dir`，工具核对冷进程实际加载的模块路径、摘要及 Python 绑定。撤销会恢复原代码和图，不强制卸载映像。
