# 运行中的设备程序如何切换与回收

对一次完整工作区修改，Diff 冻结源码和构建输入，Resolver 找到实际使用者，Executor 在相关进程中完成切换、验证和恢复。Worker 只补齐现有运行时没有保存的几条关系。Python 对象、Triton 编译缓存、CANN 程序和 ACLGraph 仍由各自的运行时操作。

## 自包含扩展可以直接改源码

从 `hr serve -- vllm serve ...` 启动后，在命令打印的编辑目录里一起改 Python 调用方和 `csrc/` 下的源码。普通扩展只需要一个明确的顶层导入，例如 `from my_op import apply_into as launch`。主机代码使用 `PYBIND11_MODULE(TORCH_EXTENSION_NAME, m)` 或同名模块，导出 `m.def("apply_into", ...)`。设备代码使用独立的 `.asc`，或包含 `__global__ __aicore__` 入口的独立 `.cpp`、`.cc` 编译单元。头文件和其他参与构建的文件须在本轮冻结的输入中。调用 `hr try` 试跑后恢复，或用 `hr reload` 保留。

控制器识别一个可确定的模块，调用安装包内的构建逻辑。编译器使用运行环境的 CANN 芯片配置、PyTorch 和 torch_npu 头文件。相同会话内，若主机预处理结果和编译器身份一致，可复用经摘要复核的主机目标文件。设备代码单独编译，再链接为独立映像。缓存命中不等于推理命中，仍需核对调用绑定和实际发射、图回放信息。

该路径生成 `pybind11-v1` 映像。每个不同的常驻映像占一个扩展槽，回滚仅撤销入口和引用。改变内核而不改变主机 ABI、需要高频反复释放设备程序时，可用下文的 `program-v1` 路径。涉及 CANN 算子包注册、动态分发器注册或项目专用构建依赖的修改，需要单独处理。自动构建不会执行工作区的安装脚本。

## 用 Qwen4 跑一轮拆分式设备程序

以下示例适用于带有 `vllm_ascend/ops/triton/qwen4_exp/hc.py` 的版本。使用独立的开发服务。先安装本仓库和目标版本的推理依赖，再进入仓库根目录。设置 `MODEL` 和原有服务参数 `NATIVE_ARGS`。示例配方默认使用 `dav-3510`，其他目标架构可在启动时通过 `RSI_NPU_ARCH` 指定。

```bash
export ROOT="$PWD"
export RUN_DIR="$(mktemp -d)"
export EDIT="$RUN_DIR/edit"
mkdir -m 700 "$RUN_DIR/builds"
install -m 700 native/hc_program_build.sh "$RUN_DIR/builds/build-hc"
printf 'ROOT=%q\nEDIT=%q\n' "$ROOT" "$EDIT"
hr serve --name dev --workspace "$EDIT" --native-dir "$RUN_DIR/builds" \
  --native-builder build-hc -- vllm serve "$MODEL" "${NATIVE_ARGS[@]}"
```

在另一个终端使用刚才输出的 `ROOT` 和 `EDIT` 值。下面的补丁保留原有算子注册，在满足对齐和形状条件的小批量路径调用 Ascend C，其他形状继续使用原路径。

```bash
cd "$EDIT"
git apply --check "$ROOT/examples/live/qwen4_hc_program.patch"
git apply "$ROOT/examples/live/qwen4_hc_program.patch"
mkdir -p csrc
cp "$ROOT/native/hc_module.cpp" "$ROOT/native/hc_kernel.asc" csrc/
printf '#define RSI_HC_TILE 256\n' > csrc/hc_tile.h
hr try --target dev --benchmark 0
printf '#define RSI_HC_TILE 512\n' > csrc/hc_tile.h
hr try --target dev
```

`--benchmark 0` 仍验证命中、数值与恢复。默认 `hr try` 同时做性能测试。试用结束后，服务回到试用前版本，文件保留编辑结果。保留候选可用 `hr reload --target dev --trial <trial_id>`，撤销最近一次发布用 `hr rollback --target dev`。同一实验使用相同的请求 ID 重试，不同修改使用不同的请求 ID。省略时工具会生成 ID。

首次接入需要可信构建配方与可解析的 Python 调用。之后保持相对启动基线的完整修改，直接修改 `csrc/hc_kernel.asc` 或 `csrc/hc_tile.h` 即可。构建配方和本地源码都具有服务用户的执行权限，只在受信任的开发工作区使用。编辑区与私有制品目录分开，构建失败时不切换线上绑定。

## 只修改原生源码

如果 Python 入口长期不变，可以在上面第一段命令的 `hr serve` 之前登记调用补丁。该补丁要求工作区基线与其中的 Git 对象摘要及各行内容一致。示例适用于匹配的 HC 版本。

```bash
install -m 600 examples/live/qwen4_hc_program.patch "$RUN_DIR/builds/build-hc.patch"
```

采用此方式时，跳过第二段命令的两行 `git apply`。仍要提供配方需要的全部原生文件。若编辑区启动时已跟踪所有原生文件，可在启动前同时登记已有的输入路径。

```bash
printf '%s\n' csrc/hc_module.cpp csrc/hc_kernel.asc csrc/hc_tile.h > "$RUN_DIR/builds/build-hc.inputs"
chmod 600 "$RUN_DIR/builds/build-hc.inputs"
```

工具启动时读取与脚本同名的 `.patch` 和 `.inputs`。两者都可选，均须为私有普通文件。`.inputs` 每行一个相对路径，只填写基线中确实存在的原生文件。新建的编辑区如果只有 Python 包，不要登记尚不存在的原生输入，直接按示例复制。

调用补丁应使用 `git diff --full-index` 生成，限修改已有的同路径 Python 文件，不接受新建、删除、重命名和偏移匹配。启动时核对变更前后的 Git 对象，按需把补丁合并到内存中的候选。对同一文件的显式修改优先，调用者须自行在该文件中保留完整的新调用。工作区内容不会被改写。涉及独立冷启动批准的场景仍须将 Python 调用纳入实际快照。

在 `hr try --full` 的 `plan.source.native_build.linked` 中可查看补齐的依赖。调用补丁、已登记输入、当前修改和构建脚本都参与一致性检查。登记无法推导任意算子的 ABI，也不会自动改写全局注册表。

## 每一步谁负责

| 阶段 | 复用的机制 | 热加载引擎保存的关系 |
|---|---|---|
| 准备 | 已加载模块、实例、调用者与缓存执行器 | 原始绑定、候选绑定、可撤销的父版本 |
| 编译和加载 | Triton 自身的特化、磁盘缓存与分发，CANN 的加载和函数查询 | 私有 JIT 或制品对应的加载实例、所属 Worker、设备、Context 与加载序号 |
| 捕图 | 现有图管理器、释放接口、图池更新与捕获流程 | 先保留可能被引用的整组程序，捕获时再记录实际命中的程序和描述符 |
| 验证 | 真实服务请求、各 Rank 的图回放与数值对照 | 候选命中、旧路径退出、撤掉探针后的结果以及恢复结果 |
| 撤销或拒绝 | 恢复原绑定、重捕或恢复原图、设备队列同步 | 只退役已离开活动版本、回滚栈及所有相关图的候选程序 |

**同一个摘要可以有多个加载实例。** 同一候选中的多个相同原生导入可共享一次加载，两个独立版本各自持有其句柄。设备地址可能在卸载后复用。跨进程传输摘要、加载序号和计数，原始地址和句柄保存在所属 Worker 内。

**计算图先于程序退役。** 一次重捕可能在中途抛错，因此进入重捕时先保留新旧两组依赖。只有框架确认旧图已退役，且新图或原始检查点验证通过，才撤掉旧的保护。撤销 B 回到 A 时，即使 A 的旧图已经销毁，回滚栈仍保有 A 的程序。队列未排空或 Context 不匹配时保留待处理记录，卸载结果不确定时禁止对同一句柄再次发起卸载。

**正常推理不逐次扫描。** 只有变更分析、私有程序首次编译或加载、捕图和验证才登记新关系。普通未修改的推理流量不安装全局 JIT 钩子。新加载的 Ascend C 入口保留一个轻量的失效检查，原生提交复用 torch_npu 的 OpCommand、当前流和缓存分配器的 recordStream。

## 两类设备程序

### Ascend C

旧的 `extension-v1` 仍按整个 `.so` 摘要占用常驻槽位。`program-v1` 把稳定的 Host 扩展和独立设备程序一起封装为 `<sha256>.hrp`。构建端和 Worker 都校验拆分边界、两段内容摘要以及入口和网格参数。Host 段进入原扩展池，设备段由 CANN 加载，退役时通过 `aclrtBinaryUnLoad` 卸载。Host 逻辑确实改变时产生新 Host 映像，仍受 8 个槽位的限制。

- [参考配方](../native/hc_program_build.sh) 使用 Bisheng 编译设备代码，提取 `.aicore_binary`。Host 缓存按当前会话、配方和预处理后的 C++ 内容复用，覆盖实际头文件。每个完整候选仍有独立的冻结输入清单。
- 自定义构建器可以调用 [bundle.pack](../vllm_ascend_hotreload/live/bundle.py)，传入 Host ELF、设备二进制、CANN 函数名、块数和 ABI 信息。构建器输出同名的 `.json` 和 `.hrp`，目录和文件仅服务用户可读写。Host 模块声明 `abi=1`、`program_abi=1`、匹配的 `kind`，导出单个接受 `(function, blocks, *args)` 的内建入口。网格之外的形状、数据类型、Workspace 和参数封送由该入口负责。
- 这条路径保留 Python 扩展及其注册。全局 `torch.ops` 注销、任意 OPP 包替换和强制 `dlclose` 仍未提供。

### Triton

[私有编译路径](../vllm_ascend_hotreload/live/triton_programs.py) 只跟踪候选源码新建的 JIT 对象。在已核对的 `triton-ascend 3.6.0+dev20261215` 上，还要检查实际加载实现、CANN 编译分支及后端是否已经提供销毁机制。编译器可能返回 `BatchKernel`，其中 baseline 与 candidate 各自具有独立的执行程序。两个都要保护，哪一个真正执行由发射记录决定。

退役时只清理该私有 JIT 的特化缓存。若还有执行器或共享缓存强引用 `CompiledKernel` 或验证时记录的独立视图，则推迟回收。同一旧内核的哈希、地址或外部缓存命中不能单独证明新版执行。对其他后端、外部加载钩子、借用的缓存对象及无法确认归属的旧程序，保留原有运行时所有权。编译器的进程级缓存、磁盘缓存和未改动的基线 JIT 不进行全局清空。

## Agent 如何读回执

使用 `hr try --full` 获取完整记录，默认摘要中的 `device_programs` 汇总所有参与 Worker。纯 Python 变更且从未管理过设备程序时可以没有这个字段。

| 字段 | 含义 |
|---|---|
| `change.opened` / `change.closed` | 本次已记录的切换和恢复阶段新增、释放的句柄数。含失败重试时还要检查各次撤销记录 |
| `opened` / `closed` / `live` | 服务启动以来已登记的加载、成功卸载和当前存活数，按原生与 Triton 区分 |
| `active` / `rollback` / `graph_pinned` | 当前版本、可撤销版本及被图保护的程序数。图保护会与前两类重叠 |
| `observed` | 有验证调用、进入捕图的程序数量及列出的样本数。未执行的备用程序可有零次命中 |
| `pending` | 尚未释放的程序及原因。如仍有编译对象引用、Context 改变、队列未排空或卸载返回错误 |
| `pending_code_bytes` / `pending_unknown` | 待释放程序中可测量的设备代码字节数、无法确定代码长度的实例个数 |
| `retired` | 本次退出版本的私有程序和框架托管记录，按原始激活事务归属。另一次试验延迟完成的卸载不会算作本次释放 |
| `framework_managed` | 保留框架所有权的原因及出现次数。不能据此推算进程中所有设备程序的数量 |
| `device_code_bytes` | CANN 返回的已登记程序长度之和，不代表 HBM 总占用或实际释放的页数 |

完整回执中，`workers[].programs.bindings` 为当前版本列出最多 32 个加载实例，超出数量在 `omitted_bindings`。超出时 Worker 对所有实例做本地核验，`evidence.checked/used/captured` 汇总检查、命中和捕获数。按 `dispatch_key` 对照实际发射或原生制品记录，按 `descriptors` 核对捕图，再核对 `graph.replays`。试用后的状态看 `restoration.workers`，失败后的状态看 `aborted.worker`。性能收益另看 `performance.verdict`。

## 恢复 A 后能否继续实验 C

先看 `baseline_restored` 和事务结果。恢复无法确认时不能进入下一轮。确认恢复后再看 `device_programs.retired.private_status`。

| 状态 | 解释 |
|---|---|
| `released` | 该轮登记的私有设备程序都已关闭。框架缓存、Host 库与内存池可能继续驻留 |
| `pending` | 仍有程序待回收。下一轮在现有安全点尝试收集，按资源预算决定能否切换 |
| `no_private_programs` | 该版本没有登记私有程序，检查 `framework_managed` 了解托管情况 |
| `unconfirmed` | 回执和预期版本、Worker 或计数不匹配，不能宣称已回收 |

没有相关设备程序或尚未退出候选时可以没有 `retired`。完整回执中的 `retired.loads` 和 `pending_loads` 各列出最多 32 项。自动扩大验证输入后重新尝试的记录按 `retries[]` 分开查看。

在服务启动环境按需配置以下每 Worker 预算。任何一个参与 Worker 不满足条件时，在进入 `prepare` 前返回 `REJECTED` 和 `outcome=RESOURCE_BUDGET`。`resource_budget.blocked` 列出 rank 和原因。此时尚未安装候选，不计作更新失败后回滚。恢复原版本不受新候选的准入检查限制。

| 变量 | 默认值与作用 |
|---|---|
| `RSI_LIVE_MAX_PENDING_PROGRAMS` | 256。已有待释放程序且数量达到阈值时暂停新实验。0 表示有任何待释放程序就暂停 |
| `RSI_LIVE_MIN_FREE_MIB` | 有待释放的私有程序或已交由框架管理的退役记录时，默认要求至少 256 MiB 空闲 HBM。显式正值每次检查 HBM，无法读数时暂停。上述两种退役情形或存在常驻扩展时，再检查可读的主机和可见 cgroup 内存余量，默认下限同为 256 MiB。0 关闭这两项通用下限，新原生镜像仍独立执行加载前容量检查 |
| `RSI_LIVE_MAX_RSS_MIB` | 0 表示不设 Host RSS 上限，正值沿用原来的每 Worker 进程限制 |
| `RSI_LIVE_MAX_REBUILDS` | 沿用图重捕次数限制，默认 256。图恢复和 Host 映像仍有各自的检查 |

未确认设备队列排空时暂停新实验，即使预算足够。切换上下文或失去句柄身份不会解除这个限制，必须在原上下文确认同步。卸载结果不明、句柄身份已改变、外部视图生存期无法确认时，不盲目重复卸载。预算按安全点实测压力决定是否准入，不预测尚未编译的候选峰值内存。没有逐次请求的资源轮询。

## 已验证范围

以下数据来自 Qwen4-35B-A3B-FP8、TP4、FULL_DECODE_ONLY、捕获尺寸 1、2、4、8 的隔离开发服务。未开启 torch.compile。下面的耗时包含 CLI 调用、切换、验证和恢复。

- 预构建 16 个不同 HC 设备程序，四个 Worker 的 PID 均保持不变。16 轮全部恢复，每个 Worker 仅映射一个 HC Host 扩展。单次中位数 13.98 秒，最小 13.19 秒，最大 14.37 秒。命中 128 个预期的算子与图组合，完成 256 个图回放检查。
- A、B 连续发布后，故意将加法换成减法。数值检查拒绝错误候选并恢复 B。随后可依次撤销 B、A，再试用 A。
- 四轮 Triton 变更覆盖三种分块和一次表达式修改。改进批量内核跟踪后，四个 Worker 合计登记 40 次设备加载和 40 次卸载，实际分发次数与编译程序逐项吻合。
- 调用方与 Ascend C 源码一起修改时，首次 `hr try --benchmark 0` 实测 34.14 秒，复用 Host 构建结果后改分块实测 24.00 秒。这两个数包含编译。
- 同一服务还验证了加入内联辅助函数、拆分成两个 Triton 程序、删除原内核切回 PyTorch、保留调用名改用 Ascend C，以及多文件联合修改。故意的精度错误和测试代码中的变量名错误均触发了恢复。

这些结果按具体实验记录。设备程序卸载、图对象退役、运行时缓存和进程总内存是不同指标。其他 CANN 或 Triton 版本、分段图、跨机及 P/D 组合需要各自验证。
