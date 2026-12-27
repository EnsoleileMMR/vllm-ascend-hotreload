# 用独立冷启动验证热更新

把服务启动时的代码叫 V1，把本次编辑后的代码叫 V2。对同一组输入，发布后的服务应该给出独立启动 V2 时的结果。撤销发布后，它应该再次给出 V1 的结果。这里的“相同”有明确的检查范围，包含固定输入上的 token、概率、每个 Worker 的完整 logits 摘要，以及已登记的图回放形状。

这个模式面向隔离开发环境。更新期间会暂停接收新请求，处理方式由现有队列和忙碌策略决定。没有额外权重副本或自动流量切换。一次采样通过无法证明任意请求、随机状态、并发交错和隐藏缓存都等价。

## 先选正确的对照

| 编辑意图 | 服务配置和计划 | 发布条件 |
|---|---|---|
| 调整实现，预期数值不变 | `serve --workspace DIR`，随后 `plan --worktree DIR --restart-equivalent` | 候选与 V1 一致。`matches_target` 为 `null`，尚未比较独立 V2 |
| 允许数值按设计变化 | 独立生成 V2 参考。在 V1 服务上指定 `--restart-profile` 和 `--restart-ref` | 候选与独立 V2 一致。允许 `matches_baseline=false`，必须有 `matches_target=true` |
| 新增 Python 文件、导入、包装函数和 Triton 核 | 先用 `hr reload --dry-run`。无法证明所有引用时保留原服务 | 自动模式包含未被 Git 忽略的新文件，检查完整快照和逐进程命中 |
| 改构造方法、字段初始化、删除模块或改变类布局 | 在单独的服务名下 `serve --boot-worktree DIR` | 全新进程运行初始化。`boot-check` 只核实文件来源，另用业务请求验收 |
| 修改原生库、算子包或安装布局 | 根据构建错误和制品信任策略处理 | Python 工作区覆盖不会代替原生构建 |

模型可以照常使用原生部署参数。计划会根据现场拓扑、执行模式和改动位置判断当前适配器能否安全更新。单机多 API、多 DP 和单机 TP 都有校验路径。独立 V2 参考不能直接用于 P/D 双端服务，原有的 P/D、调度、Triton 和原生算子接口保持独立。

## 从源码到实例

1. [冻结工作区](../vllm_ascend_hotreload/managed/restart.py) 读取相对服务登记时 Git HEAD 的已暂存和未暂存内容，对基准树、路径、原始文件和编辑后字节计算摘要。计划时两次读取工作区，再次使用计划或试运行记录时重检。Git 忽略文件不属于快照。在完成这一轮操作前不要提交或切换 HEAD。
2. [解析方法](../vllm_ascend_hotreload/managed/definition_plan.py) 检查同文件内从构造函数等启动入口可达的方法、可识别的持久状态写入、类布局和装饰器。动态反射、跨模块调用和第三方的副作用仍需要代码审查。只要有一个改动不满足条件，整轮都不会进入原地更新。
3. [绑定调用位置](../vllm_ascend_hotreload/live/definitions.py) 核实已加载的原始描述符、文件摘要、字节码、闭包和全部已登记实例。每个进程对同一函数只替换一次 `__code__`，保留原函数对象、全局字典和类闭包。旧实例、提前保存的 bound method、类方法引用及以后新建的实例会共享更新。提前复制的独立函数对象、已内联的代码和外部缓存不在这个保证内。
4. [验证并提交](../vllm_ascend_hotreload/live/transaction.py) 先关闭接入并排空，检查 V1，所有 Worker 就绪后才安装。需要 L2 时同一批改动统一重捕图。先用临时探针收集各实例的执行或捕获记录，然后移除探针再实际推理一次。正常请求没有逐 token 版本判断或常驻的实例代理。
5. [校验结果](../vllm_ascend_hotreload/managed/restart_reference.py) 核对版本、部署标识、启动参数、框架版本、模型配置、拓扑和调用位置。数值不匹配时恢复原代码并重验 V1。恢复失败或结果不确定时返回 `RECOVERY_REQUIRED`，应隔离并检查服务。跨进程的确认丢失时不能假设所有进程都已恢复。

整树适配器根据改动的模块名和函数名，在 Worker、runner、已加载的模型和可达的辅助对象中[查找当前实现](../vllm_ascend_hotreload/live/discovery.py)。普通方法和模块级 Python 函数无需提前登记。它会检查实际绑定、保留的引用和[初始化、执行、捕图之间的调用关系](../vllm_ascend_hotreload/live/reachability.py)。每份快照最多检查 32 个变更文件，原地更新最多 8 个函数和 128 个调用位置。发现范围有界，动态分派、实例覆盖、进程范围不完整、分段图和通用 `torch.compile` 重编译都可能导致拒绝。旧的 `--file`、`--site` 和 `--all-matches` 仍用于选择性实验。

日常操作可以用 `hr reload --dry-run` 查看计划。已有适配的单个 Triton 定义可以走签名 JIT 路径。自动模式还会分析[跨文件 Python 与多核联合修改](JOINT.zh-CN.md)。下文的显式 `--restart-equivalent` 保留原有的严格检查。

## 给 Agent 的操作流程

以下示例使用 Bash 和 jq。准备好 `MODEL` 和原生参数数组 `NATIVE_ARGS`。两个服务需要独立的设备资源，也可以在同一批设备上先完成冷启动采样、结束该实验服务，再启动 V1。两次启动使用同一检查点和并行配置。使用不同设备时由调用者在各自终端设置设备可见性。

### 1. 准备工作区和参考目录

```bash
umask 077
EDIT=/work/qwen-edits
PROFILE=qwen4-bf16-tp2-release1
REFS="/work/approved/$PROFILE"
mkdir -p -m 700 "$REFS"
ascend-hotreload init-workspace --dest "$EDIT" --package vllm --package vllm_ascend --json
```

在工作区外启动 V1。业务端口仍归原生 vLLM。参考目录可以为空，服务启动后再编辑代码。使用独立的目录存放不同模型、精度、设备和并行配置的参考。

```bash
ascend-hotreload serve --name live --workspace "$EDIT" \
  --restart-profile "$PROFILE" --restart-ref "$REFS" -- \
  vllm serve "$MODEL" --port 8000 "${NATIVE_ARGS[@]}"
```

在另一终端查看 `ascend-hotreload --target live status --json`。修改 `$EDIT` 内的文件后，若尚无参考，`plan --worktree "$EDIT"` 返回 `REFERENCE_REQUIRED` 和 `source.filename`。此时服务继续执行 V1。指定 `--restart-ref` 后，工作区请求自动采用整树模式。

### 2. 启动并核实 V2

```bash
ascend-hotreload serve --name fresh --boot-worktree "$EDIT" \
  --restart-profile "$PROFILE" -- \
  vllm serve "$MODEL" --port 8001 "${NATIVE_ARGS[@]}"
```

服务会将已编辑的文件写入本次启动的私有目录。未变更的依赖和二进制扩展由已安装软件包提供。保持安装目录及权重只读、稳定，避免将工作区放入 `PYTHONPATH`。两个服务的原生参数顺序也要一致，HTTP 端口值可不同。

```bash
ascend-hotreload --target fresh boot-check --json
ascend-hotreload --target fresh restart-reference --request-id sample-v2 --json > cold.json
```

`boot-check` 报告每个 Worker 上已编辑模块的来源和字节摘要。未导入的模块返回 `BOOT_INCOMPLETE`，被其他文件遮蔽或内容漂移返回 `BOOT_MISMATCH`。检查不会强制导入。涉及初始化的 V2 可以正常冷启动，但 `status.restart.calibratable=false` 时不能作为原地更新的授权。

### 3. 审核并登记参考

只有可信的服务操作者才应写入参考目录。文件摘要能防止版本混用，不能鉴别签发人。`PROFILE` 由操作者指定，应绑定镜像、驱动、模型权重版本和环境。程序没有读取全量权重来生成身份。请检查冷启动来源、原生参数和检查点后再登记。编辑区内的源码也必须可信，候选执行与服务拥有相同权限。

```bash
SNAP=$(jq -er 'select(.code=="REFERENCE") | .evidence.evidence.snapshot | select(test("^[a-f0-9]{64}$"))' cold.json)
tmp=$(mktemp "$REFS/.pending.XXXXXX")
cp cold.json "$tmp"
chmod 600 "$tmp"
ln "$tmp" "$REFS/$SNAP.json" && unlink "$tmp"
```

文件名已存在时先核对原记录，避免覆盖。也可以在启动 V1 时直接传 `--restart-ref /path/to/cold.json` 固定一份已审核的参考。目录模式支持后续补充参考。计划会绑定参考摘要，使用旧计划时替换文件会导致拒绝。

### 4. 试运行、提交和撤回

在 Bash 中启用 `set -euo pipefail`，并为每次独立操作选择新的请求 ID。跨终端使用时把上面的变量设置成同一组值。

```bash
set -euo pipefail
status=$(ascend-hotreload --target live status --json)
session=$(jq -er .session <<<"$status")
rev=$(jq -er .revision <<<"$status")
hr=(ascend-hotreload --target live --session "$session")
"${hr[@]}" plan --worktree "$EDIT" --restart-equivalent --json > plan.json
plan=$(jq -er 'select(.code=="PLANNED") | .plan_id' plan.json)
run=$(python -c 'import uuid; print(uuid.uuid4().hex)')
"${hr[@]}" trial --plan "$plan" --request-id "try-$run" --json > trial.json
trial=$(jq -er 'select(.code=="TRIAL_RESTORED") | .trial_id' trial.json)
"${hr[@]}" apply --trial "$trial" --expected-revision "$rev" \
  --request-id "use-$run" --json > apply.json
jq '(.evidence.engine // .evidence).validation' apply.json
```

`trial` 在重新接收业务前恢复 V1。`apply` 才会留下 V2。保留 V2 时在这里停止。继续以下步骤会撤销此次发布，并离线检查四份记录。

```bash
current=$(jq -er 'select(.code=="COMMITTED") | .revision' apply.json)
"${hr[@]}" rollback --to "$rev" --expected-revision "$current" \
  --request-id "undo-$run" --json > rollback.json
ascend-hotreload verify-restart --cold cold.json --trial trial.json \
  --apply apply.json --rollback rollback.json --json
```

离线核验会重算各 Worker 的逐步 logits 摘要，并检查试运行、试运行恢复、正式提交和回滚四次状态变化。使用整图时，还要核对每个形状的回放记录。需要重捕时，每个模型调用位置和每个形状都应有捕获记录。丢失这些记录、混入其他进程的结果或版本顺序异常会返回 `EVIDENCE_MISMATCH`。这个命令只读取文件，不连接服务。

同一请求超时，先通过 `receipt --request-id ID` 查询，再用原参数和原 ID 重试。撤回会生成新 revision。当前只允许一份活动的整树版本。重新提交同一份快照返回 `NOOP`，修改为另一份快照或将文件改回干净状态时，`ACTIVE_REVISION` 会给出撤回目标。编辑磁盘文件本身不会撤回线上代码。

## 实机验证

实验环境为镜像 `aa3c8b28c555`、两张 Ascend 950DT、Qwen4-35B-A3B、BF16、纯文本、上下文上限 4096、并发上限 8 和每步 2048 token。下表两种配置分别建立冷启动参考。实机测试关闭前缀缓存和异步调度。DP2 加专家并行使用 `TASK_QUEUE_ENABLE=0` 和 `FULL_DECODE_ONLY`，验证形状 1、2、4、8。这些参数由实验命令传入，插件不会自动设置。

修改涵盖 3 个文件中 5 个方法。每个 Worker 有 40 个解码层、1 个外层模型、1 个昇腾模型及 2 个 runner 调用位置。在隔离副本中将模型输出张量乘以 1.03125，故意制造与 V1 不同的 V2，再对比独立启动的 V2。实验未修改已安装的模型代码和权重。

| 配置 | 试运行并恢复 | 正式提交 | 回滚 | 热 V2 与冷 V2 最大对数概率差 | 热 V2 与 V1 最大对数概率差 |
|---|---:|---:|---:|---:|---:|
| TP2 Eager | 2.112 s | 1.323 s | 0.791 s | 0 | 0.783205 |
| DP2、TP1、EP、完整解码图 | 11.468 s | 7.129 s | 5.310 s | 0 | 0.798067 |

这里的耗时是单轮引擎事务记录，不含首次拉起服务、外部控制器规划、独立生成参考和后续 HTTP 复验。两组实验均保留原进程和权重、KV 存储身份，提交前已撤除临时探针。同一个请求 ID 重试返回相同记录。恢复后校验结果回到 V1。DP2 的两个 API、两个 EngineCore 和两个 Worker 共同参与，试运行切入、试运行恢复、正式提交、回滚各重捕一次。

除内部校验外，另用两条各 5 token 的固定输入，从 HTTP 接口采集 8 个可比较位置，每次重复 3 轮。表中最大差值只描述这些位置。TP2 组在另一个问答样例上，尽管 V1、V2 生成的 8 个 token 相同，完整 logits 摘要和对数概率已经改变。

反向实验也核实了三种情形。没有预先审核的 V2 参考时，改变输出的候选被拒绝，原始分数恢复。生成计划后再次编辑文件时返回 `STALE_WORKSPACE`。在相同补丁中加入构造逻辑时返回 `COLD_START_REQUIRED`，不提交剩余方法。

另一次实验将乘数移到 `AscendQwen4ExpModel.__init__`，在 `forward` 中读取新增的实例字段。规划器标出该构造函数。独立启动后 `boot-check` 确认两张卡均从快照加载了三个编辑文件，8 个位置的对数概率与直接使用相同乘数的冷 V2 一致。这个结果只验证了新进程的加载路径，旧进程没有执行初始化代码。

DP2 的第一次拉起在 Engram 主机共享内存注册时失败，单次注册约需 38.1 GiB。将隔离容器的共享内存上限从 12 GiB 增加到 128 GiB 后，同一组原生参数完成启动。这是本次模型、拓扑及镜像的资源需求，并非工具对所有部署的要求。
