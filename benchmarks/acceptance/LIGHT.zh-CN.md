# 在 A5 上复现 LIGHT、OFF 和回退检查

这些脚本只用于单独的实验实例。它们会在编辑副本里修改指定的 Python 文件，启动独占的 TP2 服务，提交、撤销修改并主动制造单卡故障。不能把运行中的业务目录挂到 `/verify/edits`。脚本只终止自己启动的进程。不可用或存在其他占用的卡不参与实验。

这份四组对照使用冻结提交 `486937b`。复现历史计时时，请使用该版本和对应的基准清单。后续版本默认只保留一个直接父版，新增的连续发布、试跑和 AISBench 专项见 [单级回滚验收](STABILITY.zh-CN.md)。两批实验分别记录代码版本和验证范围。

## 环境

- A5 openEuler，镜像 `quay.io/ascend/vllm-ascend:v0.34.0rc1-a5-openeuler`。容器只映射两张已空闲且健康的卡，使用逻辑卡 0 和 1、端口 18205、私有工作目录 `/verify` 和只读权重。
- `/verify/edits` 是与运行包同一版本的干净 Ascend Git 编辑副本。`/verify/candidate` 是待测插件代码，`hr` 已安装。工作目录和文件必须由实验用户控制。保留 `/verify/runs` 用于回执。相同实验名不能重复使用。
- `/verify/Qwen4-35B-A3B-FP8` 和 `/verify/tokenizer` 为该镜像能加载的模型和分词器入口。此次运行采用独立兼容目录，按镜像中已有 Qwen4Exp 实现解释配置，保留原始 FP8 权重。仅对 NPU FP8 的 PLE embedding 用等位宽的 uint8 视图执行索引再恢复原 dtype。所有组使用相同实现。验证命令、TP、批次和图大小见 `benchmarks/a5_matrix.py`。
- 以下命令在实验容器内执行。先从含基线历史的本地插件 Git 仓库根目录执行 `python benchmarks/build_comparison.py <新目录>`，将生成的独立旧版对照放在 `/verify/refA2`。保留 `reference.json` 以复查源码。基线包含相同的 A5 兼容适配及测量点。两组都启用计时，比较时不用相加重叠子区间。

## 运行时回退和 OFF

```bash
cd /verify/candidate
export PYTHONPATH=/verify/candidate:/verify/compat:${PYTHONPATH:-}
python -B -m benchmarks.a5_recovery --label safety --pkg /verify/candidate
python -B -m benchmarks.audit_recovery /verify/runs/safety --output /verify/runs/safetyAudit.json
```

每种模式按 clean、faults、commit 的顺序使用三个独立服务。clean 中有真实排队请求、嵌套发布、相同 ID 重放、错误 Token 和联合变更。faults 使用 clean 成功回执构造一个带备选波次的短请求提示，故意丢失一次首轮命中以验证补测上限。另对单卡安装、参数、图和故障恢复进行检查。commit 检查少一份提交确认时能否保持隔离。故障钩子只在独立试验目录启用。验证期间复用 `hr --full` 输出详细回执，验证模式始终为 LIGHT。

实验驱动在普通请求前后通过管理端显式检查 OFF 状态。正常请求不会拉取验证状态。参数字节检查只在隔离的 clean 和 faults 服务中由实验驱动调用，不在热更新、普通请求或下方计时路径里执行。NPU 上对底层存储按 16 MiB 分块读取，避免对私有 NZ 格式改形状。比对两张卡各自的摘要，包含同一存储的共享关系与参数布局。

## 连续试跑

在同一实验容器中连续执行。A 把旧版默认 3 次测量和显式关闭测量配为 A0、A1。B0 关闭基线复用，B1 启用复用。B0 和 B1 默认不压测。Eager 和 FULL_DECODE_ONLY 各跑 5 个区组，每个路径每组预热 1 次、正式 20 次。下例展示可复现的平衡顺序。已经创建的目录不能覆盖。

```bash
pkg=/verify/candidate
args=()
labels=()
orders=("A B0 B1" "B1 B0 A" "B0 A B1" "A B1 B0" "B1 A B0")
for i in 0 1 2 3 4; do
  modes=(graph eager)
  if (( i%2 )); then modes=(eager graph); fi
  read -ra arms <<< "${orders[$i]}"
  for mode in "${modes[@]}"; do
    for j in 0 1 2; do
      k=$j
      if [[ $mode == eager ]]; then k=$((2-j)); fi
      arm=${arms[$k]}
      label="${mode:0:1}$arm$i"
      args+=(--batch "$label/$mode/$arm/$i")
      labels+=("$label")
    done
  done
done
python -B -m benchmarks.a5_matrix --reference /verify/refA2 --candidate "$pkg" \
  --script "$pkg/benchmarks/agent_loop.py" "${args[@]}"
python -B -m benchmarks.accept_light /verify/runs "${labels[@]}" --output /verify/runs/validated
```

发布和显式回滚单独计时，采用 A1、B0、B1 三组。例子只启动一个区组。构造完整批次时使用新标签，按上例替换 A 为 A1，审计时提供完整的 30 个标签并加 `--complete`。

```bash
python -B -m benchmarks.a5_publication --reference /verify/refA2 --candidate "$pkg" \
  --batch pubGraphB10/graph/B1/0
python -B -m benchmarks.a5_publication --audit /verify/runs --labels pubGraphB10 \
  --output /verify/runs/one-publication
```

`--cold --cases rank hc --rounds 2` 用于独立观察首次编译，单独保存。冷编译的样本不混入稳态数据。各区组使用本机 Qwen 读取上轮结果并在两种候选中受限地选一个，成对覆盖。完整 Loop 包括该决策、编辑、命令、服务验证、回执处理和本轮判断。它不包含外部代码生成助手自由编写方案的时间。发布和显式回滚分别给出时间。

## 读报告

以 `light.json` 的冻结配置为准。每个更新路径分别判断 A1 到 B1 的暂停与完整 Loop 的均值和 P95 是否下降，配对区组均值节省的 95% 置信区间下界需大于零。P95 为升序第 `ceil(0.95 × n)` 项。失败、缺失、未恢复、回执重复、暖机和受控故障均需保留，不能混入成功快路径。以原始回执和 `iterations.csv`、`actions.csv` 为依据复核。没有足够的配对数据时不能作通过结论。
