# RSI 离线验收统计

在仓库根目录运行。程序只读本地案例与回执，不连接推理服务，也不执行 PR 中的代码。

当前清单含 30 项历史修改，其中 vLLM 11 项、vLLM-Ascend 19 项。每项都固定第一父提交、目标提交和由父目录树及完整文件差异计算出的 `target_snapshot`。原提交验收必须匹配清单中的快照，单靠提交 ID 和同名文件不能通过。清单状态描述离线材料，实测结果由输入回执另行计算。

```bash
python -m benchmarks.rsi_coverage
python -m benchmarks.rsi_coverage trials.jsonl
python -m benchmarks.rsi_coverage --context '{"task_id":"fusion-v2","device":"cpu"}' trial.json
```

无参数时只统计 [vLLM](../benchmarks/cases/vllm.json) 和 [vLLM-Ascend](../benchmarks/cases/ascend.json) 案例库。案例说明与本次输入的实测结果分开。没有提供回执时，各阶段成功率未知，人工列出的层级、符号和支持说明不计入引擎识别率。

### 核对历史版本

已有可信的本地完整克隆时，可以直接读取 Git 对象。下例不切换分支、不导入目标代码，也不访问服务。

```bash
python -m benchmarks.pin_history /src/vllm-ascend ascend-26361 ascend-26172 ascend-26047 ascend-26084 ascend-26070 ascend-26033 > pinned.jsonl
```

工具检查第一父提交、完整文件清单、源树与目标版本各文件摘要。已固定 `target_snapshot` 时还会核对快照。每行列出静态入口或阻塞原因，遇到缺失提交、文件类型或权限变化时中止。静态结果不能作为试验成功回执。独立复现时还需人工核对运行条件、编译制品与实际服务部署。

### 在原始父提交上复现

[vLLM-Ascend #26361](https://github.com/vllm-project/vllm-ascend/pull/26361) 在单机 950DT、Qwen4-35B-A3B、TP2 下验证。独立启动父提交，在隔离工作树应用完整差异，用 `git write-tree` 核对目标提交的树和四个文件的摘要。固定请求未命中，使用[指定 token 的工作负载](WORKLOAD.zh-CN.md)后每个 Worker 发射新版内核 4 次、旧版 0 次。更新 0.242 秒，暂停接单 10.631 秒，含验证与恢复的试验共 11.273 秒。吞吐差异无法判定。

热试验只覆盖 4 个指定 token 的小批次。另在修复后的版本单独运行该 PR 的 15 个单卡测试，含 152064 列，全部通过。没有对旧版执行可能越界的大输入。案例库记录当次结果，离线统计仍需提供回执。若案例已固定 `target_snapshot`，输入的目标快照和引擎回执必须与该值一致。

### 在兼容基线上重放完整补丁

若镜像已包含优化，可在隔离的源码副本里对原始补丁运行 `git apply --reverse --check`，人工审阅后反向应用，再从该副本独立启动。对服务新建的编辑区正向应用同一份补丁，核对所有文件的变更前后 SHA-256，再执行 `hr try --full`。不要对业务服务或共享安装目录做反向修改。

例如 [vLLM #61640](https://github.com/vllm-project/vllm/pull/61640) 的案例记录了兼容文件摘要。元数据设置 `case_id=vllm-61640`、`scope=compatible_patch`、`compatible_base=vllm-0.35.0-reverse-61640`，并传入实际补丁的 `patch_sha256`。工具核对清单、摘要和完整回执。实机通过时单列在 `historical_pr.compatible_patches`。仅原始父提交的完整复现才计入 `historical_pr.verified`。

## 如何提供证据

输入可为单个 JSON 对象、JSON 数组或每行一个对象的 JSONL。使用 `hr try --full` 的原始输出，元数据放在命令行的 `--context` 中。批量统计时，每条记录将原始对象放在 `receipt` 字段，同级元数据覆盖共享值。下面是一个缩例的元数据示例，请按实测填写。

```json
{
  "task_id": "swa-small-tp2",
  "scope": "minimal",
  "case_id": "ascend-16542",
  "model": "test-model",
  "optimization": "kernel_fusion",
  "graph": "eager",
  "topology": "TP2",
  "device": "npu",
  "devices": 2,
  "nodes": 1,
  "device_seconds": 120
}
```

- 用稳定的 `task_id` 关联同一个任务的重试。按时间先后输入，每个任务只取最后一次的结论，累计各次的成本。相同会话和请求 ID 的回放不重复计费，冲突回执报错。省略任务 ID 时，使用会话和请求 ID 或计划 ID。同一变更在不同部署上的测试请分别编号。
- `device` 可填 `static`、`cpu`、`npu`、`gpu`。实机还需 `devices` 和 `nodes`，分别表示卡数和节点数。来源不明的回执单列为 `unspecified`。可用 `hr reload --dry-run --full` 检查计划，未执行的计划只进入静态分组。
- 默认 `scope=minimal`。完整复现须显式指定 `scope=full_pr`、`case_id`、案例库对应的 `base`、`target`，以及独立核对目标提交所得的 `target_snapshot`。后者使用引擎冻结基线到目标差异时生成的快照 ID。统计程序核对基线、完整文件清单、零排除项和快照。仅实机完整工作树通过执行、命中、精度及恢复检查，且无需完整重启，才计入 `historical_pr.verified`。同一 PR 最多计一次，案例原始状态保留。离线程序无法认证设备来源或提交内容，请只导入可信记录。
- `hr try` 自动恢复的结果计入 `restored`。对完整工作树正式发布时，可在 `receipt` 放 `hr reload --full` 结果，在同级 `rollback` 放对应的 `hr rollback --full` 结果。两者须来自同一会话、实例和发布链。单独的提交、恢复未确认或缺失证据均不计恢复成功。

## 如何读报告

`tasks` 保留逐任务结论。`overall` 汇总所有输入，实机结果请单看 `by.tier` 的 `single_device`、`multi_device` 和 `multi_node`。`by` 同时按设备、复现范围、层级、模型、优化类型、图模式、拓扑及失败原因分组。联合修改按每个涉及的层级各计一次，分组不可相加。

每项 `rate = passed / known`，分母只含明确成功或失败的任务。`unknown` 包含未测、证据不足或不适用，分母为零时比率为 `null`。分别统计源码识别、运行时发现、有效计划、执行、命中、精度、恢复和免完整重启。精度限于回执中的抽样及验证依据。填写 `full_restart=true` 可记录实际发生的完整重启。

程序从基线、候选、恢复三组样本重新计算性能结论。只有实测 NPU 任务通过热加载验证，且性能明确提升或退化时，才贡献一条有效结论。`device_seconds` 为所有 NPU 的总占用秒数，须含失败和重试开销，不能用 CLI 耗时代替。任一 NPU 任务费用缺失，`conclusions_per_npu_hour` 返回 `null`。

稳定性单列在 `stability`。预热后，用同一任务、会话和计划输入至少 10 个不同请求的试验回执，附上自定的 `stability_limits`，如 `{"rss_kb":4096,"fds":0,"allocated":0,"reserved":0}`。按每轮更新与恢复合计各 Worker 的资源净变化，显存单位为字节。轮数不足或验证不全时不给通过结论。达标只适用于已测轮数和预算，无法证明更长时间内无泄漏。
