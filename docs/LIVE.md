# 在 vllm serve 中更新运行中的实现

适用于独占的 Linux 昇腾实例。先安装插件再启动服务。服务启动后可以多次更新、验证、撤销，不用重读模型分片。普通请求继续使用 vLLM 自己的 OpenAI 接口。尚不能接管一个启动时没有加载插件的进程。

## 1. 启动和第一次替换

在已有匹配版本的 vLLM、vLLM-Ascend、torch_npu、Triton 和 CANN 环境中操作。保留设备软件栈，另外检查 `pyproject.toml` 中的依赖。需要 vLLM 支持 `vllm.endpoint_plugins`、`--worker-extension-cls` 以及本文使用的 V2 生命周期接口。实机版本见[实测记录](LIVE-RESULTS.md)。

```bash
python -m pip install -e . --no-build-isolation --no-deps
umask 077
export RSI_LIVE_JOURNAL_DIR="$(mktemp -d)"
export RSI_LIVE_TOKEN_FILE="$RSI_LIVE_JOURNAL_DIR/admin.key"
python -c 'import secrets; print(secrets.token_hex(32))' > "$RSI_LIVE_TOKEN_FILE"
export RSI_GRAPH_MODE=EAGER
export RSI_LIVE_AUDIT_WEIGHTS=1
bash serve_live.sh "$MODEL" --served-model-name demo --tensor-parallel-size "$TP" \
  --port 8000 --max-model-len 4096 --max-num-batched-tokens 2048
```

`MODEL`、`TP`、可见设备、通信环境和模型专用的启动参数由部署方设置。需要图模式时在启动前指定 `RSI_GRAPH_MODE=FULL_DECODE_ONLY`。示例脚本使用 1、2、4、8 四个捕获桶，`TASK_QUEUE_ENABLE=0`，关闭异步调度和前缀缓存。若已有 `VLLM_PLUGINS` 白名单，脚本会在其后追加 `ascend_hotreload`，请保留 Ascend 及模型本身需要的插件。

在同机另一终端把 `RSI_LIVE_TOKEN_FILE` 指向上述文件。命令行从文件读取凭据，不在参数中传密钥。

```bash
rsi=(ascend-hotreload --url http://127.0.0.1:8000 --token-file "$RSI_LIVE_TOKEN_FILE")
"${rsi[@]}" status
"${rsi[@]}" sites --prefix model.
"${rsi[@]}" sites --prefix api.
"${rsi[@]}" sites --prefix engine.
"${rsi[@]}" plan --kind python --site runner.sample --variant observe
"${rsi[@]}" apply --kind python --site runner.sample --variant observe --request-id trial-01
curl -fsS http://127.0.0.1:8000/v1/completions -H 'Content-Type: application/json' \
  -d '{"model":"demo","prompt":"Describe an inference server","temperature":0,"max_tokens":8,"logprobs":5}'
"${rsi[@]}" status
"${rsi[@]}" rollback --target-request-id trial-01 --request-id undo-01
```

`observe` 用于检查实际调用。比较 apply 回执和真实推理之后的 `status.workers[].active.stats.calls`。若更新命中图内方法，回放通常不会再进入 Python。此时检查各桶的 `recordings` 以及真实请求后增长的 `graph.replays`。站点列表每页至多 200 个 Worker 方法，使用 `sites --prefix model. --after <next_after>` 翻页。站点存在只说明找到了运行对象，最终还要通过命中和数值验证。

## 2. 管理协议

使用回环地址。管理路由应只对可信操作者开放，部署代理不要转发 `/v1/rsi/*`。服务仅接受单个 `Authorization: Bearer <token>`。POST 要求 `Content-Type: application/json`、显式 Content-Length、正文不超过 8192 字节。普通 vLLM 服务的鉴权是另一层检查。带全局 API key 的配置未做兼容承诺。

| 路由 | 请求与结果 |
|---|---|
| GET `/v1/rsi/status` | 返回实例、版本、最近可撤销请求、调度器、API 绑定和所有 Worker 状态 |
| GET `/v1/rsi/sites` | 可传 `prefix` 和 `after`，返回 API 处理器、调度入口、模型模块、已注册 Triton 路径和原生包 |
| GET `/v1/rsi/kv` | 查询真实块数、最小安全配额、可用块、保留块和能力拒绝原因 |
| POST `/v1/rsi/plan` | 只传变更正文，预检目标与预计动作，不执行候选 |
| POST `/v1/rsi/apply` | 变更正文加 `instance`、`expected_epoch` 和 `request_id` |
| POST `/v1/rsi/rollback` | 相同版本前提，新的 `request_id` 加 `target_request_id` |
| GET `/v1/rsi/receipt?request_id=...` | 查询当前实例缓存的请求结果。最多 256 份，当前活动候选的回执不会被淘汰 |
| POST `/v1/rsi/audit` | 传 `{}`，需要启动时打开审计。排空后分块读取每个 rank 的注册参数并计算 SHA-256 |
| POST `/v1/rsi/reference` | 传 `{"prior":{"max_num_active_reqs":8,"max_num_scheduled_tokens":2048}}`，限未更新过的冷启动目标实例 |

例如 `apply` 的请求体如下，实际版本从 `status` 获取。

```json
{
  "instance": "以实际实例ID替换",
  "expected_epoch": 0,
  "request_id": "rank-01",
  "kind": "triton",
  "site": "sample.token_ranks",
  "variant": "tile4096"
}
```

同一时刻只允许一项试验。成功后候选保持激活，下一项试验前先撤销当前候选。更新和撤销各增加一次用户可见版本。调度器和 Worker 另有内部版本，已拒绝的调度试验也可能推进内部版本。管理请求断开后由服务继续执行。客户端用同一请求 ID 查回执，不能用一个新 ID 推测性重发。相同 ID、相同正文在回执窗口内幂等，冲突、过期版本及忙碌返回 409。超过窗口时先检查实例与状态。

更新会暂时拒绝新的推理请求，返回 503 和 `Retry-After: 1`，已有请求含 SSE 流会先排空。未知的多卡提交结果、验证恢复失败等情况使实例进入 `QUARANTINED`，停止接单。保留日志，用已知稳定部署重启，核查新实例后再导入流量。不要直接打开旧实例的准入开关。每个实例的 JSONL 日志在关键决策点同步写盘，不会在新进程中自动执行旧候选。

## 3. 发布新源码或二进制

内置变体便于先跑通验证。要在启动后增加候选，部署前需配置签名公钥、私有制品目录及部署 ID。部署 ID 由操作者绑定到具体的模型权重、分词器、镜像、插件版本、设备和配置。更换这些内容时更换 ID。

在可信签发环境中操作。签名私钥留在服务之外，部署目录由可信发布方管理，服务端只读挂载，使用运行用户拥有的 0700 目录。示例中的目录应为绝对路径。

```bash
approval=(python -m vllm_ascend_hotreload.live.approved)
"${approval[@]}" keygen --key "$PRIVATE_KEY"
"${approval[@]}" publish --key "$PRIVATE_KEY" --store "$STORE" --profile "$PROFILE" \
  --kind triton --site sample.token_ranks --file examples/live/rank_kernel.py
```

服务端启动之前设置 `RSI_LIVE_PUBKEY_HEX` 为 keygen 返回的公钥、`RSI_LIVE_STORE` 为只读副本路径、`RSI_LIVE_PROFILE` 为相同的部署 ID。后续发布可在运行中完成。用 publish 返回的 64 位小写十六进制摘要作为 `--variant`。管理 API 不接收源代码、路径或任意导入表达式。

| 类型 | 候选约定与限制 |
|---|---|
| Python | `replace(original, *args, **kwargs)`。选择单个运行对象，参考 [observe.py](../examples/live/observe.py) 和 [scale.py](../examples/live/scale.py)。保持调用契约、通信顺序与参数布局。 |
| Triton | `build()` 返回完成私有预检且尚未安装的 KernelPatch。参考 [独立新内核](../examples/live/rank_kernel.py) 和 [内联 helper](../examples/live/gdn_linked.py)。将依赖与调优结果固定到同一签名版本，改变 helper 也重新编译调用者。 |
| Ascend C | 指定 `--abi copy`、`copy_small`、`add`、`hc256` 或 `hc512`。以站点和 ABI 为边界，验证摘要、设备、布局、边界与预检输出。 |

撤销使用相同签发身份和作用域。已生效的实现不会被后台强制切断，仍可通过 rollback 恢复旧快照。

```bash
"${approval[@]}" revoke --key "$PRIVATE_KEY" --store "$STORE" --profile "$PROFILE" \
  --kind triton --site sample.token_ranks --variant "$SHA256"
```

签名确认来源与字节完整性。通过审核的代码在进程内具有完整权限。必须审查 import、全局副作用、设备和通信访问。保护制品存储免遭撤销记录删除或版本倒退。不同源码的常驻上限为每进程 32 份，原生库单独限额。运行中不卸载已装入的库，达到限额后更换实例。

### 离线编译和设备预检

在匹配的昇腾工具链中设置目标架构。当前示例默认为 `dav-3510`。启动服务时可以钉住可信目录中的原生变体，也可以用前述签名机制单独发布。以下设备实验应与在线负载隔离。

```bash
umask 077
export RSI_NATIVE_DIR="$(mktemp -d)"
bash native/build_live.sh "$RSI_NATIVE_DIR" > "$RSI_NATIVE_DIR/tensor.list"
bash native/hc_build.sh "$RSI_NATIVE_DIR" > "$RSI_NATIVE_DIR/hc.list"
export RSI_NATIVE_CATALOG="$(awk '{print $1"="$2}' "$RSI_NATIVE_DIR/tensor.list" | paste -sd, -)"
export RSI_HC_NATIVE_CATALOG="$(awk '{print $1"="$2}' "$RSI_NATIVE_DIR/hc.list" | paste -sd, -)"
python -m vllm_ascend_hotreload.live.hc_native --negative
python -m examples.live.check_gdn_linked --negative --tune --rows 128 --heads 16
```

## 4. 对正在运行的调度器加检查

`engine.scheduler.schedule` 在同步 EngineCore 的真实调度步骤内切换。外层预算观测器保留。用以下命令观察一次变更。

```bash
"${rsi[@]}" apply --kind python --site engine.scheduler.schedule --variant observe --request-id check-step
# 从普通推理接口提交请求后，再查询命中次数。
"${rsi[@]}" status
"${rsi[@]}" rollback --target-request-id check-step
```

换成自定义逻辑时，按前述流程签发 [schedule.py](../examples/live/schedule.py)，将 `--variant` 换成签名版本摘要。该位置采用专用约定。函数按原参数调用一次 `original`，获得只读的本步 token 数和请求数，并返回同一个摘要。真正的调度输出仍由引擎持有。此处允许增加一致性检查、统计等逻辑，不能借此重排队列、改动已分配的 KV 块或重写调度算法。

`status.scheduler.schedule_generation` 记录绑定与撤销次数。真实请求后核对 `schedule_patch.stats.calls` 与 `original_calls` 同步增加，`errors`、`fallbacks`、`bypassed` 均为零。预检时发现漏调、重复调用、异常或替换返回值即拒绝。运行中若新分支失败，调度器继续使用原始结果，后续旁路该候选。此时需要告警并撤销，不能把服务仍可用算作候选成功。调度器自身异常会向上抛出，避免重复修改请求状态。这个入口未向异步调度器和自定义调度器开放。

## 5. 调整调度预算和缓存配额

```bash
"${rsi[@]}" plan --kind scheduler --max-num-active-reqs 2 --max-num-scheduled-tokens 512
"${rsi[@]}" plan --kind scheduler --long-prefill-token-threshold 512
"${rsi[@]}" kv
"${rsi[@]}" plan --kind scheduler --kv-allocatable-blocks 1970
```

两项预算可以一起调整。长预填充阈值、KV 额度均独立提交。上面的数字是例子，按本实例查询结果确定。把 `plan` 换为 `apply` 后才会实际执行。调度预算不能超过启动容量。长预填充阈值仅在请求相互竞争时起作用，设为 0 可关闭。KV 额度持有或归还原有物理池中的空闲块，保留系统空块和多组最坏容量，持有期间避免其他维护操作。观察时从占用量中单列保留块。

**调度策略变化可能改变 token 和概率。** 默认要求新旧输出逐项相同。若目标确实允许改变分批语义，请由独立部署先以目标参数冷启动，再调用 `reference`。同一批探针重复运行两次一致后返回 pin。人工核对准确率与任务要求后，在待更新服务启动前将明确批准的 pin 写入 `RSI_LIVE_LIMITS_REFS`，多个值用逗号分隔。该策略只适用于调度预算和长预填充阈值，不豁免代码更新及 KV 额度的精度检查。

```bash
"${rsi[@]}" reference --prior-max-num-active-reqs 8 --prior-max-num-scheduled-tokens 2048
```

校准阈值变化时还需提供 `--prior-long-prefill-token-threshold`。目标与原部署的模型、TP、捕获桶、部署 ID、运行库版本和测试负载必须匹配。回执中 `policy=approved-cold-target` 与 `matches_reference=false` 表示热结果匹配已批准目标，但与旧配置存在差异。撤销必须恢复原配置的实测结果。基准采集和审批需要独立流程，HTTP 服务本身不能证明两个部署物理隔离。
