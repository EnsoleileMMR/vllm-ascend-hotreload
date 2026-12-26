# RSI V4 服务与调用指南

[V4](../README.md) | [L0-L6](L0-L6.md) | [Validation](VALIDATION.md)


主线用于推理代码和调度配置的热更新。模型、权重和 KV 存储格式保持原状。单机独占同步 EngineCore，通过 FastAPI 和 HTTP/1.1 暴露本机私有 Unix socket。无公网监听。需要专门启动此实例，不能接管已在运行的 vllm serve。

## 准备可复现的单卡实例

以下在指定镜像内、项目根目录执行，模型只读挂载 /model。逻辑设备 0 由容器映射决定，必须事先核对。脚本使用 vLLM V2 Runner、Qwen3-8B BF16、1024 上下文、8 个序列、2048 token 预算、4 GiB KV 预算、1/2/4/8 FULL_DECODE_ONLY。关闭前缀缓存、异步调度、投机解码和模型编译。

生产部署要在独立可信环境审查并签名。以下最小例子仅供隔离试验，它生成一次性签名密钥，服务只得到公钥。复制启动目录时保留文件权限。需要 cryptography、pydantic、fastapi、uvicorn，验收另需 httpx。

```bash
set -eu
umask 077
export D=/lab/rsi-private
mkdir -m 700 "$D"
python - <<'PY'
import os,secrets
from pathlib import Path
from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey
from vllm_ascend_hotreload.api.release import publish,atomic
root=Path(os.environ["D"])
for k in ("admin","user"):
    atomic(root/(k+".key"),secrets.token_hex(32).encode())
signer=Ed25519PrivateKey.generate()
atomic(Path("/lab/pinned.pub"),signer.public_key().public_bytes_raw())
publish(root,1,1,[("layer0.activation","candidates/linked"),
                  ("runner.sample","candidates/sampler.py")],signer)
PY
bash serve_local.sh "$D" 0 /lab/pinned.pub
```

另一个终端用 Bash 调用。凭据经 curl 标准输入传入。请勿打开命令跟踪。

```bash
set -eu
D=/lab/rsi-private
admin() {
  printf 'Authorization: Bearer %s\n' "$(cat "$D/admin.key")" |
    curl -sS --fail-with-body --unix-socket "$D/admin.sock" -H @- \
      -H 'Content-Type: application/json' "http://localhost/v1/rsi/$1" "${@:2}"
}
state=$(admin status)
body=$(python - "$state" "$D/release.json" <<'PY'
import sys,json
s=json.loads(sys.argv[1])
site,sha=json.load(open(sys.argv[2]))["manifest"]["approved"][0]
print(json.dumps(dict(model=s["model"],instance=s["instance"],expected_epoch=s["epoch"],
                      request_id="rsi_demo_01",site=site,sha256=sha)))
PY
)
admin plan -d "$body"
admin apply -d "$body"
admin jobs/rsi_demo_01
admin status
```

## 发布和更新

| 路径 | 方法 | 用途 |
|---|---|---|
| /v1/rsi/status | GET | 看 instance、epoch、approval_revision、bindings、各 rank 命中和调度参数 |
| /v1/rsi/sites | GET | 查询本次运行可用的站点 |
| /v1/rsi/plan | POST | 与 apply 同体，核对策略和预算，预测是否要重捕，不执行制品 |
| /v1/rsi/apply | POST | 执行并返回最终回执 |
| /v1/rsi/rollback | POST | 新请求 ID，target_request_id 必须是栈顶。成功后 epoch 加一 |
| /v1/rsi/jobs/{id} | GET | 当前实例的回执。追加 ?instance=旧实例号 可跨进程追溯 |
| /v1/rsi/approvals/refresh | POST | 重新验签本地 release.json，不执行补丁，不修改引擎 epoch |
| /v1/chat/completions | POST | 独立业务密钥，文本、单回答、非流式，响应包含 rsi_epoch |

每个写请求需要 JSON、Content-Length 和单个 Bearer 认证头。上限 16 KiB。不允许发送路径、源代码、任意 RPC 或跳过重捕的参数。聊天内容里的 /reset triton 只会作为普通文本。

| site | 附加字段 | 生效位置 |
|---|---|---|
| runner.sample | sha256 | L0，采样入口 |
| layer0.activation | sha256 | L1，首层激活，图内按 L2 处理 |
| layer0.mlp | sha256 | L2，首层 MLP |
| output.native_gain | sha256 | L3，输出投影，固定 ABI |
| scheduler.admission | active_limit | L4，准入上限 1 到 8 |
| scheduler.budget | tokens 和 reserved_blocks | L4，调度 token 上限和逻辑保留，通常将保留量设为 0 |
| bindings.remove | binding | 单独还原一个代码位，可再次回滚 |
| kv.resize | blocks | 既有物理容量扩缩入口，需要排空和重捕，日常验收不用 |

例如只恢复首层 Triton，POST /v1/rsi/apply。实例号及版本从 status 读取，示例不可直接重发。

```json
{"model":"Qwen3-8B","instance":"0123456789abcdef0123456789abcdef","expected_epoch":4,"request_id":"drop1","site":"bindings.remove","binding":"layer0.activation"}
```

仅改变调度预算，保持 KV 块保留量为零。

```json
{"model":"Qwen3-8B","instance":"0123456789abcdef0123456789abcdef","expected_epoch":5,"request_id":"budget1","site":"scheduler.budget","tokens":128,"reserved_blocks":0}
```

向 rollback 发送以下请求可撤销上一步。

```json
{"model":"Qwen3-8B","instance":"0123456789abcdef0123456789abcdef","expected_epoch":6,"request_id":"undo1","target_request_id":"budget1"}
```

## 持续发布签名制品

独立签名环境的 Ed25519 私钥使用 32 字节原始格式。它不能位于发布目录。公钥也使用 32 字节原始格式，由可信部署方单独传给服务。示例使用已存在的私钥，签名环境要与目标镜像和 Python 版本一致。

```bash
bash native/build.sh 1 alt
python -m vllm_ascend_hotreload.api.release /build/revision-2 --signing-key /secure/release.key \
 --revision 2 --tp 1 --file runner.sample candidates/sampler.py \
 --file layer0.activation candidates/linked --file layer0.mlp candidates/mlp.py \
 --file output.native_gain native/rsi_gain1.so --file output.native_gain native/rsi_gain1_alt.so
```

先部署 approved/ 中的内容寻址文件，最后原子替换 release.json。用管理凭据向 refresh 发送包含 instance 和 revision 的 JSON。签名清单必须仍然批准回滚所需的制品。清单版本只升不降，同版本不能改变内容。服务需要更新时重复 apply，批准新清单本身不会生效到模型。私钥管理、公钥轮换、系统镜像可信启动和分布式制品分发仍由部署环境负责。

## 一致性与异常

- 提交前写意图。验证通过后同一 SQLite 事务落盘回执和恢复记录。连接断开不等于失败。相同实例内用同 ID 同请求体重试，replayed 指历史回执。重新 GET status 确认当前版本。
- 重启后 instance 变化。恢复时仅重建未撤销的已提交变更，重新做准入和精度校验。未提交的意图标为 INTERRUPTED。旧实例号的写请求被拒绝。历史没有自动跨进程重试。
- 每个 HTTP 写入独立提交。回滚历史上限 32，满后拒绝新增。Python 外部实现上限 16，原生包最多 8 个装载尝试。模块保留到进程退出。不要混用旧版控制面。旧版没有恢复检查点的非空数据库拒绝启动，请保留旧目录，使用全新的实例目录。
- 403 为身份或审批问题，401 为未授权，409 表示冲突或验证拒绝，422 为无效请求或容量，429 表示队列已满。503 隔离后停止路由，检查故障和历史。监护进程启动限时 600 秒，单次工作阶段限时 150 秒，退出宽限 35 秒，仅允许一次自动重启。它不提供无缝切流。
- 量化和缓存格式试验不属于标准路径。默认站点列表隐藏 kv.storage，直接申请返回 403。没有模型权重量化接口。