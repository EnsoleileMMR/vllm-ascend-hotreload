# RSI/1｜本地更新协议

适用：同步、独占的 Qwen3-8B 开发实例。先在镜像内按 README.md 构建原生库，确保所有 Worker 能读取同一份可信制品。测试入口 bash run.sh wire 1 1 wire_test 创建一个专用进程并自测，参数 1 为容器逻辑卡号。测试不常驻。无需修改上游仓库或对公网暴露管理 API。

## 接入

引擎所有者在自己的执行线程创建 Runtime，控制器不跨进程传递 Python 对象。通过本地 Unix 域套接字传输一行 UTF-8 JSON，每个连接一次请求和一次响应，含换行最多 4096 字节。目录 0700、套接字 0600，调用者为同一系统账号。部署到私有目录，切勿开放给任意代码提交者。服务没有内置用户身份系统，摘要校验不能代替签名或代码审查。

```python
from product import open_runtime
from catalog import publish
from control import Control, server

if __name__ == "__main__":
    rt = open_runtime(tp=1)
    key = publish("L1", "candidates/fused.py")  # 仅发布可信文件
    print(key, flush=True)
    ctl = Control(rt, {("layer0.activation", key)})
    with server(ctl, "/lab/admin/rsi.sock") as sock:
        sock.serve_forever()
```

示例仅运行管理面。若还要同时提供推理，须由引擎所有者协调请求和管理命令，所有业务调用走 rt.generate。管理线程须正确绑定 NPU，切勿直接调用底层 LLM 或公开 Worker RPC。当前没有接管 vllm serve 的 SSE 路径。原生包只支持已构建的 rsi_gain1.so，部署者需预先核验二进制，加入 (站点名, 文件 SHA-256) 白名单。Python 版本用 publish 返回值，摘要输入为等级字节串与单文件内容。包上限、只支持单槽等约束见 README.md。

## 在线消息

先查询引擎实例与当前版本。STATUS 是控制器快照，不是所有卡都健康的证明。服务重启会重新生成 instance，防止旧消息发到新实例。使用 python client.py /lab/admin/rsi.sock < request.json 发送。将下例中的实例和摘要换为实际值。

```json
{"api":"rsi/1","op":"status"}
```

```json
{"api":"rsi/1","op":"apply","id":"act-01","instance":"<status.instance>","expected_epoch":0,"site":"layer0.activation","sha256":"<publish返回的64位十六进制摘要>","wait_ms":5000}
```

```json
{"api":"rsi/1","op":"undo","id":"undo-01","instance":"<status.instance>","expected_epoch":1,"wait_ms":5000}
```

|site|实际影响范围|有已捕获图时|
|---|---|---|
|runner.sample|L0，当前 Runner 的图外采样|从基线进入时无需重捕获|
|layer0.activation|L1，第一层激活方法，单文件 Triton|叠加 L2|
|layer0.mlp|L2，第一层 MLP 的 Python forward|重捕获整组|
|output.native_gain|L3，固定 ABI 的原生输出投影|叠加 L2|

切换时同时考虑新旧站点，撤销图内实现也会重建。等级由站点表决定，不接受自报等级、路径、源码或 skip_graph。无法通过此协议替换未注册的方法。功能仅面向保持数值一致的优化。参数签名预绑定不保证任意控制流、通信顺序或内存安全。

## 重试与错误

- COMMITTED 表示当次提交完成，epoch 单调递增，undo 也产生新 epoch。相同 id 和相同内容在最近 1024 条已缓存回执内返回历史结果，replayed=true 不代表当前状态仍等于该回执。重复 id 改内容返回 ID_CONFLICT。超过窗口或实例重启后没有永久去重。
- STALE 表示预期版本过期。INSTANCE_MISMATCH 表示引擎实例已更换。两者都要重新查询并人工或按策略确认变更意图，不能无条件改 epoch 重发。
- INVALID_MESSAGE、NOT_APPROVED 表示消息无效或制品未授权。BUSY 表示未取到准入锁，可保持同一请求重试。wait_ms 只约束准入锁等待，0 到 30000 毫秒，不是更新总耗时。管理端串行处理，状态查询也可能排队。
- REJECTED 表示未提交。查看 rt.trace 的阶段与拒绝原因。QUARANTINED 表示不允许继续生成，需要外部监督进程重启。客户端连接超时不代表失败，先以原 id 和原消息核对回执，禁止直接换 id 重放。
- 内部 RPC 按 prepare → install → rebuild → canary → commit 执行。失败后 abort 并复验，通信结果不确定时隔离。外部 id 是客户端重试键，内部 tx 是本次协调事务号。无持久事务日志、无自动跨进程崩溃恢复。
