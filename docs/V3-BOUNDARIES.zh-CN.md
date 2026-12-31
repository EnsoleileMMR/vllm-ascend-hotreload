# V3 取证、回退与运行时的源码边界

面向 `dev/v0.2-test`。调用方式见 [V3 命令](agent-tools-v3.zh-CN.md) 和 [八类取证](verifier-selectors-v3.zh-CN.md)。下面的路径均相对 `vllm_ascend_hotreload/`。

## 从哪里修改

| 需求 | 实现位置 | 约束 |
| --- | --- | --- |
| 新增 Verifier SDK 参数 | `verifier/client.py`、`verifier/v3/selection.py` | CLI 与 SDK 共用选择语法。单次调用只发送一条命令 |
| 新增证据或比较维度 | `verifier/v3/evidence.py`、`numeric.py`、`views.py`、`answers.py` | 区分测不到、未命中、实际不一致和证据完整 |
| 图捕获与回放归因 | `verifier/v3/graph_view.py` | 按请求、对象、Rank、描述符、代次和程序身份对齐。回放不能证明本次直接发射 |
| 决定一次显式观测需要打开哪些窗口 | `verifier/v3/window.py` | 只生成观测选项和投影，不持有 Worker、候选或驱动器 |
| 查看和比较已存证据 | `verifier/reports.py`、`verifier/v3/{reports,recorded,pairing,field_diff}.py` | 只读封存值。报告过期不会消耗回退点 |
| 修改单级回退、预检或恢复证明 | `rollback/{point,checks,history,evidence,receipts}.py` | 校验直接父版、提交回执、资源及恢复身份。预检不消耗回退点 |
| 修改回退命令或稳定检查点 | `rollback/client.py`、`rollback/store.py` | 命名检查点独立持久化。源码和环境采集、在线恢复或冷启动由 `atomic/{sources,checkpoints,startup}.py` 对接 |
| 新增物理观测能力 | `live/observation.py`、`live/*_window.py`、`atomic/{participant,numeric}.py` | 保证限定范围、窗口归属、清理和异常隔离，常规推理不调用取证器 |
| 调整提交或放行 | `atomic/{control,service,transaction}.py`、`live/definition_history.py` | 事务持有锁、租约、关闸和 RPC，处理幂等、持久化、物理资源释放与隔离 |

## 依赖方向

```text
tools/client.py          -> verifier/client.py       -> verifier/v3/selection.py
                         -> rollback/client.py
atomic/observe.py        -> verifier/v3/window.py     -> evidence, graph_view, views
                         -> live/observation.py       -> Worker RPC, bounded inference
atomic/readonly.py       -> verifier/v3/recorded.py
                         -> rollback/receipts.py
atomic/transaction.py    -> rollback/point.py, checks.py, evidence.py
live/definition_history  -> rollback/history.py
atomic/checkpoints.py    -> rollback/store.py
```

两个核心共享 `contracts/` 中的值类型和编码。管理帧 `wire.encode` 包含结尾换行，证据存档 `identity.encode` 不含换行。两套历史摘要的输入必须保持原样。不要用一类摘要替换另一类。

`verifier/v3` 和回滚核心可以分别在没有 vLLM、torch、NPU 和服务的解释器里导入。二者不相互导入，也不导入 Diff、Resolver、Executor 或管理控制器。公共 Python 入口仍是 `from vllm_ascend_hotreload.tools import Verifier, Rollback`。原有 `atomic` 视图模块和存储模块保留兼容导出。

**边界有明确范围。** 在线取证和实际回退仍需要运行时。旧 V2 的 `rollback/__init__.py` 按需接入旧服务，`live/rollback_io.py` 负责读取受保护的 LIGHT 证据。旧版 `verifier/{tools,active,light}.py`、离线验收和 dev 原有的 strict/agent 试跑各保留自己的执行语义。导入 V3 服务与观测入口不再加载这三套旧的取证驱动。源码拆分不提供单独安装两个插件的能力。

## 三个关键操作

1. **不调用 Verifier**。V3 可从 `diff → resolve → apply` 直接 `commit` 或 `abort`。安装依赖、资源预算、必要的图重捕和多 Rank 一致性仍须满足。没有推理证据时保留 `UNVERIFIED` 语义。
2. **显式取证**。Agent 选择 `binding / execution / parameters / graph / output / performance / resources / recovery`。静态绑定查询不发推理。需要观察重捕时先显式 `arm`。组合请求共享探针窗口和推理。返回 `complete=true` 仍可能有 `OUTPUT_MISMATCH`，工具不会据此主动补测、提交或回滚。只读回执不能证明此刻图仍能回放。
3. **回退或恢复**。`abort` 放弃当前候选，保留既有退路。发布时 `point.stage` 只产生提案，控制端确认证据并持久化决议后才更新可用恢复点。显式回退从已保存的恢复点构造逆操作，重验身份后消耗直接父版。过期请求返回 `STALE_PARENT`，退路耗尽返回 `NO_HISTORY`。受管数据、绑定、图、清理或放行存在不确定性时由事务层隔离。若还要证明输出，Agent 另行发起取证。稳定检查点只有显式创建、更新或释放才改变。

## 回归入口

```bash
python -B -m unittest tests.test_v3_boundaries tests.test_atomic_v3 tests.test_requested_v3
python -B -m unittest discover -v
```

边界测试同时检查函数内部导入和干净子进程导入，覆盖旧路径兼容、SDK 单次调用、回执错配、回退权消耗、缺失 Rank、图预算和仍被引用的程序。新增选择器请同步覆盖未命中、缺证和正常观测。修改物理收尾时还须在对应执行模式复查实际恢复。
