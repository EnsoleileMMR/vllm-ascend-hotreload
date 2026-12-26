# Ascend RSI　热更新与独立测评

**当前版请先读 [V3 评审与复验](V3.md) 和 [HTTP 操作说明](HTTP.md)。** 服务入口为 serve_local.sh，主回归入口为 signed_test.py。运行前准备可信发布清单和固定公钥。RELEASE.md、results.json、cold-results.json 为上一版记录。PROTOCOL.md、REVIEW.md、control.py 和 wire_test.py 对应早期原始 Socket 协议，不能与 HTTP 客户端混用。下文的直接调用均为独立实验用例，禁止绕过签名服务向线上实例写入。

实现面向镜像 aa3c8b28c555 的外置 Python 集成。未修改已安装的 vLLM、vllm-ascend 或模型权重。运行前提是独占同步 LLM、V1 EngineCore 留在调用进程、V2 Runner、Qwen3-8B BF16、950DT、无前缀缓存、无投机、无 LoRA、关闭异步调度和编译。图测试为 FULL_DECODE_ONLY 1/2/4/8。TP1、TP2 的运行记录见证据包。为避免命名冲突，请在独立项目根目录运行，勿把本目录全局注入其他服务。

## 框架如何分工

| 文件 | 用途 |
|---|---|
| product.py | 受控集成入口。create 创建独立实例，open_runtime 封装独占访问 |
| runtime.py | 串行准入、版本校验、事务、数值检查、失败恢复与隔离 |
| worker.py | Worker 扩展、实例绑定、调用计数、ACLGraph 重建和资源快照 |
| artifacts.py | 预置的 Triton/原生探针、独立缓冲区检查和编译包加载 |
| catalog.py | 可信本地 Python 包发布，按内容摘要装入新模块 |
| candidates/ | 示例与反例，仅由可信开发人员审核发布 |
| native/ | Ascend C、C++ 绑定、镜像内构建脚本 |
| budget.py | 物理容量内调度预算和逻辑 KV 块预留 |
| physical.py | 实际 KV 新池分配、跨 rank 切换、重捕和旧视图释放检查 |
| revision.py | 对四个站点的组合制品生成规范版本，判断图内变更 |
| rsi_api/ | 请求协议、HTTP 路由、串行执行、事务审计 |
| suite.py、stress.py、cert.py、dynamic.py | 分别检查端到端正确性、重复更新与竞争、多规格和成本、真实文件发布 |
| lab.py、probe.py、smoke.py | 仅限隔离实验。不要向外部用户开放控制文件、RPC 或 Python callable |
| audit_results.py、test_protocol.py | CPU 离线证据复核及事务故障模拟，只有前者使用实际设备记录 |

### 运行条件

容器内只读挂载 Qwen3-8B 到 /model，驱动与设备按所用机器配置。当前镜像为 dav-3510 编译，换卡勿照搬目标。将代码解压至独立可写目录，执行以下命令。每个目录名必须全新，示例串行运行，设备参数是容器内逻辑编号，先确认逻辑与物理卡映射。不要在生产实例运行反例。不要用 python -O，测试使用 assert。

```bash
bash native/build.sh
python test_protocol.py
bash run.sh session 0 1 product
bash run.sh published 0 1 dynamic
bash run.sh weights 0 1 integrity
bash run.sh eager1 0 1 lab
bash run.sh graphs1 0 1 lab
bash run.sh tp2 0,1 2 lab
python audit_results.py session/cert.jsonl published/dynamic.jsonl weights/integrity.jsonl eager1/{bench,stress}.jsonl graphs1/{bench,stress}.jsonl tp2/{bench,stress}.jsonl
```

run.sh 是便于复跑的整合入口。实际测试使用相同 Python 代码和环境，由外层 shell 分别启动、写入测试触发文件及停止。lab 模式的名字以 eager 开头时启用 Eager。产品接入只注册 worker.AscendExtension。显存、NPU 可见性、网络、用户和包目录权限要由部署方隔离。TP 使用实际可用于 HCCL 的网络，不能仅提供 loopback。原生构建生成共享库及校验和，不跨 CANN、torch_npu 或硬件版本复制二进制。

## 最小接入示例

在 run.sh 相同的环境中运行，不要把原始 llm 对象分发给其他线程。新文件可在初始化后由同一可信管理员写入，所有 Worker 必须看到同一只受管理员控制的目录。

```python
from product import open_runtime
from catalog import publish
from budget import Budget

if __name__ == "__main__":
    engine = open_runtime(tp=1)
    version = engine.version
    key = publish("L1", "candidates/fused.py")
    version = engine.update(expected=version, spec=("L1", key))
    print(engine.status())
    print(engine.generate(["解释 KV Cache。"], use_tqdm=False))
    version = engine.undo(expected=version)
    version = engine.update(expected=version, active_limit=2)
    version = engine.undo(expected=version)
    budget = Budget(engine)
    bv = budget.change(expected=0, tokens=128, reserved=64)
    budget.change(expected=bv, undo=True)
```

- L0 文件按 candidates/sampler.py 编写，作用域为当前 Runner 实例的 sample。L2 文件按 candidates/mlp.py 编写，替换第一层 MLP。L1 文件按 candidates/fused.py 编写，替换第一层激活。invoke(previous, ...) 接收原绑定方法。只接受单文件、自包含的可信实现，禁止改动模型、权重、全局注册表、通信顺序或共享状态。
- 相同摘要按不可变版本复用。更新自包含的 Triton 辅助函数时，调用者、JIT 与 AutoTuner 在新模块内一起创建。prepare 先做形状校验和试运行。没有遍历其他已导入模块来清空全局编译缓存。跨文件的外部 helper 不在依赖范围。已装入模块有进程级上限，成功装入的外部实现最多 16 个，超限需换实例。进程退出前保留模块和本地临时源码，避免在回放时卸载代码。坏文件执行过的 Python 副作用无法自动撤销。
- 预置 spec=("L0",1)、("L1",1)、("L2",1)、("L3",1) 分别是采样前、模型输出处的等价操作。L3 在 native/ 下加载固定 ABI 的 Ascend C 投影样例，输入在包装层转为连续 float32，结果转回 BF16。只支持 4096 列、1 到 2048 行，不能拿它直接运行任意原生库。测试包还提供 0 和 2 倍系数用于反例及边界检查。普通控制器拒绝非等价的预置系数。
- HTTP 层使用组合版本，每个站点有一个生效实现。使用 bindings.remove 可单独移除。底层旧式单项 spec 仅供独立测试，直接调用会覆盖整个版本。禁止混用管理入口。HTTP 对代码、准入、逻辑预算、物理池维护一条历史。多个 HTTP 调用各自提交，不具备跨请求原子性。
- L4 的 active_limit 改实际准入上限，保留原有模型槽位。tokens 修改每轮调度上限。reserved 借用闲置块并暂不归还，撤销归还，限制在空闲块的一半以内且为原最大并发预留空间。逻辑预算不改变物理张量。物理重分配走独立的 kv.resize 路径，dtype 固定。

## 更新协议与安全边界

```text
单一入口锁 → 确认无在途任务 → 基线请求和资源检查
  → 全 rank prepare 与摘要核对 → 全 rank install
  → 必要时释放旧图、换池并重建 → 核对原始规格
  → 短请求试跑、调用命中、完整词表分数与输出校验
  → 所有 rank 提交并发布版本 → 释放锁
       失败 → 旧绑定、旧上限、按需重建旧版本图、复测
       通信结果不确定或恢复失败 → 隔离并要求外部重启
```

- Worker 建图复用该镜像 vllm_ascend.worker.sentinel.graph_recovery 中的内部函数和 AclGraphSleepWakeupManager。上游内部方法有版本风险。无需重建时保留图。需要重建时会销毁旧图，未实现同时保留两套图。
- 正常生成与更新共用一把锁，普通生成也互相串行。锁等待超时发生在变更前。非流式、单进程协调者、一个 EngineCore。上游服务和其他绕开包装器的调用不受保护。通信超时会尝试隔离，但单进程设备调用或卡死的集合通信可能不返回，须由外部进程级 watchdog 终止并替换实例。没有跨进程协调者崩溃后继续提交的承诺。
- Python 文件和原生库具有宿主进程权限。校验和仅检查内容身份，不能证明作者身份或实现安全。按本地可信代码部署，不开放互联网 API。任意用户提交代码、模块里主动修改其他对象或设备越界均不属于可恢复事务。独立进程验证后再上线。
- V2 控制器对已启用的 1、2、4、8 图规格分别用固定输入逐步比较全部词表分数的 FP32 字节摘要、top-3 和选中 token。非常严格，在非确定性环境可能误拒。并不能证明所有输入上数值等价。全词表参考和复制会增加更新时间，稳态生成不做该复制。
- 异常时检查 Quarantined 和 Runtime.state，隔离实例不得绕过包装器继续服务。Rejected 表示拒绝更新，需检查原因和最近 trace。进程内历史及日志有界，外部持久审计需要另接。

