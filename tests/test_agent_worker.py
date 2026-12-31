"""Exercise the actual Worker binding and transaction stages without an NPU."""

import asyncio
import sys
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock

import pytest

from tests.test_agent_policy import run
from vllm_ascend_hotreload.live import agent_hook, worker
from vllm_ascend_hotreload.managed import ipc
from vllm_ascend_hotreload.managed.controller import Controller, _validate
from vllm_ascend_hotreload.managed.serve import invocation


class Model:
    def named_modules(self, remove_duplicate):
        return [("", self)]

    def forward(self, x):
        return x + 1


@pytest.fixture
def session(tmp_path, monkeypatch):
    root = tmp_path / "s-test"
    root.mkdir(mode=0o700)
    (root / "hooks").mkdir(mode=0o700)
    monkeypatch.setattr(ipc, "directory", lambda name: tmp_path)
    if sys.platform == "win32":
        monkeypatch.setattr(ipc, "private", lambda path: path)
    monkeypatch.setenv(ipc.MANAGED, str(root))
    monkeypatch.setenv(agent_hook.ENV, str(root))
    return root


def test_inspect():
    result, request = run(["inspect", "--prefix", "model.", "--resources"], reply={"code": "OK"})
    assert result["code"] == "OK"
    assert request.await_args.args == ("dev", "sites")
    selector = request.await_args.kwargs["selector"]
    assert selector == {"prefix": "model.", "after": "", "resources": True}
    assert _validate({"action": "sites", "selector": selector}) is None
    assert _validate({"action": "kv", "selector": selector}) == "INVALID_SELECTOR"


def test_hook_cli(tmp_path, monkeypatch):
    path = tmp_path / "candidate.py"
    argv = ["try", "--worker-hook", str(path), "--site", "model.forward"]
    assert run(argv, "strict")[0]["code"] == "AGENT_POLICY_REQUIRED"
    hook = Mock(return_value={"kind": "python", "site": "model.forward", "variant": "test"})
    monkeypatch.setattr(agent_hook, "stage", hook)
    _, request = run(argv)
    hook.assert_called_once_with("dev", "s1", "model.forward", path)
    fields = request.await_args.kwargs
    assert fields["expected_revision"] == 3 and fields["agent_directed"]
    assert fields["spec"] == hook.return_value and "worktree" not in fields
    with pytest.raises(SystemExit):
        run(argv[:3])


def test_agent_action_no_site_or_planner(session, monkeypatch):
    from vllm_ascend_hotreload.managed import quick

    file = session / "agent.py"
    file.write_text("def run(worker, tools): return worker.rank", encoding="utf8")
    argv = ["reload", "--worker-action", str(file)]
    assert run(argv, "strict")[0]["code"] == "AGENT_POLICY_REQUIRED"
    args = quick.parse([*argv, "--target", "dev", "--request-id", "id"])
    request = AsyncMock(side_effect=[
        {"session": session.name, "revision": 0, "agent_generation": 0, "policy": "agent"},
        {"code": "WORKER_ACTION_RETURNED"},
    ])
    monkeypatch.setattr(quick, "request", request)
    result = asyncio.run(quick.execute(args))
    assert not result["verified"] and not result["managed_transaction"]
    assert request.await_args.args == ("dev", "agent_worker")
    assert not {"site", "worktree", "auto_resolve"} & request.await_args.kwargs.keys()


def test_agent_fence_state_and_receipts(session):
    from tests.test_live_transaction import Transactions

    class ActionTrial(Transactions):
        async def runTest(self):
            c = self.control
            outer = Controller.__new__(Controller)
            outer.folder = session
            outer.policy = "strict"
            outer.fixtures_only = False
            outer.agent_generation = outer.transactions_started = 0
            outer.companion = outer.uncertain = None
            outer.plans = {"old": 1}
            outer.lock = asyncio.Lock()
            records = {}
            outer.records = SimpleNamespace(
                get=records.get,
                save=lambda rid, fp, row: records.update({rid: {"fingerprint": fp, "result": row}}))
            state = {"instance": c.instance, "features": {}, "revision": 0, "code": "READY"}
            outer.discover = AsyncMock(return_value=[("local", state)])

            async def dispatch(path, status, action, body):
                return (await c.handle(action, body))[1]

            outer.request = dispatch

            def message(rid, source):
                file = session / "run.py"
                file.write_text(source, encoding="utf8")
                spec = agent_hook.stage("dev", session.name, agent_hook.ACTION, file)
                return {"action": "agent_worker", "request_id": rid, "session": session.name,
                        "variant": spec["variant"], "expected_revision": 0,
                        "agent_generation": outer.agent_generation}

            change = message("change", """def run(worker, tools):
    if worker.rank == 0:
        tools.state['prior'] = tools.runner.model.forward
        tools.runner.model.forward = lambda: tools.state['prior']() + 5
    tools.graphs.recapture()
    return worker.rank
""")
            assert (await outer.handle(change))["code"] == "AGENT_POLICY_REQUIRED"
            outer.policy = "agent"
            reply = await outer.handle(change)
            assert reply["code"] == "WORKER_ACTION_RETURNED", reply
            assert [r["value"] for r in reply["evidence"]["ranks"]] == [0, 1]
            assert not reply["verified"] and not outer.plans
            assert (await outer.handle(change))["replayed"]
            assert (await outer.handle({**change, "agent_generation": 1}))["replayed"]
            assert self.client.calls["agent_worker"] == 1
            assert (await outer.handle({**change, "request_id": "stale"}))["code"] == "STALE_REVISION"
            for rank in self.client.workers:
                vals = list(rank.model_runner.cudagraph_manager.graphs.values())
                assert vals and all(v.replay()[0].item() == (6 if rank.rank == 0 else 1) for v in vals)
            undo = message("restore", """def run(worker, tools):
    if tools.state.pop('prior', None) is not None:
        del tools.runner.model.forward
    tools.graphs.recapture()
""")
            assert (await outer.handle(undo))["code"] == "WORKER_ACTION_RETURNED"
            self.assert_clean()
            bad = message("fail", "def run(worker, tools): raise ValueError('uncertain action')")
            assert (await outer.handle(bad))["code"] == "RECOVERY_REQUIRED"
            assert not c.gate.open and outer.uncertain == "fail"

    result = ActionTrial().run()
    assert result.wasSuccessful(), str(result.errors + result.failures)[-1800:]


def test_agent_all_frontends(session, monkeypatch):
    from tests.test_engine_group import INFO, ApiMember, EnginePeer, Engines, Gate
    from tests.test_live_transaction import Transactions
    from vllm_ascend_hotreload.managed.frontends import FrontendGroup

    class GroupTrial(Transactions):
        async def runTest(self):
            gates = [Gate(), Gate()]
            engines = Engines(gates)
            members = [ApiMember(engines, gate, f"id-{i}", peer=EnginePeer(engines, INFO))
                       for i, gate in enumerate(gates)]
            group = FrontendGroup([(i, {**INFO, **m.snapshot()}) for i, m in enumerate(members)])

            async def call(path, msg, **kwargs):
                return await members[path].handle(msg["action"], msg["body"])

            monkeypatch.setattr(ipc, "call", call)
            file = session / "all.py"
            file.write_text("def run(worker, tools): return worker.rank", encoding="utf8")
            spec = agent_hook.stage("dev", session.name, agent_hook.ACTION, file)
            controller = SimpleNamespace(records=Mock(), plans={}, transactions_started=0, agent_generation=0)
            result = await Controller._agent_action(controller, group, group.state,
                                                    {"request_id": "group", "variant": spec["variant"]})
            assert result["code"] == "WORKER_ACTION_RETURNED", result
            assert [r["rank"] for r in result["evidence"]["ranks"]] == [0, 1, 2, 3]
            assert not engines.paused and all(g.open for g in gates)

    result = GroupTrial().run()
    assert result.wasSuccessful(), str(result.errors + result.failures)[-1800:]


def test_content_and_site_are_pinned(session, monkeypatch):
    file = session / "edit.py"
    file.write_text("raise RuntimeError('must not run at planning')", encoding="utf8")
    spec = agent_hook.stage("dev", session.name, "model.forward", file)
    variant = spec["variant"]
    agent_hook.load("model.forward", variant)
    with pytest.raises(ValueError, match="changed"):
        agent_hook.load("runner.sample", variant)
    next((session / "hooks").iterdir()).write_bytes(b"pass")
    with pytest.raises(ValueError, match="changed"):
        agent_hook.load("model.forward", variant)
    _, env = invocation(["vllm", "serve", "m"], session, {agent_hook.ENV: str(session)})
    assert agent_hook.ENV not in env
    monkeypatch.delenv(agent_hook.ENV)
    with pytest.raises(ValueError, match="Agent deployment"):
        agent_hook.load("model.forward", variant)


def test_two_rank_graph_trial(session):
    from tests.test_live_transaction import Transactions

    async def trial(case):
        # The CPU runner looks up exact batch sizes and does not pad requests.
        case.create(tuple(range(1, 9)))
        status, inventory = await case.control.handle("sites", {"prefix": "model.", "resources": True})
        assert status == 200 and len(inventory["ranks"]) == 2
        for rank in inventory["ranks"]:
            assert "model.forward" in rank["sites"]
            assert {"memory", "graph", "programs"} <= rank["runtime"].keys()
        file = session / "hook.py"
        file.write_text("def build(worker, owner, original):\n"
                        "    return lambda: original().clone()\n", encoding="utf8")
        spec = agent_hook.stage("dev", session.name, "model.forward", file)
        status, reply = await case.control.handle("trial", case.body(spec=spec))
        assert (status, reply["code"]) == (200, "TRIAL_RESTORED"), str(reply)[:600]
        assert reply["baseline_restored"]
        assert len(reply["after"]["replay"]) == 2
        for rank in reply["after"]["replay"]:
            assert all(rank[str(n)] > 0 for n in range(1, 9))
        case.assert_clean()

    # Run the fixture through unittest so its async cleanup restores every patch.
    class HookTrial(Transactions):
        async def runTest(self):
            await trial(self)

    result = HookTrial().run()
    assert result.wasSuccessful(), result.errors + result.failures


@pytest.mark.parametrize("abort", [True, False])
def test_worker_hook_commit_undo_or_abort(session, monkeypatch, abort):
    model = Model()
    part = worker.Participant.__new__(worker.Participant)
    part.worker = SimpleNamespace(rank=2)
    part.runner = SimpleNamespace(get_model=lambda: model)
    part.sites = worker.discover(part.runner)
    part.graphs = SimpleNamespace(plan=False, inventory=SimpleNamespace(pieces=(), require_known_scope=lambda: None))
    part.compiled = False
    part._init_code()
    part.programs = None
    part.status = part._code_status
    monkeypatch.setitem(sys.modules, "torch", SimpleNamespace())
    file = session / "edit.py"
    file.write_text("def build(worker, owner, original):\n"
                    "    return lambda x: original(x) + worker.rank\n", encoding="utf8")
    spec = agent_hook.stage("dev", session.name, "model.forward", file)
    file.write_text("raise RuntimeError", encoding="utf8")
    data = {"tx": "a", "epoch": 0, "undo": False, "spec": spec}
    part.transition("prepare", data)
    assert model.forward(1) == 2
    part.transition("install", data)
    saved = model.forward
    assert saved(1) == 4
    assert part.transition("rebuild", data)["active"]["stats"]["current"]
    if abort:
        part.transition("abort", data)
    else:
        with pytest.raises(RuntimeError, match="verification probes must be removed"):
            part.transition("commit", data)
        part.transition("seal", data)
        part.transition("commit", data)
        next((session / "hooks").iterdir()).unlink()
        for action in ("prepare", "install", "rebuild", "commit"):
            part.transition(action, {"tx": "b", "epoch": 1, "undo": True, "spec": spec})
    assert model.forward(1) == saved(1) == 2
    assert part.stage == "clean" and part.active is None
