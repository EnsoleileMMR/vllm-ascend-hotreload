"""A single managed publication held by the controller while a local client measures."""
import asyncio
import json
import os
import sys
import uuid
from pathlib import Path

from .planner import digest


async def measure(command, context, *, timeout=600):
    # argv and the evaluator stay on the CLI side. No remote command execution.
    env = {**os.environ, "HR_CONTEXT": json.dumps(context)}
    if os.name == "posix" and hasattr(os, "WNOWAIT"):
        try:
            proc = await asyncio.create_subprocess_exec(
                sys.executable, "-I", "-S", str(Path(__file__).with_name("_foreground.py")),
                str(timeout), *command, env=env, start_new_session=True,
                stdin=asyncio.subprocess.PIPE, stdout=asyncio.subprocess.PIPE)
        except OSError:
            return {"error": "spawn_failed"}
        try:
            raw = await proc.stdout.readline()
            if await proc.wait() or not raw:
                return {"error": "supervisor_failed"}
            return json.loads(raw)
        finally:
            proc.stdin.close()
            await proc.wait()
    try:
        proc = await asyncio.create_subprocess_exec(
            *command, env=env, stdout=sys.stderr)
    except OSError:
        return {"error": "spawn_failed"}
    try:
        return {"exit_code": await asyncio.wait_for(proc.wait(), timeout)}
    except asyncio.TimeoutError:
        return {"error": "timeout"}
    finally:
        if proc.returncode is None:
            try:
                proc.kill()
            except ProcessLookupError:
                pass
            await proc.wait()


async def run(control, msg, decision):
    """Called under the deployment writer lock. HTTP inference remains open."""
    rid = msg["request_id"]
    key = digest(msg)
    apply_id, undo_id = uuid.uuid4().hex, uuid.uuid4().hex
    apply = {k: v for k, v in msg.items() if k not in ("keep_on_success", "command_digest")}
    apply.update(action="apply", request_id=apply_id)
    info = {"publication": apply_id, "command_digest": msg["command_digest"],
            "planned_rollback": undo_id, "phase": "publishing"}
    pending = {"request_id": rid, "code": "IN_PROGRESS", "evaluation": info}
    control.records.save(rid, key, pending)
    control.evaluating = rid
    try:
        try:
            result = await control._dispatch(apply)
        except Exception as exc:
            control.records.save(rid, key, {**pending, "code": "RECOVERY_REQUIRED" if control.uncertain
                                          else getattr(exc, "code", "EVALUATION_FAILED"), "reason": str(exc)})
            raise
        result = {**result, "request_id": rid, "evaluation": info}
        if result["code"] == "NOOP":
            info["phase"] = "skipped"
            info["skipped"] = "no_change"
        if result["code"] == "COMMITTED":
            revision = result["revision"]
            info["candidate_revision"] = revision
            info.update(phase="measuring", base_revision=result["base_revision"])
            keep = False
            try:
                control.records.save(rid, key, pending)
                answer = await decision({"code": "CANDIDATE_ACTIVE", "request_id": rid,
                                         "session": control.folder.name, "revision": revision})
                if type(answer) is dict and type(answer.get("exit_code")) is int:
                    info["exit_code"] = answer["exit_code"]
                    keep = msg["keep_on_success"] and answer["exit_code"] == 0
                else:
                    info["error"] = (answer.get("error") if type(answer) is dict and
                                     answer.get("error") in ("timeout", "spawn_failed", "supervisor_failed")
                                     else "invalid_reply")
            except Exception:
                info["error"] = "decision_unavailable"
            finally:
                if keep:
                    info["phase"] = "kept"
                else:
                    info["rollback"] = undo_id
                    try:
                        undo = await control._dispatch(dict(action="rollback", request_id=undo_id,
                            expected_revision=revision, to=result["base_revision"], on_busy="drain",
                            max_level=msg.get("max_level", "L4")), publication_id=apply_id)
                    except Exception as exc:
                        undo = {"code": getattr(exc, "code", "RECOVERY_REQUIRED"), "reason": str(exc)}
                    info["rollback_code"] = undo["code"]
                    result["baseline_restored"] = undo["code"] == "ROLLED_BACK"
                    if result["baseline_restored"]:
                        evidence = undo.get("evidence") or {}
                        engine = evidence.get("engine") or evidence
                        replay = (engine.get("after") or {}).get("replay")
                        if replay and any(replay):
                            info["rollback_replay"] = replay
                    info["phase"] = "restored" if result["baseline_restored"] else "unconfirmed"
                    result["revision"] = undo.get("revision")
                    if not result["baseline_restored"]:
                        result["code"] = "RECOVERY_REQUIRED"
                        result["reason"] = undo.get("reason", "rollback not confirmed, inspect deployment")
                    elif info.get("exit_code") == 0:
                        result["code"] = "EVALUATED_RESTORED"
                    else:
                        result["code"] = "EVALUATION_FAILED"
        control.records.save(rid, key, result)
        return result
    finally:
        control.evaluating = None
