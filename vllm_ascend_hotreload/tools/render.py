"""Optional Chinese summaries of a single V3 reply. No I/O, inference or acceptance policy."""
from ..contracts.wire import valid_id
from .log_semantics import _METRICS, _text, describe, result_code, semantic

_EVENTS = {"COMMITTED": "新版已发布", "CANDIDATE_INSTALLED": "候选版本已安装，尚未发布",
           "ROLLED_BACK": "已回滚", "CHECKPOINT_RESTORED": "已恢复到指定检查点",
           "ABORTED": "已放弃候选版本，恢复到本次修改前的版本",
           "LEASE_EXPIRED": "试用超时，已恢复到本次修改前的版本",
           "RESTORED_AFTER_ERROR": "操作失败，已恢复到操作前的版本"}
_ERRORS = {"NO_LOG": "没有找到日志", "UNKNOWN_REQUEST": "找不到这次请求", "WRONG_OPERATION": "操作类型不符",
           "EVIDENCE_MISMATCH": "测试记录与这次操作不匹配", "INVALID_RECEIPT": "回执无效",
           "AMBIGUOUS_SESSION": "存在多个会话，请指定会话", "NO_TERMINAL_RECEIPT": "找不到超时恢复记录",
           "LOG_UNAVAILABLE": "无法读取日志", "INVALID_INPUT": "输入无效", "INVALID_LOG": "日志校验失败",
           "INCOMPLETE_LOG": "日志没有写完整"}


def _say(items, limit=4):
    clauses = list(dict.fromkeys(s for s in items if s))
    if not clauses:
        return ""
    extra = f"另有 {len(clauses)-limit} 项，详见原始日志。" if len(clauses) > limit else ""
    return "。".join(clauses[:limit]) + "。" + extra


def _event(op, rb):
    code = op.get("code")
    if op.get("isolated") or code == "QUARANTINED":
        return "服务已隔离，操作结果尚未确认", False
    allowed = {"RELEASED": {"COMMITTED", "ROLLED_BACK", "CHECKPOINT_RESTORED", "RESTORED_AFTER_ERROR"},
               "RECOVERY_RECEIPT": {"ABORTED", "LEASE_EXPIRED", "RESTORED_AFTER_ERROR"},
               "INSTALLED": {"CANDIDATE_INSTALLED"}}
    if (code not in allowed.get(op.get("state"), ()) or op.get("missing")
            or op.get("cleanup_confirmed") is False
            or (rb is not None and rb.get("restoration") != "CONFIRMED")
            or (code == "ROLLED_BACK" and rb is None)):
        return ("恢复未确认，不能据此判断服务已恢复正常" if rb is not None else "尚无法确认操作是否生效"), False
    if code == "ROLLED_BACK":
        return "已回滚到" + ("初始版本" if op.get("resident") == "base" else "上一个版本"), True
    return _EVENTS[code], True


def _tokens(v, rows, brief):
    out = v.get("output") or {}
    codes = {r[k] for r in rows for k in ("comparison", "result") if k in r}
    for row in rows:
        if "by_rank" in row:
            codes.update(r.get("result", row.get("result")) for r in row["by_rank"])
            ranks = {r.get("rank") for r in row["by_rank"]}
            if (row.get("truncated") or len(ranks) != len(row["by_rank"])
                    or ranks != set(row.get("ranks", ())) or len(ranks) != row.get("expected_count", len(ranks))):
                codes.add("UNKNOWN")
    if out.get("tokens"):
        codes.add(out["tokens"])
    if not codes:
        return ""
    if codes & {"DIFFERENT", "OUTPUT_MISMATCH"}:
        pos = out.get("first_diff_index")
        return "生成结果不一致" + (f"，首处差异在第 {pos+1} 个 Token" if type(pos) is int else "")
    n = (v.get("cost") or {}).get("generated_tokens")
    if codes == {"MATCH"} and v.get("baseline_id") and not any(a.get("gap_count") for a in rows):
        count = f" {n} 个 " if type(n) is int and n > 0 else " "
        return ("本次" if brief else "测试生成的") + count + "Token 与基线一致"
    if v.get("code") == "BASELINE_RECORDED":
        return "本次输出仅作为后续对照"
    return "没有基线，无法判断输出是否一致" if not v.get("baseline_id") else "尚不能确认输出是否一致"


def _proof(v, brief, rb):
    scope, clean, graph = v.get("scope") or {}, v.get("cleanup") or {}, v.get("graph") or {}
    warnings, facts, other, tokens, details = [], [], [], [], []
    has_execution = False
    if clean.get("confirmed") is False or clean.get("open_windows"):
        warnings.append("尚未确认临时探针已清理")
    if scope.get("complete") is False or graph.get("complete") is False:
        warnings.append("部分检查缺少证据")
    answers = v.get("answers") or []
    # Only collapse a capture/replay pair when provenance explicitly links this subject and scope.
    linked = {(a.get("descriptor"), tuple(a.get("ranks", [])), a.get("object"))
              for a in answers if a.get("check") == "graph.provenance" and a.get("hit") == "HIT"
              and not a.get("gap_count") and not a.get("truncated") and "by_rank" not in a}
    replayed = {(d, ranks, None) for d, ranks, _ in linked}
    direct = {(a.get("object"), a.get("field"), tuple(a.get("ranks", []))): a["actual"] for a in answers
              if a["check"] == "parameters" and a.get("source") == "direct"
              and a.get("result") == "MATCH" and "actual" in a and "by_rank" not in a}
    repeated = set()
    checks = {a["check"] for a in answers}
    multiple = len({a.get("object") for a in answers if a.get("object")}) > 1
    for a in answers:
        check = a["check"]
        if a.get("truncated") or a.get("gap_count"):
            warnings.append("部分记录缺失或被截断")
        if check == "output.tokens":
            tokens.append(a)
            if "by_rank" in a and v.get("baseline_id"):
                phrase, issue = describe(a, brief=brief)
                (warnings if issue else facts).append(phrase)
            continue
        kind = semantic(check)
        if kind == "execution":
            has_execution = True
        obj = a.get("object")
        code = result_code(a)
        if "by_rank" not in a and not a.get("gap_count") and not a.get("truncated"):
            ranks = tuple(a.get("ranks", []))
            key = (a.get("descriptor"), ranks, obj)
            if code == "HIT" and ((check == "graph.capture" and key in linked) or
                                  (check == "graph.replay" and key in replayed)):
                continue
            if check == "parameters" and code in ("MATCH", "OBSERVED"):
                key = (obj, a.get("field"), ranks)
                if (code == "MATCH" and a.get("source") == "capture" and key in direct
                        and "actual" in a and direct[key] == a["actual"]):
                    if not brief:
                        phrase, _ = describe(dict(a, source="direct"))
                        repeated.add((_text(obj.split(".")[-1]) + " " if obj and multiple else "") + phrase)
                    continue
                if a.get("field") in ("grid", "artifact"):
                    details.append(a)
                    continue
        identify = not multiple and (not brief or check == "python.execution") and code == "HIT"
        phrase, issue = describe(a, brief=brief, identify=identify)
        if obj and (multiple or (kind != "coverage" and (issue or "by_rank" in a))):
            phrase = "对于 " + _text(obj if multiple else obj.split(".")[-1]) + "，" + phrase
        if kind == "coverage":
            # Preserve the sequence "entered function, executed zero/some/all changes".
            facts.append(phrase)
        elif issue:
            warnings.append(phrase)
        elif kind == "observation" and check != "output.logits" and "by_rank" not in a:
            other.append(phrase)
        else:
            facts.append(phrase)
    rebuilt = graph.get("rebuilt") or {}
    if rebuilt.get("expected") and "covered" in rebuilt:
        total, covered = _text(rebuilt["expected"]), _text(rebuilt["covered"])
        if not checks.intersection(("graph.replay", "graph.provenance")):
            facts.append("未检查计算图是否实际回放")
        if total == covered:
            facts.append(f"检查覆盖了全部 {total} 张重建的计算图")
        else:
            facts.append(f"重建的 {total} 张计算图中，本次检查覆盖了 {covered} 张")
    if repeated and not brief:
        facts = ["录制计算图和直接调用时，" + p if p in repeated else p for p in facts]
    if details and not facts:
        facts.extend(describe(a, brief=brief)[0] for a in details[:3])
    if "binding" in checks and not has_execution:
        warnings.append("检查了版本绑定，未验证实际执行")
    if not facts:
        facts.extend(other)
    output = _tokens(v, tokens, brief)
    if not (facts or warnings or output):
        warnings.append("没有可用的测试明细")
    if rb and not brief and not checks.intersection(("graph.replay", "graph.provenance")):
        output = _say([output]) + "没有记录恢复后是否回放了计算图"
    return _say(warnings, 4 if brief else 12), _say(facts, 4 if brief else 12), _say([output])


def _history(row, brief):
    op, rb, v = row.get("operation") or {}, row.get("rollback"), row.get("verification") or {}
    if op:
        title, confirmed = _event(op, rb)
    else:
        title = "已记录基线" if v.get("code") == "BASELINE_RECORDED" else "本次只查看测试结果"
        confirmed = False
    if confirmed and not brief and op.get("ranks"):
        title += f"，{len(op['ranks'])} 个计算进程使用的版本一致"
    parts = [title + "。"]
    if confirmed and rb and op.get("code") == "ROLLED_BACK":
        changes = (rb.get("impact") or {}).get("parameter_changes") or []
        observed = {(a["object"], a.get("field")): a["actual"] for a in v.get("answers", [])
                    if a.get("check") == "parameters" and a.get("object") and a.get("source") == "direct"
                    and a.get("result") == "MATCH" and "actual" in a and "by_rank" not in a}
        declarations = []
        for c in changes:
            if not c.get("comparable") or "installed" not in c or "parent" not in c:
                continue
            key = (c.get("object"), c.get("field"))
            if brief and key in observed and observed[key] == c["parent"]:
                continue
            declarations.append(f"配置中的 {_text(c.get('field'))} 从 {_text(c['installed'])} 恢复为 {_text(c['parent'])}")
        parts.append(_say(declarations, 2))
    if v:
        warnings, facts, output = _proof(v, brief, rb)
        parts.append(warnings)
        when = ""
        if row.get("link") == "CANDIDATE" and op.get("code") == "COMMITTED" and confirmed:
            when = "发布前，" if brief else "发布前的测试中，"
        elif rb and confirmed:
            when = "恢复后，" if brief else "恢复后的测试中，"
        elif row.get("link") == "SAME_REVISION" and confirmed:
            when = "发布后的测试中，"
        if facts:
            parts.append(when + facts)
        if output:
            parts.append(output if facts else when + output)
    elif rb is not None:
        parts.append("没有恢复后的推理测试记录。")
        if not brief and (rb.get("checks") or {}).get("graph") == "OBSERVED":
            graph, _ = describe({"check": "recovery.graph", "result": "OBSERVED"})
            parts.append(graph + "，未验证实际回放。")
    elif (op.get("verification") or {}).get("state") == "UNVERIFIED":
        parts.append("未验证实际执行。")
    else:
        parts.append("没有关联测试记录，无法判断修改是否实际执行。")
    if confirmed and not brief:
        if rb and (rb.get("checks") or {}).get("state") == "OBSERVED":
            state, _ = describe({"check": "recovery.state", "result": "OBSERVED"})
            parts.append(state + "。")
        if op.get("gate_open") is True:
            pause = op.get("admission_closed_ns")
            duration = ""
            if type(pause) is int and pause > 0:
                unit = f"{pause/1e9:.2f} 秒" if pause >= 1e9 else f"{pause/1e6:.2f} 毫秒"
                duration = f"暂停接单 {unit}后，"
            parts.append(duration + "服务已恢复接单。")
    return parts


def _number(value):
    if type(value) is int:
        return str(value)
    if value and abs(value) < .01:
        return f"{value:.3g}"
    return f"{value:.2f}".rstrip("0").rstrip(".")


def _metric(metrics, key, brief):
    name, unit, up, down = _METRICS.get(key) or (_text(key), "", "增加", "减少")
    value, before = metrics["trial"][key], (metrics.get("baseline") or {}).get(key)
    suffix = " " + unit if unit and unit != "%" else unit
    if before is None:
        return f"{name}为 {_number(value)}{suffix}"
    delta = (metrics.get("delta_pct") or {}).get(key)
    if delta is None or not before:
        change = "无法计算变化率"
    elif delta == 0:
        change = "没有变化"
    else:
        amount = f"{abs(delta):.2f}%" if abs(delta) >= .01 else "不到 0.01%"
        change = (up if delta > 0 else down) + " " + amount
    if brief and delta is not None and before:
        return name + change
    left, right = _number(before), _number(value)
    if left == right and before != value:
        left, right = str(before), str(value)
    return f"{name}从 {left} 变为 {right}{suffix}，{change}"


def _experiment(row, brief):
    case, metrics = row["case"], row["metrics"]
    mode = case.get("mode", "")
    mode = {"EAGER": "即时执行模式", "FULL_DECODE_ONLY": "解码图模式"}.get(str(mode).upper(), _text(mode))
    scene = []
    if case.get("model") and not brief:
        scene.append(_text(case["model"]))
    if mode:
        scene.append(mode)
    if "concurrency" in case:
        scene.append(_text(case["concurrency"]) + " 路并发")
    if "input_tokens" in case and "output_tokens" in case:
        scene.append(f"每次输入 {_text(case['input_tokens'])} 个 Token、生成 {_text(case['output_tokens'])} 个")
    else:
        scene.append(next((_text(case[k]) for k in ("name", "workload", "dataset", "recipe", "input_digest")
                           if k in case), ""))
    if "warmup" in case and not brief:
        scene.append("预热 " + _text(case["warmup"]) + " 次")
    if "requests" in case:
        scene.append("实测 " + _text(case["requests"]) + " 次")
    if case.get("instrumented") is True:
        scene.append("测量时开启了探针")
    parts = ["，".join(filter(None, scene)) + "。"]
    if (row.get("operation") or {}).get("state") == "UNCONFIRMED" or row.get("restoration") == "UNCONFIRMED":
        parts.insert(0, "无法确认关联操作是否生效。")
    if not metrics.get("baseline"):
        parts.append("未提供性能基线，无法判断性能变化。")
    trial = metrics["trial"]
    keys = [k for k in _METRICS if k in trial] + [k for k in trial if k not in _METRICS]
    if brief:
        parts.append("，".join(_metric(metrics, k, True) for k in keys[:3]) + "。")
    else:
        parts.extend(_metric(metrics, k, False) + "。" for k in keys[:8])
        if len(keys) > 8:
            parts.append(f"另有 {len(keys)-8} 项指标，详见原始日志。")
    samples = []
    for k, label in (("baseline", "基线"), ("trial", "本轮")):
        ref = (row.get("artifacts") or {}).get(k) or {}
        if not brief and "samples" in ref:
            samples.append(label + "有 " + _text(ref["samples"]) + " 条样本")
        if ref.get("failures"):
            samples.append(label + "有 " + _text(ref["failures"]) + " 次请求失败")
    if not brief:
        samples.insert(0, "数据由调用方提供")
        if case.get("tool"):
            samples[0] += "，使用 " + _text(case["tool"]) + " 测量"
    parts.append(_say(["，".join(samples)]))
    if not brief and row.get("change"):
        parts.append("调用方填写的改动说明为「" + _text(row["change"], 120) + "」。")
    return parts


def render_log(result, *, style="human", round_id=None):
    if style not in ("brief", "human") or (round_id is not None and not valid_id(round_id)):
        raise ValueError("expected brief or human and an optional valid round ID")
    if not isinstance(result, dict):
        raise TypeError("expected a V3 result or log")
    brief = style == "brief"
    code = result.get("code")
    if code in ("OBSERVED", "BASELINE_RECORDED"):
        from ..verifier.v3.log import observation
        result = dict(kind="verifier", verification=observation(result), request_id=result.get("request_id"))
    elif code not in ("LOG", "LOG_RECORDED"):
        # A command reply alone does not contain the independent checks of the log reader.
        if result.get("isolated") or code == "QUARANTINED":
            return "服务已隔离，操作结果尚未确认。"
        return _ERRORS.get(code, "仅凭这条应答无法确认操作结果") + "。"
    kind = result.get("kind")
    op, v = result.get("operation") or {}, result.get("verification") or {}
    titles = {"verifier": "热加载" if op else "验证", "rollback": "恢复", "optimization": "性能对照"}
    if kind not in titles:
        raise ValueError("expected a verifier, rollback or optimization log")
    if kind == "rollback" and op.get("code") == "ROLLED_BACK":
        titles[kind] = "回滚"
    impact = (result.get("rollback") or {}).get("impact") or {}
    tx = impact.get("publication_id") or op.get("tx_id") or v.get("tx_id")
    short = _text(tx)[:8] if tx else ""
    prefix = " · ".join(filter(None, (round_id or short, titles[kind])))
    parts = _experiment(result, brief) if kind == "optimization" else _history(result, brief)
    if not brief and round_id and short:
        parts.append("关联编号 " + short)
    return f"【{prefix}】" + ("" if brief else "\n").join(p for p in parts if p)
