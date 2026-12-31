"""Opt-in text views of historical facts. No log lookup, writes or live queries."""
from ..contracts.wire import valid_id

_EVENTS = {"COMMITTED": "已发布", "CANDIDATE_INSTALLED": "候选已安装，未发布",
           "ROLLED_BACK": "已回滚", "CHECKPOINT_RESTORED": "检查点已恢复",
           "ABORTED": "已放弃候选", "LEASE_EXPIRED": "租约超时已恢复",
           "RESTORED_AFTER_ERROR": "操作失败，已恢复原版"}
_ERRORS = {"NO_LOG": "无记录", "UNKNOWN_REQUEST": "找不到请求", "WRONG_OPERATION": "操作类型不符",
           "EVIDENCE_MISMATCH": "证据不属于该操作", "INVALID_RECEIPT": "回执无效",
           "AMBIGUOUS_SESSION": "请指定会话", "NO_TERMINAL_RECEIPT": "无超时恢复回执",
           "LOG_UNAVAILABLE": "无法读取日志", "INVALID_INPUT": "输入无效"}
_HITS = {"triton.launch": "主机发射", "python.execution": "Python 入口",
         "graph.capture": "捕图", "graph.replay": "回放", "graph.provenance": "捕获并回放"}
_STATUS = {"MATCH": "一致", "OBSERVED": "已观测", "HIT": "命中", "NOT_HIT": "未命中",
           "PARTIAL_HIT": "部分命中", "NOT_APPLICABLE": "不适用", "UNKNOWN": "未知",
           "NOT_OBSERVED": "未观测", "NOT_INSTALLED": "未安装", "NOT_RECORDED": "无记录",
           "PARAMETER_MISMATCH": "参数不符", "DIFFERENT": "不一致", "GRAPH_MISMATCH": "图不符",
           "OUTPUT_MISMATCH": "不一致", "NOT_COMPARABLE": "不可比"}
_METRICS = {"output_tok_s": "输出吞吐(tok/s)", "ttft_ms": "TTFT(ms)", "tpot_ms": "TPOT(ms)",
            "qps": "QPS", "e2e_p95_ms": "端到端 P95(ms)", "e2e_ms": "端到端(ms)"}


def _text(value, limit=48):
    # Never let caller-provided labels, decisions or source names create extra log lines.
    if type(value) not in (str, int, float, bool):
        return "?"
    s = str(value)
    return "".join(c if c.isprintable() else " " for c in s[:limit]) + ("…" if len(s) > limit else "")


def _join(parts, limit=6):
    unique = list(dict.fromkeys(p for p in parts if p))
    if len(unique) > limit:
        return "，".join(unique[:limit]) + f"（另 {len(unique)-limit} 项见 JSON）"
    return "，".join(unique)


def _event(op, rb):
    code = op.get("code")
    if op.get("isolated") or code == "QUARANTINED":
        return "已隔离，结果未确认"
    if not op:
        return ""
    allowed = {"RELEASED": {"COMMITTED", "ROLLED_BACK", "CHECKPOINT_RESTORED", "RESTORED_AFTER_ERROR"},
               "RECOVERY_RECEIPT": {"ABORTED", "LEASE_EXPIRED", "RESTORED_AFTER_ERROR"},
               "INSTALLED": {"CANDIDATE_INSTALLED"}}
    if (code not in allowed.get(op.get("state"), ()) or op.get("missing")
            or (rb is not None and rb.get("restoration") != "CONFIRMED")):
        return "恢复未确认" if rb is not None else "操作未确认"
    version = _text(op.get("resident"))[:8]
    return _EVENTS.get(code, "操作未确认") + " " + version


def _tokens(v, rows):
    out = v.get("output") or {}
    codes = {r[k] for r in rows for k in ("comparison", "result") if k in r}
    if out.get("tokens"):
        codes.add(out["tokens"])
    if not codes:
        return ""
    if codes & {"DIFFERENT", "OUTPUT_MISMATCH"}:
        pos = out.get("first_diff_index")
        return "Token 不一致" + (f"（首差下标 {pos}）" if type(pos) is int else "")
    n = (v.get("cost") or {}).get("generated_tokens")
    label = f"{n} Token" if type(n) is int and n > 0 else "Token"
    if codes == {"MATCH"} and v.get("baseline_id") and not any(a.get("gap_count") for a in rows):
        return label + " 与基线一致"
    return label + (" 无基线对比" if not v.get("baseline_id") else " 对比未确认")


def _hit(a, code):
    name = _HITS[a["check"]]
    if a.get("descriptor") is not None:
        name = "图规格 " + _text(a["descriptor"]) + " " + name
    count = ""
    if "hits" in a and "expected_count" in a:
        count = f" {_text(a['hits'])}/{_text(a['expected_count'])} Rank"
    elif "rank" in a:
        count = f" Rank {_text(a['rank'])}"
    if code != "HIT" or not count:
        name += _STATUS.get(code, _text(code))
    return name + count


def _parameter(a, code):
    field = _text(a.get("field"))
    source = {"capture": "捕图 ", "direct": "实测 "}.get(a.get("source"), "")
    label = source + field
    if field == "artifact" and "actual" in a:
        label = source + "编译产物 " + _text(a["actual"])[:8]
    elif not field.startswith("arg.") and "actual" in a:
        actual = a["actual"]
        if field == "grid" and type(actual) in (list, tuple):
            actual = "×".join(_text(x) for x in actual[:3])
        label += "=" + _text(actual)
    elif code in ("MATCH", "OBSERVED"):
        label += " " + _STATUS[code]
    if code not in ("MATCH", "OBSERVED"):
        label += " " + _STATUS.get(code, _text(code))
        if "reference" in a and not field.startswith("arg."):
            label += "（参考 " + _text(a["reference"]) + "）"
    return label


def _proof(v, brief):
    scope, clean = v.get("scope") or {}, v.get("cleanup") or {}
    graph = v.get("graph") or {}
    warnings, hits, params, other, tokens, objects = [], [], [], [], [], []
    details = []
    if scope.get("complete") is False or graph.get("complete") is False:
        warnings.append("所选证据不全")
    if clean.get("confirmed") is False or clean.get("open_windows"):
        warnings.append("清理未确认")
    answers = v.get("answers") or []
    # Suppress redundant success details only for the same descriptor and Rank set.
    linked = {(a.get("descriptor"), tuple(a.get("ranks", [])), a.get("object"))
              for a in answers if a.get("check") == "graph.provenance" and a.get("hit") == "HIT"}
    replayed = {(d, ranks, None) for d, ranks, _ in linked}
    direct = {(a.get("object"), a.get("field"), tuple(a.get("ranks", []))): a["actual"] for a in answers
              if a["check"] == "parameters" and a.get("source") == "direct"
              and a.get("result") == "MATCH" and "actual" in a}
    for a in answers:
        check = a["check"]
        code = a.get("hit") or a.get("result") or a.get("comparison")
        if a.get("comparison") in ("DIFFERENT", "NOT_COMPARABLE") and code != "PARAMETER_MISMATCH":
            code = a["comparison"]
        obj = _text(a["object"].split(".")[-1]) if a.get("object") else ""
        if obj:
            objects.append(obj)
        if a.get("truncated") or a.get("gap_count"):
            warnings.append("明细截断或缺证")
        if check == "output.tokens":
            tokens.append(a)
            continue
        issue = code not in ("MATCH", "HIT", "OBSERVED", "NOT_APPLICABLE")
        ranks = tuple(a.get("ranks", []))
        where = obj + " " if issue and obj else ""
        if check in _HITS:
            key = (a.get("descriptor"), ranks, a.get("object"))
            if code == "HIT" and ((check == "graph.capture" and key in linked) or
                                  (check == "graph.replay" and key in replayed)):
                continue
            (warnings if issue else hits).append(where + _hit(a, code))
        elif check == "parameters":
            key = (a.get("object"), a.get("field"), ranks)
            if (brief and code == "MATCH" and a.get("source") == "capture"
                    and key in direct and "actual" in a and direct[key] == a["actual"]):
                continue
            if brief and not issue and a.get("field") in ("grid", "artifact"):
                details.append(a)
            else:
                (warnings if issue else params).append(where + _parameter(a, code))
        elif check == "python.coverage" and "hit_points" in a and not issue:
            other.append(f"修改点命中 {_text(a['hit_points'])}/{_text(a.get('mapped'))}")
        elif check == "graph.route" and "route" in a and not issue:
            other.append("图路由 " + _text(a["route"]))
        elif check in ("performance.wave", "timing") and not issue and type((v.get("wave") or {}).get("wave_ns")) is int:
            other.append(f"请求耗时 {v['wave']['wave_ns']/1e6:.1f} ms")
        else:
            name = {"binding": "绑定", "output.logits": "Logits", "graph.route": "图路由",
                    "performance.wave": "请求耗时", "resources": "资源"}.get(check, _text(check))
            (warnings if issue else other).append(name + _STATUS.get(code, _text(code)))
    rebuilt = graph.get("rebuilt") or {}
    if rebuilt.get("expected"):
        hits.append(f"覆盖重建图 {_text(rebuilt.get('covered'))}/{_text(rebuilt['expected'])}")
    output = _tokens(v, tokens)
    if details and not params:
        params.extend(_parameter(a, a.get("result")) for a in details[:3])
    if not hits and not warnings and not params and not output and not other:
        other.append("无观测明细")
    if not any(a.get("check") in _HITS for a in answers) and any(a.get("check") == "binding" for a in answers):
        other.append("未查执行")
    if brief:
        return [_join(warnings, 3), _join(hits, 4), _join(params, 3), output,
                "" if hits or params else _join(other, 2)]
    cost = v.get("cost") or {}
    info = []
    if "requests" in cost:
        info.append(_text(cost["requests"]) + " 次请求")
    if type(cost.get("elapsed_ns")) is int:
        info.append(f"取证耗时 {cost['elapsed_ns']/1e6:.1f} ms")
    if "expected" in scope:
        info.append(f"所选证据 {_text(scope.get('measured'))}/{_text(scope['expected'])}")
    if clean.get("confirmed") is True and not clean.get("open_windows"):
        info.append("探针清理已确认")
    return [_join(warnings), _join(objects, 3), _join(hits), _join(params, 8), _join([output, *other]), _join(info)]


def _history(row, brief):
    op, rb, v = row.get("operation") or {}, row.get("rollback"), row.get("verification") or {}
    title = _event(op, rb) or ("基线已记录" if v.get("code") == "BASELINE_RECORDED" else "独立观测")
    parts = [title]
    if op and not brief:
        info = [_text(op.get("code"))]
        if op.get("state") in ("RELEASED", "RECOVERY_RECEIPT", "INSTALLED") and op.get("ranks"):
            info.append(f"{len(op['ranks'])} 个 Rank 绑定一致")
        if op.get("missing"):
            info.append("未确认 " + _join(_text(k) for k in op["missing"]))
        if op.get("cleanup_confirmed") is True:
            info.append("清理已确认")
        if op.get("gate_open") is True and not op.get("isolated") and op.get("state") != "UNCONFIRMED":
            info.append("已恢复接单")
        if type(op.get("admission_closed_ns")) is int:
            info.append(f"暂停接单 {op['admission_closed_ns']/1e6:.1f} ms")
        parts.append(_join(info))
    if rb is not None and rb.get("restoration") == "CONFIRMED":
        impact = rb.get("impact") or {}
        changes = [f"{_text(c.get('field'))} {_text(c.get('installed'))}→{_text(c.get('parent'))}"
                   for c in impact.get("parameter_changes", []) if c.get("comparable")]
        if changes:
            parts.append("声明 " + _join(changes, 2))
        if not brief:
            checks = rb.get("checks") or {}
            parts.append(_join(k + "已核对" for k, key in (("绑定", "binding"), ("受管状态", "state"), ("图绑定", "graph"))
                               if checks.get(key) == "OBSERVED"))
    if v:
        evidence = [p for p in _proof(v, brief) if p]
        if row.get("link") == "CANDIDATE":
            label = "候选取证" if brief or op.get("code") != "COMMITTED" else "发布前候选取证"
        elif rb:
            label = "恢复后取证" if rb.get("restoration") == "CONFIRMED" else "关联取证"
        else:
            label = "同版本取证" if row.get("link") == "SAME_REVISION" else ""
        if label and evidence:
            evidence[0] = label + " " + evidence[0]
        parts.extend(evidence)
    elif rb is not None:
        parts.append("未附恢复后推理证据")
    else:
        state = (op.get("verification") or {}).get("state")
        parts.append("未验证实际执行" if state == "UNVERIFIED" else "未附执行明细")
    if rb and not brief and not any(a.get("check") in ("graph.replay", "graph.provenance")
                                    for a in v.get("answers", [])):
        parts.append("未附图回放证据")
    return parts


def _metric(metrics, key, brief):
    name = _METRICS.get(key, _text(key))
    value = metrics["trial"][key]
    before = (metrics.get("baseline") or {}).get(key)
    if before is None:
        return f"{name} {value:.6g}"
    delta = (metrics.get("delta_pct") or {}).get(key)
    change = f"{delta:+.2f}%" if delta is not None else "变化率不可用"
    if brief and delta is not None:
        if key in _METRICS:
            name = name.split("(")[0]
        return f"{name} {change}"
    return f"{name} {before:.6g}→{value:.6g}（{change}）"


def _experiment(row, brief):
    case, metrics = row["case"], row["metrics"]
    trial = metrics["trial"]
    name = next((_text(case[k]) for k in ("name", "workload", "dataset", "recipe", "input_digest") if k in case), "")
    case_info = [_text(case["mode"]) if "mode" in case else ""]
    if "input_tokens" in case and "output_tokens" in case:
        case_info.append(f"输入{_text(case['input_tokens'])}/输出{_text(case['output_tokens'])}")
    else:
        case_info.append(name)
    case_info += [label + _text(case[k]) for label, k in (("并发", "concurrency"), ("请求", "requests")) if k in case]
    if not brief and "warmup" in case:
        case_info.append("预热" + _text(case["warmup"]))
    if case.get("instrumented") is True:
        case_info.append("有探针")
    parts = [_join(case_info)]
    if (row.get("operation") or {}).get("state") == "UNCONFIRMED" or row.get("restoration") == "UNCONFIRMED":
        parts.insert(0, "关联操作未确认")
    if not brief:
        parts += [_join([_text(case["model"]) if "model" in case else "", "TP" + _text(case["tp"]) if "tp" in case else "",
                         name, _text(case["tool"]), "调用方提供测量值"])]
        if row.get("change"):
            parts.append("改动 " + _text(row["change"], 120))
    if not metrics.get("baseline"):
        parts.append("未提供性能基线")
    keys = [k for k in _METRICS if k in trial] + [k for k in trial if k not in _METRICS]
    if brief:
        parts.append(_join(_metric(metrics, k, True) for k in keys[:3]))
    else:
        parts.extend(_join(_metric(metrics, k, False) for k in keys[i:i+2]) for i in range(0, min(8, len(keys)), 2))
        if len(keys) > 8:
            parts.append(f"另 {len(keys)-8} 项指标见 JSON")
    refs = row.get("artifacts") or {}
    samples = []
    for k, label in (("baseline", "基线"), ("trial", "候选")):
        ref = refs.get(k) or {}
        if ref.get("failures") or not brief and ("samples" in ref or "failures" in ref):
            samples.append(label + _join(prefix + _text(ref[x]) for x, prefix in
                                         (("samples", "样本"), ("failures", "失败")) if x in ref))
    parts.append(" / ".join(samples))
    if not brief and row.get("decision"):
        parts.append("Agent 记录 " + _text(row["decision"], 120))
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
        # A raw operation reply lacks the decision and participant checks of the log reader.
        label = "已隔离" if result.get("isolated") or code == "QUARANTINED" else _ERRORS.get(code)
        return f"[回执] {label or '未确认'}（{_text(code)}）"
    kind = result.get("kind")
    titles = {"verifier": "验证", "rollback": "恢复", "optimization": "优化"}
    if kind not in titles:
        raise ValueError("expected a verifier, rollback or optimization log")
    op, v = result.get("operation") or {}, result.get("verification") or {}
    impact = (result.get("rollback") or {}).get("impact") or {}
    tx = impact.get("publication_id") or op.get("tx_id") or v.get("tx_id")
    prefix = " · ".join(x for x in (round_id, _text(tx)[:8] if tx else "", titles[kind]) if x)
    parts = _experiment(result, brief) if kind == "optimization" else _history(result, brief)
    if not brief:
        ref = result.get("log_id") or result.get("request_id")
        label = "日志 " if result.get("log_id") else "请求 "
        trace = [label + _text(ref, 72) if ref else "", "修订 " + _text(op["revision"]) if "revision" in op else "",
                 "观测请求 " + _text(v["request_id"], 72) if v.get("request_id") and v["request_id"] != ref else ""]
        parts.append(_join(trace))
    return f"[{prefix}] " + ("｜" if brief else "\n  ").join(p for p in parts if p)
