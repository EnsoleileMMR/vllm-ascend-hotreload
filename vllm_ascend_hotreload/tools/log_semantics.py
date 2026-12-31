"""Display-only rules for V3 evidence. Imported only by log consumers."""
from functools import partial

from ..contracts.wire import valid_id

_RULES = {}
_METRICS = {}


def _text(value, limit=48):
    """Keep free text on one line, including when writing to a terminal."""
    if type(value) not in (str, int, float, bool):
        return "未知"
    s = str(value)
    if len(s) > limit:
        s = s[:limit] + "…"
    if s.isprintable():
        return s
    return "".join(c if c.isprintable() else " " for c in s)


def register_metric(key, name, unit="", *, up="增加", down="减少"):
    """Describe a numerical change. Direction says nothing about acceptability."""
    if not valid_id(key) or key in _METRICS:
        raise ValueError("invalid or duplicate metric key")
    if not all(isinstance(x, str) for x in (name, unit, up, down)) or not name.strip():
        raise ValueError("invalid metric description")
    _METRICS[key] = tuple(_text(x) for x in (name, unit, up, down))


def register(check, *, semantic=None, name=None):
    """Register a built-in semantic or decorate a trusted, process-local (row) -> str function."""
    def install(kind, describe):
        if not valid_id(check) or check in _RULES:
            raise ValueError("invalid or duplicate evidence key")
        _RULES[check] = kind, describe

    if semantic is not None:
        if semantic not in _KINDS or not isinstance(name, str) or not name.strip():
            raise ValueError("expected a supported semantic and display name")
        install(semantic, partial(_KINDS[semantic], _text(name)))
        return
    if name is not None:
        raise ValueError("name requires a semantic")

    def decorate(fn):
        if not callable(fn):
            raise TypeError("expected a function")
        install("custom", fn)
        return fn
    return decorate


def _coverage(name, a, code, identify, brief):
    total, hits = a.get("mapped"), a.get("hit_points")
    omitted, missed = a.get("omitted", 0), a.get("missed_points")
    if type(omitted) is not int or omitted < 0:
        return name + "的覆盖记录不完整"
    extra = f"，另有 {omitted} 处无法跟踪" if omitted else ""
    if type(total) is not int or total <= 0:
        return "没有可核对的" + name + extra
    if (type(hits) is not int or not 0 <= hits <= total or
            (missed is not None and missed != total - hits) or
            (a.get("entry") == "NOT_HIT" and hits > 0) or
            code not in ("HIT", "NOT_HIT", "INCOMPLETE", "OBSERVED") or
            (code == "NOT_HIT" and hits != 0) or (code == "HIT" and hits == 0)):
        return "无法确认" + name + "的覆盖情况" + extra
    # Counts are per participant. Equal counts do not identify the same executed points.
    ranks = a.get("ranks") or ()
    subject = f"{len(ranks)} 个进程" if len(ranks) > 1 else ""
    each = "各" if subject else ""
    if not hits:
        detail = ("都" if subject else "") + f"未执行这 {total} 处{name}"
    elif hits == total and not omitted and code == "HIT":
        detail = ("都" if subject else "") + f"执行了全部 {total} 处{name}"
    else:
        detail = f"{each}执行了 {total} 处{name}中的 {hits} 处"
    if code == "INCOMPLETE" and not extra:
        extra = "，覆盖记录不完整"
    return subject + detail + extra


def _execution(what, a, code, identify, brief):
    check = a["check"]
    if check.startswith("graph.") and a.get("descriptor") is not None:
        what += "（规格 " + _text(a["descriptor"]) + "）"
    if identify and a.get("object") and not check.startswith("graph."):
        what += " " + _text(a["object"].split(".")[-1])
    hits, total = a.get("hits"), a.get("expected_count")
    if code == "NOT_HIT":
        detail = ""
        if check == "graph.replay" and a.get("actual_descriptors"):
            detail = "，实际回放的规格为 " + "、".join(_text(x) for x in a["actual_descriptors"][:4])
        return ("没有" if "rank" in a else "本次测试没有") + what.replace("了", "", 1) + detail
    if code == "PARTIAL_HIT":
        return f"在 {_text(total)} 个受测进程中，只有 {_text(hits)} 个{what}"
    if code != "HIT" or (total is not None and (hits != total or not total)):
        return "无法确认是否" + what.replace("了", "")
    if brief and check == "graph.provenance" and "rank" not in a:
        return "已回放目标计算图"
    if type(total) is int:
        subject = "进程" if brief else "受测进程"
        return f"{total} 个{subject}" + ("都" if total > 1 else "") + what
    return what if "rank" in a else "测试中" + what


def _parameter(label, a, code, identify, brief):
    field = _text(a.get("field", label))
    if field.startswith("arg."):
        return "已记录函数参数的检查结果" if code in ("OBSERVED", "MATCH") else "无法确认函数参数"
    name = {"artifact": "编译产物", "grid": "执行网格"}.get(field, field)
    prefix = "录制计算图时，" if a.get("source") == "capture" else ""
    value = a.get("actual")
    if code in ("DIFFERENT", "PARAMETER_MISMATCH"):
        if value is not None and "reference" in a:
            return f"{prefix}{name} 实测为 {_text(value)}，预期为 {_text(a['reference'])}"
        return prefix + name + " 与预期不符"
    if code not in ("MATCH", "OBSERVED"):
        return prefix + "无法确认 " + name + " 的实际值"
    if value is None:
        return prefix + name + (" 与预期一致" if code == "MATCH" else " 已记录，未提供统一取值")
    if field == "grid" and type(value) in (list, tuple):
        value = "×".join(_text(x) for x in value[:3])
    if field == "artifact":
        return prefix + "编译产物的编号为 " + _text(value)[:8]
    if field == "grid":
        return prefix + "执行网格为 " + _text(value)
    if "field" not in a:
        return prefix + "实测" + name + "为 " + _text(value)
    return prefix + "实测 " + name + " 为 " + _text(value)


def _status(name, a, code, identify, brief):
    if code == "NOT_APPLICABLE":
        return name + "不适用于本次测试"
    if code == "NOT_HIT":
        return "本次测试没有触发" + name
    if code in ("NONFINITE", "RETIRED_EXECUTION"):
        return name + ("出现非有限值" if code == "NONFINITE" else "仍在执行")
    if code not in ("MATCH", "OBSERVED", "HIT"):
        return name + ("与预期不符" if code in ("DIFFERENT", "OUTPUT_MISMATCH", "GRAPH_MISMATCH") else "未能确认")
    if a["check"] == "graph.route":
        return {"MIXED": "本次请求同时使用了直接执行和计算图", "EAGER": "本次请求直接执行了代码"}.get(
            a.get("route"), "已记录计算图的执行路径")
    return name + "与预期一致" if code == "MATCH" else "已记录" + name


def _recovery(name, a, code, identify, brief):
    return "已核对" + name if code == "OBSERVED" else _status(name, a, code, identify, brief)


_KINDS = {"execution": _execution, "coverage": _coverage, "comparison": _parameter,
          "observation": _status, "recovery": _recovery}

for _key, _name in {
    "triton.launch": "向设备下发了算子", "python.execution": "调用了目标函数",
    "graph.capture": "将目标实现录入了计算图", "graph.replay": "回放了计算图",
    "graph.provenance": "回放了包含目标实现的计算图",
}.items():
    register(_key, semantic="execution", name=_name)

for _key, _name in {
    "binding": "绑定的版本", "graph.binding": "计算图绑定", "output.logits": "模型输出分数",
    "graph.route": "执行路径", "resources": "资源用量", "output.tokens": "生成结果",
    "triton.params": "算子参数", "triton.artifact": "编译产物", "performance.wave": "请求耗时",
    "timing": "请求耗时", "triton.retired": "旧算子调用",
}.items():
    register(_key, semantic="observation", name=_name)

register("python.coverage", semantic="coverage", name="修改")
register("parameters", semantic="comparison", name="参数")
register("recovery.binding", semantic="recovery", name="恢复后的版本绑定")
register("recovery.graph", semantic="recovery", name="计算图绑定")
register("recovery.state", semantic="recovery", name="受保护的数据")

register_metric("output_tok_s", "输出速度", "Token/秒", up="提高", down="降低")
register_metric("ttft_ms", "首个 Token 的等待时间", "毫秒", down="缩短")
register_metric("tpot_ms", "后续每个 Token 的生成时间", "毫秒", down="缩短")
register_metric("qps", "请求处理速度", "次/秒", up="提高", down="降低")
register_metric("e2e_p95_ms", "请求总耗时的第 95 百分位", "毫秒", down="缩短")
register_metric("e2e_ms", "请求总耗时", "毫秒", down="缩短")


def semantic(check):
    return _RULES.get(check, ("unknown",))[0]


def result_code(a):
    code = a.get("hit") or a.get("result") or a.get("comparison")
    if a.get("comparison") in ("DIFFERENT", "NOT_COMPARABLE") and code != "PARAMETER_MISMATCH":
        return a["comparison"]
    return code


def _fallback(a, code):
    label = "检查项 " + _text(a["check"])
    known = {"HIT": "已触发", "NOT_HIT": "未触发", "MATCH": "比对一致", "OBSERVED": "已记录",
             "DIFFERENT": "比对不一致", "NOT_APPLICABLE": "不适用", "PARTIAL_HIT": "部分触发"}
    return label + " " + known.get(code, "结果为 " + _text(code)) + "，没有专用说明"


def _one(rule, a, code, identify, brief):
    kind, fn = rule
    if a.get("reason") == "MISSING_RANK":
        return "缺少记录"
    if a.get("reason") == "AMBIGUOUS":
        return "存在重复记录，无法确认"
    if kind == "unknown":
        return _fallback(a, code)
    if kind != "custom":
        return fn(a, code, identify, brief)
    # User code only runs for explicitly registered keys, on a detached, projected answer.
    from copy import deepcopy
    try:
        phrase = fn(deepcopy(a))
        if isinstance(phrase, str) and phrase.strip():
            return _text(phrase, 160).rstrip("。")
    except Exception:
        pass
    return _fallback(a, code) + "（自定义说明不可用）"


# answers._merge factors out common fields. These summaries belong to the whole
# group and must never override a participant's own result or measured values.
_GROUP = frozenset(("by_rank", "ranks", "hit", "hits", "comparison", "expected_count", "measured",
                    "gap_count", "truncated", "reason"))
_NORMAL = frozenset(("HIT", "MATCH", "OBSERVED", "NOT_APPLICABLE"))


def _rank_text(rule, a, brief):
    common = {k: v for k, v in a.items() if k not in _GROUP}
    rows = {}
    for delta in a["by_rank"]:
        rank = delta.get("rank")
        if type(rank) is not int or rank < 0:
            return "记录中的进程编号无效，无法确认", True
        rows[rank] = None if rank in rows else delta
    scope = a.get("ranks") or list(rows)
    if (any(type(i) is not int or i < 0 for i in scope) or len(set(scope)) != len(scope)
            or not rows.keys() <= set(scope)):
        return "进程编号与检查范围不符，无法确认", True
    groups = {}
    issue = False
    for rank in scope[:16]:
        if rank not in rows:
            phrase = "缺少记录"
            issue = True
        elif rows[rank] is None:
            phrase = "存在重复记录，无法确认"
            issue = True
        else:
            row = {**common, **rows[rank]}
            code = result_code(row)
            issue |= code not in _NORMAL
            phrase = _one(rule, row, code, False, brief)
            if rule[0] == "execution" and type(row.get("count")) is int and code == "HIT":
                phrase += f"（{row['count']} 次）"
        groups.setdefault(phrase, []).append(str(rank))
    limit = 4 if brief else 16
    parts = ["进程 " + "、".join(ids) + " " + phrase for phrase, ids in list(groups.items())[:limit]]
    if len(groups) > limit:
        parts.append(f"另有 {len(groups)-limit} 组不同结果，详见原始日志")
    if a.get("truncated") or len(scope) > 16 or (a.get("expected_count") or 0) > len(scope):
        parts.append("进程明细不全，不能确认全部进程")
        issue = True
    return "，".join(parts) or "缺少进程明细", issue or not parts


def describe(a, *, brief=False, identify=False):
    """Return a phrase and whether to surface it ahead of routine observations."""
    rule = _RULES.get(a["check"], ("unknown", None))
    if "by_rank" in a:
        return _rank_text(rule, a, brief)
    code = result_code(a)
    phrase = _one(rule, a, code, identify, brief)
    if "rank" in a:
        phrase = "进程 " + _text(a["rank"]) + " " + phrase
    elif rule[0] == "coverage" and len(a.get("ranks", ())) == 1:
        phrase = "进程 " + _text(a["ranks"][0]) + " " + phrase
    return phrase, code not in _NORMAL or bool(a.get("omitted"))
