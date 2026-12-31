"""Stable tool envelopes. Transport and verification policy live outside this module."""
SCHEMA = "hr.agent/2"
V3_SCHEMA = "hr.agent/3"
SUCCEEDED = {
    "OBSERVED", "LAST_REPORT", "NO_REPORT", "RECORDED", "BASELINE_RECORDED", "BASELINE_REUSED",
    "NO_CHANGE", "DIFF_READY",
    "PLANNED", "CANDIDATE_INSTALLED", "COMMITTED", "ABORTED", "ROLLED_BACK", "RECOVERY_STATUS",
    "RECOVERY_INFO", "PREFLIGHT", "STATUS", "RECEIPT",
}
OK = SUCCEEDED | {"OBSERVER_ARMED", "REFERENCE_IMPORTED", "CHECKPOINT_CREATED", "CHECKPOINT_UPDATED",
                     "CHECKPOINT_INFO", "CHECKPOINT_LIST", "CHECKPOINT_RESTORED", "CHECKPOINT_RELEASED",
                     "ONLINE_READY", "STARTUP_SPEC", "RELEASED"}


class Invalid(ValueError):
    def __init__(self, reason, code="INVALID_INPUT"):
        self.code = code
        super().__init__(reason)


def require(test, reason, code="INVALID_INPUT"):
    if not test:
        raise Invalid(reason, code)


def result(op, code, **values):
    doc = dict(schema=SCHEMA, action=op, code=code, session=None, instance=None, request_id=None,
               tx_id=None, plan_id=None, revision=None, published=None, resident=None, tested=None,
               objects=[], observations=[], missing=[], errors=[], cleanup=None, complete=code in SUCCEEDED)
    doc.update(values)
    if code not in SUCCEEDED and not doc["errors"]:
        doc["errors"] = [dict(stage=op, code=code, reason=doc.get("reason", code))]
    return doc


def v3_result(op, code, **fields):
    row = result(op, code, **fields)
    row["schema"] = V3_SCHEMA
    if code in OK and code not in SUCCEEDED:
        row.update(errors=fields.get("errors", []), complete=fields.get("complete", True))
    return row
