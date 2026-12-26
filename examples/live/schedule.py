"""Signed engine.scheduler.schedule observer for a synchronous EngineCore.

Call original exactly once with the supplied arguments. Return the same
read-only summary object. The engine retains the actual SchedulerOutput.
"""


def replace(original, *args, **kwargs):
    step = original(*args, **kwargs)
    if step.num_scheduled_requests > step.total_num_scheduled_tokens:
        raise ValueError("inconsistent schedule step")
    return step
