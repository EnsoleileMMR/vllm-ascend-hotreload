"""Observe host invocations of a reviewed Python call site without changing its result."""

calls = 0


def replace(original, *args, **kwargs):
    global calls
    result = original(*args, **kwargs)
    calls += 1
    return result
