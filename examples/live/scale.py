"""Materialize a new tensor on a single-output floating-point forward path."""


def replace(original, *args, **kwargs):
    result = original(*args, **kwargs)
    if not result.is_floating_point():
        raise TypeError("expected a floating-point tensor")
    return result * 1.0
