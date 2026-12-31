"""Independent async tools for a named, managed service."""
from .client import Diff, Executor, Resolver, Rollback, Verifier, Client
from .optimization import OptimizationLog

__all__ = ["Client", "Diff", "Resolver", "Executor", "Verifier", "Rollback", "OptimizationLog", "render_log"]


def render_log(result, *, style="human", round_id=None):
    """Format an in-memory V3 log or observation as 'brief' or 'human' text, without I/O."""
    from .render import render_log as render
    return render(result, style=style, round_id=round_id)
