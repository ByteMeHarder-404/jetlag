"""jetlag: choose and tune how to run an action-chunking robot policy under latency.

A chunk policy returns a sequence of future actions, not one action. Running it
in closed loop means deciding when to re-query, what to do about the ticks that
elapse during inference, and how to join a new chunk to the one already being
executed. This library holds those three decisions in one place, behind
swappable strategies, so they can be compared instead of guessed at.

Minimal use::

    from jetlag import Executor, Observation
    from jetlag.backends.scripted import ScriptedBackend, line_path
    from jetlag.executor.strategies import LatencyAwareBlend

    backend = ScriptedBackend(line_path([0, 0], [1, 0]), horizon=16, noise=0.02)
    ex = Executor(backend, LatencyAwareBlend(k=8, window=6), latency_ms=200, rate_hz=30)
    for t in range(120):
        action = ex.step(Observation(tick=t, state=state))
        state = env.step(action)

    from jetlag.metrics import summarize
    print(summarize(ex.log))
"""

from .backends.base import Backend
from .executor.core import ExecutionLog, Executor, ExecutorContext, TickRecord
from .executor.pose import ActionSpace, EuclideanSpace, PoseSpace
from .executor.strategies import (
    LatencyAwareBlend,
    LeRobotAlignedMerge,
    OpenLoop,
    RecedingHorizon,
    Strategy,
    TemporalEnsemble,
)
from .types import Chunk, Observation

__version__ = "0.3.0"

__all__ = [
    "Backend",
    "Chunk",
    "Observation",
    "Executor",
    "ExecutionLog",
    "ExecutorContext",
    "TickRecord",
    "Strategy",
    "OpenLoop",
    "RecedingHorizon",
    "TemporalEnsemble",
    "LatencyAwareBlend",
    "LeRobotAlignedMerge",
    "ActionSpace",
    "EuclideanSpace",
    "PoseSpace",
    "__version__",
]
