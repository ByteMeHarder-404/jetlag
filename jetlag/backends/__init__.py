"""Backends: anything that maps an observation to an action chunk.

``ScriptedBackend`` has no dependencies beyond NumPy and is imported here. The
local-policy and PokeBot backends pull in heavier or networked dependencies, so
they are imported from their own modules on demand.
"""

from .adapters import RebaseToState
from .base import Backend
from .scripted import (
    GoalReachingBackend,
    ScriptedBackend,
    circle_path,
    fork_paths,
    line_path,
)

__all__ = [
    "Backend",
    "RebaseToState",
    "ScriptedBackend",
    "GoalReachingBackend",
    "line_path",
    "circle_path",
    "fork_paths",
]
