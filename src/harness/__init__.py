"""Portable HiSTEVE-style System 2 <-> System 1 harness.

Environment-agnostic interfaces, capability-aware subtask catalog, structured
working memory, and policy-coupled + multi-signal handoff detector.
"""

from .detector import DetectorConfig, StateDetector, StepObservation
from .interfaces import ActionAgent, GoalSpec, HandoffSignal, PolicyContext
from .memory import LandmarkSnapshot, StructuredMemory, SubtaskRecord
from .subtasks import (
    INTERACTION_TYPE_TO_ID,
    SUBTASK_CATALOG,
    SubtaskSpec,
    get_subtask,
    resolve_interaction_id,
)

__all__ = [
    "ActionAgent",
    "DetectorConfig",
    "GoalSpec",
    "HandoffSignal",
    "INTERACTION_TYPE_TO_ID",
    "LandmarkSnapshot",
    "PolicyContext",
    "SUBTASK_CATALOG",
    "StateDetector",
    "StepObservation",
    "StructuredMemory",
    "SubtaskRecord",
    "SubtaskSpec",
    "get_subtask",
    "resolve_interaction_id",
]
