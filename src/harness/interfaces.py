"""Environment-agnostic interfaces for the HiSTEVE-style S2 <-> S1 harness.

This module intentionally avoids any simulator-specific imports (no MineStudio,
MuJoCo, or Isaac Lab) so the harness can wrap any visuomotor System 1 policy.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Protocol, runtime_checkable

import numpy as np


@dataclass
class GoalSpec:
    """High-level subgoal specification passed from System 2 to System 1.

    Coordinates follow normalized 0..1000 Gemini/VLM convention:
    - ``target_point_yx``: ``(y, x)`` in ``[0, 1000]``
    - ``target_bbox_yxyx``: ``(ymin, xmin, ymax, xmax)`` in ``[0, 1000]``
    """

    skill_id: str
    instruction: str
    interaction_type: str = "none"
    target_point_yx: tuple[float, float] | None = None
    target_bbox_yxyx: tuple[float, float, float, float] | None = None
    goal_image: np.ndarray | None = None
    goal_mask: np.ndarray | None = None
    max_ticks: int | None = None
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass
class PolicyContext:
    """Auxiliary signals emitted by a System 1 policy on each step.

    ROCKET-3 populates ``value`` (critic ``vpred``), ``visibility``
    (``sigmoid(exist)``), ``target_point`` (normalized ``(x, y)`` or ``(y, x)``),
    and ``target_bbox``. Simpler policies (e.g., STEVE-1) may return all ``None``.
    """

    value: float | None = None
    visibility: float | None = None
    target_point: tuple[float, float] | None = None
    target_bbox: tuple[float, float, float, float] | None = None
    raw: dict[str, Any] = field(default_factory=dict)


@dataclass
class HandoffSignal:
    """Decision emitted by ``StateDetector`` indicating whether to wake System 2."""

    should_handoff: bool
    reason: str
    score: float = 0.0
    details: dict[str, Any] = field(default_factory=dict)


@runtime_checkable
class ActionAgent(Protocol):
    """Protocol implemented by all swappable System 1 visuomotor backends."""

    def reset(self) -> None:
        """Reset recurrent state and per-episode caches."""
        ...

    def set_goal(self, goal: GoalSpec) -> None:
        """Condition the policy on a new subgoal (cross-view mask, text, etc.)."""
        ...

    def act(self, obs: Any) -> tuple[Any, PolicyContext]:
        """Compute one low-level action and auxiliary ``PolicyContext``."""
        ...
