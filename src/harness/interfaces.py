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


@dataclass
class EnvStepResult:
    """Environment-agnostic result returned by ``EnvAdapter`` after one step."""

    obs: Any
    frame_rgb: np.ndarray
    terminated: bool = False
    truncated: bool = False
    attack_active: bool = False
    use_active: bool = False
    camera_delta_deg: tuple[float, float] = (0.0, 0.0)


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


@runtime_checkable
class EnvAdapter(Protocol):
    """Simulator-agnostic environment boundary for the HiSTEVE harness.

    Encapsulates simulator stepping, action masking, ego-centric reposition
    primitives, deterministic tool execution, and telemetry extraction so the
    orchestration loop can wrap MineStudio, MuJoCo, or Isaac Lab unchanged.
    """

    masked_counts: dict[str, int]

    def reset(self) -> EnvStepResult:
        """Reset the environment and return the initial observation/frame."""
        ...

    def step_agent_action(
        self,
        agent_action: Any,
        mask_profile: str,
        mask_enabled: bool = True,
        max_cam_deg: float = 0.0,
        agent: Any | None = None,
        cam_ema_alpha: float = 0.0,
    ) -> EnvStepResult:
        """Convert, clip, mask, and execute one System 1 policy action."""
        ...

    def step_noop(self, agent: Any | None = None) -> EnvStepResult:
        """Execute one no-op step (e.g. while holding still during S2 replan)."""
        ...

    def step_ego_primitive(
        self,
        subtask_id: str,
        mask_profile: str = "navigation",
        mask_enabled: bool = True,
        agent: Any | None = None,
        elapsed_ticks: int = 0,
    ) -> EnvStepResult:
        """Execute one tick of an ego-centric reposition/home primitive."""
        ...

    def step_scan_explore(
        self,
        elapsed_ticks: int,
        mask_profile: str = "navigation",
        mask_enabled: bool = True,
        agent: Any | None = None,
    ) -> EnvStepResult:
        """Execute one tick of deterministic active-perception scanning."""
        ...

    def execute_tool(self, command: str) -> tuple[bool, str]:
        """Execute a deterministic fallback tool (crafting, equip, gripper macro)."""
        ...

    def list_available_tools(self) -> list[str]:
        """Return currently satisfiable deterministic tool commands."""
        ...

    def current_frame(self) -> np.ndarray:
        """Return the latest contiguous uint8 RGB frame."""
        ...

    def current_obs(self) -> Any:
        """Return the latest policy observation object."""
        ...

    def camera_pose(self) -> Any | None:
        """Return the current ``CameraPose`` or ``None`` if unavailable."""
        ...

    def position_xyz(self) -> tuple[float, float, float] | None:
        """Return current world ``(x, y, z)`` position or ``None``."""
        ...

    def inventory_counts(self) -> dict[str, int]:
        """Return ground-truth item counts."""
        ...

    def inventory_summary(self) -> str:
        """Return a concise human/VLM-readable inventory summary."""
        ...

    def close(self) -> None:
        """Release underlying simulator resources."""
        ...
