"""Dual-S1 System 1 controller pairing ``ROCKET-3-1.5x`` and ``Motion_policy-2509``.

Routes each ``GoalSpec`` to the stronger specialist:
- **Grounded visual targets** (``target_point_yx`` present with ``mine/hunt/approach/interact``)
  -> ``Rocket3Agent`` (with one-shot SAM-2 tight masks and ``visibility``/``value`` aux heads).
- **Ungrounded locomotion / exploration / native ``place/use``** (no target point)
  -> ``MotionAgent`` (256-tick Transformer-XL conditioned on MineCLIP motion text).

Both policies fit simultaneously in 12 GB VRAM alongside ``OpenHA-7B Q4_K_M`` (~8.6 GB peak).
"""

from __future__ import annotations

from pathlib import Path
import re
from typing import Any

import numpy as np

from harness.interfaces import GoalSpec, PolicyContext

_GROUNDED_INTERACTIONS = frozenset({"mine", "hunt", "approach", "interact"})
_MOTION_PREFIX_RE = re.compile(r"Motion:\s*(.+?)(?=\n|$)", re.IGNORECASE)


def _normalize_motion(raw: str | None) -> str:
    text = (raw or "").strip()
    if not text:
        return "none"
    m = _MOTION_PREFIX_RE.search(text)
    motion = m.group(1).strip() if m else text.splitlines()[0].strip()
    if not motion:
        return "none"
    return motion.replace(", ", ",").replace(" / ", "/")


class DualS1Agent:
    """``ActionAgent`` dynamically routing between ``Rocket3Agent`` and ``MotionAgent``."""

    def __init__(
        self,
        rocket_repo_id: str = "CraftJarvis/ROCKET-3-1.5x",
        rocket_filename: str = "rocket3.ckpt",
        motion_repo_id: str = "CraftJarvis/Minecraft-Motion_policy-2509",
        checkpoint_path: str | Path | None = None,
        device: str = "cuda",
        dtype: str = "bf16",
        deterministic: bool = False,
        reset_memory_on_goal: bool = False,
        rocket_obs_size: tuple[int, int] = (224, 224),
        use_sam2: bool = True,
        cache_goal_encoding: bool = True,
        temperature: float = 1.0,
        top_p: float | None = None,
        explore_motion: str = "move forward,jump",
        rocket_agent: Any | None = None,
        motion_agent: Any | None = None,
    ) -> None:
        self.explore_motion = _normalize_motion(explore_motion)
        if rocket_agent is not None:
            self.rocket: Any = rocket_agent
        else:
            from .rocket3_agent import Rocket3Agent

            self.rocket = Rocket3Agent(
                repo_id=rocket_repo_id,
                filename=rocket_filename,
                checkpoint_path=checkpoint_path,
                device=device,
                dtype=dtype,
                deterministic=deterministic,
                reset_memory_on_goal=reset_memory_on_goal,
                obs_size=rocket_obs_size,
                use_sam2=use_sam2,
                cache_goal_encoding=cache_goal_encoding,
                temperature=temperature,
                top_p=top_p,
            )
        if motion_agent is not None:
            self.motion: Any = motion_agent
        else:
            from .motion_agent import MotionAgent

            self.motion = MotionAgent(
                repo_id=motion_repo_id,
                device=device,
                dtype=dtype,
                deterministic=deterministic,
                reset_memory_on_goal=reset_memory_on_goal,
                obs_size=(128, 128),
                temperature=temperature,
                top_p=top_p,
            )
        self.active_backend: str = "motion"
        self.active_goal: GoalSpec | None = None
        self.has_target_mask: bool = False
        self.last_mask_area_frac: float = 0.0
        self.last_goal_mask: np.ndarray | None = None
        self.last_goal_image: np.ndarray | None = None
        self.backend_ticks: dict[str, int] = {"rocket": 0, "motion": 0}

    def reset(self) -> None:
        self.rocket.reset()
        self.motion.reset()
        self.active_backend = "motion"
        self.active_goal = None
        self.has_target_mask = False
        self.last_mask_area_frac = 0.0
        self.last_goal_mask = None
        self.last_goal_image = None
        self.backend_ticks = {"rocket": 0, "motion": 0}

    def record_env_action(self, env_action: dict[str, Any]) -> None:
        if hasattr(self.rocket, "record_env_action"):
            self.rocket.record_env_action(env_action)

    def set_goal(self, goal: GoalSpec) -> None:
        self.active_goal = goal
        has_grounding = (
            goal.target_point_yx is not None
            and (goal.interaction_type or "").lower() in _GROUNDED_INTERACTIONS
        )
        if has_grounding:
            self.active_backend = "rocket"
            self.rocket.set_goal(goal)
            self.has_target_mask = bool(getattr(self.rocket, "has_target_mask", False))
            self.last_mask_area_frac = float(getattr(self.rocket, "last_mask_area_frac", 0.0))
            self.last_goal_mask = getattr(self.rocket, "last_goal_mask", None)
            self.last_goal_image = getattr(self.rocket, "last_goal_image", None)
        else:
            self.active_backend = "motion"
            raw_motion = (goal.metadata or {}).get("motion") or goal.instruction or ""
            norm_m = _normalize_motion(str(raw_motion))
            if norm_m in ("none", "no_op", "no-op"):
                norm_m = self.explore_motion
            motion_goal = GoalSpec(
                skill_id=goal.skill_id,
                instruction=f"Motion: {norm_m}",
                interaction_type=goal.interaction_type,
                max_ticks=goal.max_ticks,
                metadata={**(goal.metadata or {}), "motion": norm_m},
            )
            self.motion.set_goal(motion_goal)
            self.has_target_mask = False
            self.last_mask_area_frac = 0.0
            self.last_goal_mask = None
            self.last_goal_image = None

    def act(self, obs: Any) -> tuple[dict[str, np.ndarray], PolicyContext]:
        if self.active_backend == "rocket":
            self.backend_ticks["rocket"] += 1
            return self.rocket.act(obs)
        self.backend_ticks["motion"] += 1
        return self.motion.act(obs)
