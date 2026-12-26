"""Structured working memory for System 2 planning across subtask handoffs."""

from __future__ import annotations

import collections
import math
from dataclasses import dataclass, field
from typing import Any

import numpy as np
from PIL import Image

from .geometry import CameraPose


def make_landmark_thumb(frame_rgb: np.ndarray | None, size: tuple[int, int] = (128, 72)) -> np.ndarray | None:
    """Create a lightweight RGB thumbnail for a remembered landmark."""
    if frame_rgb is None or frame_rgb.ndim != 3:
        return None
    img = Image.fromarray(np.asarray(frame_rgb, dtype=np.uint8))
    return np.asarray(img.resize(size, Image.BILINEAR), dtype=np.uint8)


def relative_bearing_deg(
    src_pose: CameraPose,
    target_xyz: tuple[float, float, float],
) -> tuple[float, float]:
    """Return ``(horiz_dist_m, bearing_deg)`` from ``src_pose`` to ``target_xyz``.

    Bearing uses the same camera convention as ``geometry.py``:
    ``0 deg`` = straight ahead, ``+90 deg`` = right, ``-90 deg`` = left, ``+/-180 deg`` = behind.
    """
    dx = float(target_xyz[0]) - float(src_pose.x)
    dz = float(target_xyz[2]) - float(src_pose.z)
    dist = math.hypot(dx, dz)
    if dist < 1e-4:
        return 0.0, 0.0
    cos_y = math.cos(-math.radians(src_pose.yaw))
    sin_y = math.sin(-math.radians(src_pose.yaw))
    x1 = cos_y * dx - sin_y * dz
    z1 = sin_y * dx + cos_y * dz
    bearing = math.degrees(math.atan2(-x1, z1))
    return dist, bearing


def _bearing_label(bearing_deg: float) -> str:
    if abs(bearing_deg) <= 20.0:
        return "ahead"
    if abs(bearing_deg) >= 150.0:
        return "behind"
    return "right" if bearing_deg > 0 else "left"


@dataclass
class SubtaskRecord:
    """Summary of one completed or interrupted subtask execution."""

    tick_start: int
    tick_end: int
    subtask_id: str
    target_label: str
    interaction_type: str
    outcome: str  # "succeeded" | "in_progress" | "failed" | "interrupted"
    handoff_reason: str
    inv_delta: dict[str, int] = field(default_factory=dict)
    displacement_m: float = 0.0

    def to_line(self) -> str:
        delta_str = (
            ", ".join(f"{k}:{v:+d}" for k, v in sorted(self.inv_delta.items()) if v != 0)
            or "no inv change"
        )
        return (
            f"ticks {self.tick_start}-{self.tick_end}: {self.subtask_id}({self.target_label or self.interaction_type}) "
            f"-> {self.outcome} [{self.handoff_reason}] ({delta_str}, dXZ={self.displacement_m:.1f}m)"
        )


@dataclass
class LandmarkSnapshot:
    """Lightweight visual/spatial landmark remembered by the harness."""

    tick: int
    label: str
    position_xyz: tuple[float, float, float] | None = None
    note: str = ""
    image_thumb: np.ndarray | None = None

    def to_line(self, current_pose: CameraPose | None = None) -> str:
        if self.position_xyz is not None and current_pose is not None:
            dist, bearing = relative_bearing_deg(current_pose, self.position_xyz)
            loc_str = f"dist={dist:.1f}m, bearing={bearing:+.0f}deg ({_bearing_label(bearing)})"
        elif self.position_xyz is not None:
            loc_str = f"({self.position_xyz[0]:.1f}, {self.position_xyz[1]:.1f}, {self.position_xyz[2]:.1f})"
        else:
            loc_str = "(unknown pos)"
        suffix = f" — {self.note}" if self.note else ""
        return f"tick {self.tick}: {self.label} @ {loc_str}{suffix}"


class StructuredMemory:
    """Working state + recent subtask outcomes + visual landmark snapshots."""

    def __init__(self, max_records: int = 8, max_landmarks: int = 6) -> None:
        self.records: collections.deque[SubtaskRecord] = collections.deque(maxlen=max_records)
        self.landmarks: collections.deque[LandmarkSnapshot] = collections.deque(maxlen=max_landmarks)
        self.tool_history: collections.deque[str] = collections.deque(maxlen=6)
        self.working_state: dict[str, Any] = {
            "goal": "",
            "active_subtask": "explore_for",
            "active_target": "",
            "inventory_summary": "empty",
            "position_xyz": None,
            "last_handoff_reason": "init",
        }

    def update_working_state(self, **kwargs: Any) -> None:
        self.working_state.update(kwargs)

    def add_record(self, record: SubtaskRecord) -> None:
        self.records.append(record)

    def add_tool_result(self, tick: int, command: str, ok: bool, message: str) -> None:
        status = "OK" if ok else "FAIL"
        self.tool_history.append(f"tick {tick}: {command} -> {status} ({message})")

    def update_last_record_outcome(self, outcome: str) -> None:
        """Let System 2's visual verification refine the latest subtask outcome."""
        if self.records and outcome in ("succeeded", "in_progress", "failed"):
            self.records[-1].outcome = outcome

    def add_landmark(self, landmark: LandmarkSnapshot) -> None:
        # Deduplicate consecutive identical labels near the same tick
        if self.landmarks and self.landmarks[-1].label == landmark.label and (landmark.tick - self.landmarks[-1].tick) < 40:
            self.landmarks[-1] = landmark
            return
        self.landmarks.append(landmark)

    def recent_landmark_thumbs(self, max_items: int = 2) -> list[tuple[str, np.ndarray]]:
        """Return up to ``max_items`` most recent ``(label, rgb_thumb)`` pairs."""
        thumbs: list[tuple[str, np.ndarray]] = []
        for lm in reversed(self.landmarks):
            if lm.image_thumb is not None:
                thumbs.append((lm.label, lm.image_thumb))
                if len(thumbs) >= max_items:
                    break
        thumbs.reverse()
        return thumbs

    def format_for_planner(self, current_pose: CameraPose | None = None) -> str:
        """Render concise working state, recent subtasks, and ego-relative landmarks for System 2."""
        lines: list[str] = []
        ws = self.working_state
        pos = ws.get("position_xyz")
        pos_str = f"({pos[0]:.1f}, {pos[1]:.1f}, {pos[2]:.1f})" if pos is not None else "unknown"
        lines.append(
            f"Working state: active={ws.get('active_subtask')} target={ws.get('active_target') or 'none'} "
            f"| pos={pos_str} | last_trigger={ws.get('last_handoff_reason')}"
        )

        lines.append("Recent subtask executions:")
        if self.records:
            for rec in self.records:
                lines.append(f"- {rec.to_line()}")
        else:
            lines.append("- (none yet)")

        if self.tool_history:
            lines.append("Recent tool calls:")
            for item in self.tool_history:
                lines.append(f"- {item}")

        if self.landmarks:
            lines.append("Remembered landmarks:")
            for lm in self.landmarks:
                lines.append(f"- {lm.to_line(current_pose=current_pose)}")

        return "\n".join(lines)

    def format_compact_for_local_s2(self, max_records: int = 2) -> str:
        """Ultra-compact recent subtask summary (~30-50 tokens) for fast local S2."""
        if not self.records:
            return "Recent: none"
        recent = list(self.records)[-max_records:]
        items = [
            f"{r.subtask_id}({r.target_label or r.interaction_type})->{r.outcome}[{r.handoff_reason}]"
            for r in recent
        ]
        return "Recent: " + "; ".join(items)
