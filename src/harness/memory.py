"""Structured working memory for System 2 planning across subtask handoffs."""

from __future__ import annotations

import collections
from dataclasses import dataclass, field
from typing import Any

import numpy as np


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

    def to_line(self) -> str:
        pos_str = (
            f"({self.position_xyz[0]:.1f}, {self.position_xyz[1]:.1f}, {self.position_xyz[2]:.1f})"
            if self.position_xyz is not None
            else "(unknown pos)"
        )
        suffix = f" — {self.note}" if self.note else ""
        return f"tick {self.tick}: {self.label} @ {pos_str}{suffix}"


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

    def format_for_planner(self) -> str:
        """Render concise working state, recent subtasks, and landmarks for System 2."""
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
                lines.append(f"- {lm.to_line()}")

        return "\n".join(lines)
