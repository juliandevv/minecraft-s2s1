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


_PLAN_MILESTONE_ITEMS: tuple[str, ...] = (
    "oak_log", "birch_log", "spruce_log", "jungle_log", "acacia_log", "dark_oak_log",
    "oak_planks", "birch_planks", "spruce_planks", "stick",
    "crafting_table", "furnace", "cobblestone", "coal", "iron_ore", "raw_iron", "iron_ingot",
    "wooden_pickaxe", "wooden_sword", "stone_pickaxe", "stone_sword", "iron_pickaxe", "iron_sword",
    "mutton", "cooked_mutton", "white_wool", "beef", "porkchop", "leather",
)


@dataclass
class PlanState:
    """Long-horizon S3 plan state with DEPS failure reflection and exhausted-zone memory."""

    active_phase: str = ""
    active_target_hint: str = ""
    completed_milestones: list[str] = field(default_factory=list)
    failed_attempts: dict[str, int] = field(default_factory=dict)
    last_failure_explanation: str = ""
    exhausted_zones: list[dict[str, Any]] = field(default_factory=list)
    max_exhausted_zones: int = 6

    def set_phase(self, directive: str, target_hint: str = "") -> None:
        if directive:
            self.active_phase = directive.strip()
        if target_hint:
            self.active_target_hint = target_hint.strip().lower()

    def record_milestone(self, label: str) -> None:
        lbl = label.strip()
        if lbl and lbl not in self.completed_milestones:
            self.completed_milestones.append(lbl)

    def update_milestones_from_inventory(self, inv_counts: dict[str, int]) -> None:
        for item, qty in inv_counts.items():
            if qty <= 0:
                continue
            low = item.lower()
            if low in _PLAN_MILESTONE_ITEMS or low.endswith("_log") or low.endswith("_planks") or low.endswith("_wool"):
                self.record_milestone(low)

    def record_subtask_outcome(
        self,
        rec: SubtaskRecord,
        pos_xyz: tuple[float, float, float] | None = None,
        target_hint: str = "",
    ) -> None:
        key = (target_hint or rec.target_label or rec.subtask_id).strip().lower()
        pos_gains = {k: v for k, v in rec.inv_delta.items() if v > 0}
        if pos_gains or rec.outcome == "succeeded":
            self.failed_attempts[key] = 0
            for item in pos_gains:
                if item.lower() in _PLAN_MILESTONE_ITEMS or item.lower().endswith(("_log", "_planks", "_wool")):
                    self.record_milestone(item.lower())
            return

        if rec.handoff_reason in ("pose_stall", "visibility_lost", "value_drop", "hazard") or rec.outcome == "failed":
            count = self.failed_attempts.get(key, 0) + 1
            self.failed_attempts[key] = count
            delta_str = ", ".join(f"{k}:{v:+d}" for k, v in sorted(rec.inv_delta.items()) if v != 0) or "none"
            self.last_failure_explanation = (
                f"{rec.subtask_id}({key}) failed via {rec.handoff_reason} "
                f"(disp={rec.displacement_m:.1f}m, inv={delta_str})"
            )
            if count >= 4 and pos_xyz is not None:
                x, z = float(pos_xyz[0]), float(pos_xyz[2])
                already_near = any(
                    ez.get("target_hint") == key and math.hypot(ez["x"] - x, ez["z"] - z) <= 8.0
                    for ez in self.exhausted_zones
                )
                if not already_near:
                    self.exhausted_zones.append(
                        {"x": round(x, 1), "z": round(z, 1), "target_hint": key, "reason": rec.handoff_reason}
                    )
                    if len(self.exhausted_zones) > self.max_exhausted_zones:
                        self.exhausted_zones.pop(0)

    def record_tool_outcome(self, command: str, ok: bool, message: str) -> None:
        cmd = command.strip().lower()
        if ok:
            self.failed_attempts[cmd] = 0
            if cmd.startswith(("craft:", "smelt:", "equip:")):
                self.record_milestone(cmd)
        else:
            self.failed_attempts[cmd] = self.failed_attempts.get(cmd, 0) + 1
            self.last_failure_explanation = f"Tool {cmd} failed: {message}"

    def prune_exhausted_zones(self, current_pose: CameraPose | None, clear_dist_m: float = 12.0) -> None:
        """Auto-expire any exhausted zone once the player moves ``>= clear_dist_m`` away."""
        if current_pose is None or not self.exhausted_zones:
            return
        self.exhausted_zones = [
            ez
            for ez in self.exhausted_zones
            if math.hypot(current_pose.x - ez["x"], current_pose.z - ez["z"]) < clear_dist_m
        ]

    def format_for_s3(self, current_pose: CameraPose | None = None) -> str:
        """Render a crisp 3-5 line DEPS reflection & plan-state block for S3/S2."""
        self.prune_exhausted_zones(current_pose, clear_dist_m=12.0)
        ms_str = ", ".join(self.completed_milestones[-10:]) if self.completed_milestones else "none"
        lines = [f"PlanState: phase={self.active_phase or 'init'} | milestones=[{ms_str}]"]
        active_fails = {k: v for k, v in self.failed_attempts.items() if v > 0}
        if active_fails:
            fail_str = ", ".join(f"{k}:{v}" for k, v in sorted(active_fails.items()))
            lines.append(f"Failed attempts: {fail_str}")
        if self.last_failure_explanation:
            lines.append(f"Last failure (DEPS Explain): {self.last_failure_explanation}")
        if self.exhausted_zones:
            zone_notes: list[str] = []
            for ez in self.exhausted_zones[-3:]:
                dist_note = ""
                if current_pose is not None:
                    d = math.hypot(current_pose.x - ez["x"], current_pose.z - ez["z"])
                    if d < 15.0:
                        dist_note = f" [YOU ARE {d:.0f}m AWAY — relocate >=15m away before retrying {ez['target_hint']}]"
                zone_notes.append(f"({ez['x']:.0f},{ez['z']:.0f}) {ez['target_hint']} ({ez['reason']}){dist_note}")
            lines.append("Exhausted zones: " + "; ".join(zone_notes))
        return "\n".join(lines)


@dataclass
class ChunkExecutionReport:
    """Compact telemetry summary of the most recent S3 ``plan_steps`` chunk."""

    start_tick: int
    steps_planned: list[str] = field(default_factory=list)
    steps_completed: int = 0
    end_tick: int = 0
    end_reason: str = "in_progress"
    start_pose: CameraPose | None = None
    end_pose: CameraPose | None = None
    start_inv: dict[str, int] = field(default_factory=dict)
    end_inv: dict[str, int] = field(default_factory=dict)
    s2_grounded: dict[str, int] = field(default_factory=dict)
    s2_rejected: dict[str, int] = field(default_factory=dict)
    s2_explore: int = 0
    vis_sum: float = 0.0
    vis_count: int = 0

    def record_s2(self, grounded_label: str, *, rejected: bool = False, explored: bool = False) -> None:
        lbl = (grounded_label or "unknown").strip().lower()
        if rejected:
            self.s2_rejected[lbl] = self.s2_rejected.get(lbl, 0) + 1
        elif explored:
            self.s2_explore += 1
        elif lbl:
            self.s2_grounded[lbl] = self.s2_grounded.get(lbl, 0) + 1

    def record_visibility(self, vis: float | None) -> None:
        if vis is not None:
            self.vis_sum += float(vis)
            self.vis_count += 1

    def to_s3_text(self) -> str:
        if not self.steps_planned:
            return "Last chunk: (none yet)"
        elapsed = max(0, self.end_tick - self.start_tick)
        plan_s = " -> ".join(self.steps_planned)
        parts = [f"Last chunk ({elapsed}t, {self.steps_completed}/{len(self.steps_planned)} steps, status={self.end_reason}): [{plan_s}]"]

        # Pose & inventory deltas
        delta_bits: list[str] = []
        if self.start_pose is not None and self.end_pose is not None:
            dp = self.end_pose.pitch - self.start_pose.pitch
            dyaw = (self.end_pose.yaw - self.start_pose.yaw + 180.0) % 360.0 - 180.0
            dy = self.end_pose.y - self.start_pose.y
            dxz = math.hypot(self.end_pose.x - self.start_pose.x, self.end_pose.z - self.start_pose.z)
            delta_bits.append(f"dPitch={dp:+.0f}deg, dYaw={dyaw:+.0f}deg, dY={dy:+.1f}, dXZ={dxz:.1f}m")
        inv_changes = [
            f"{k}:{self.end_inv.get(k, 0) - self.start_inv.get(k, 0):+d}"
            for k in sorted(set(self.start_inv) | set(self.end_inv))
            if self.end_inv.get(k, 0) != self.start_inv.get(k, 0)
        ]
        delta_bits.append("dInv=" + (", ".join(inv_changes) if inv_changes else "none"))
        parts.append("  Outcome: " + " | ".join(delta_bits))

        # S2 grounding & ROCKET-3 visibility feedback
        s2_bits: list[str] = []
        if self.s2_grounded:
            s2_bits.append("grounded={" + ", ".join(f"{k}:{v}" for k, v in sorted(self.s2_grounded.items())) + "}")
        if self.s2_rejected:
            s2_bits.append("rejected_wrong_class={" + ", ".join(f"{k}:{v}" for k, v in sorted(self.s2_rejected.items())) + "}")
        if self.s2_explore:
            s2_bits.append(f"not_visible_explore={self.s2_explore}")
        if self.vis_count > 0:
            s2_bits.append(f"mean_vis={self.vis_sum / self.vis_count:.2f}")
        if s2_bits:
            parts.append("  S2/S1: " + ", ".join(s2_bits))
        return "\n".join(parts)


class StructuredMemory:
    """Working state + recent subtask outcomes + visual landmark snapshots."""

    def __init__(self, max_records: int = 8, max_landmarks: int = 6) -> None:
        self.records: collections.deque[SubtaskRecord] = collections.deque(maxlen=max_records)
        self.landmarks: collections.deque[LandmarkSnapshot] = collections.deque(maxlen=max_landmarks)
        self.tool_history: collections.deque[str] = collections.deque(maxlen=6)
        self.plan_state = PlanState()
        self.last_chunk_report: ChunkExecutionReport | None = None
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
        """Render concise working state, PlanState, recent subtasks, and ego-relative landmarks."""
        lines: list[str] = []
        ws = self.working_state
        pos = ws.get("position_xyz")
        pos_str = f"({pos[0]:.1f}, {pos[1]:.1f}, {pos[2]:.1f})" if pos is not None else "unknown"
        lines.append(
            f"Working state: active={ws.get('active_subtask')} target={ws.get('active_target') or 'none'} "
            f"| pos={pos_str} | last_trigger={ws.get('last_handoff_reason')}"
        )
        lines.append(self.plan_state.format_for_s3(current_pose=current_pose))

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

    def format_for_s3(self, current_pose: CameraPose | None = None) -> str:
        """Render high-signal strategic context for S3 (PlanState + Last Chunk Report + tools)."""
        lines: list[str] = [self.plan_state.format_for_s3(current_pose=current_pose)]
        if self.last_chunk_report is not None:
            lines.append(self.last_chunk_report.to_s3_text())
        if self.tool_history:
            lines.append("Recent tool calls:")
            for item in self.tool_history:
                lines.append(f"- {item}")
        return "\n".join(lines)

    def format_compact_for_local_s2(self, max_records: int = 2) -> str:
        """Ultra-compact recent subtask progress + stuck telemetry for fast local S2."""
        if not self.records:
            return "Recent: none"
        recent = list(self.records)[-max_records:]
        stuck_count = 0
        for r in reversed(self.records):
            has_gain = any(v > 0 for v in r.inv_delta.values())
            if (r.handoff_reason in ("pose_stall", "visibility_lost") or (r.displacement_m < 0.4 and not has_gain)) and r.outcome != "succeeded":
                stuck_count += 1
            else:
                break

        items: list[str] = []
        for r in recent:
            delta_str = ",".join(f"{k}:{v:+d}" for k, v in sorted(r.inv_delta.items()) if v != 0) or "0"
            items.append(
                f"{r.subtask_id}({r.target_label or r.interaction_type})->{r.outcome}"
                f"[{r.handoff_reason},disp={r.displacement_m:.1f}m,inv={delta_str}]"
            )
        suffix = f" | stuck={stuck_count}" if stuck_count > 0 else ""
        return "Recent: " + "; ".join(items) + suffix
