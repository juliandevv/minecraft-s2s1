"""Thread-safe async S3 <-> S2 <-> S1 bridge and synchronization helpers.

Environment- and framework-agnostic (no torch/av/minestudio imports) so it can
be unit-tested on CPU-only machines.
"""

from __future__ import annotations

import collections
import threading
from typing import Any

import numpy as np

from .geometry import CameraPose
from .interfaces import PolicyContext
from .memory import StructuredMemory

# Hard triggers pause S1 under RTC-inspired `soft_replan_no_pause=True`;
# soft proactive triggers (poll, budget_expired, visibility_drop, value_drop,
# inventory_gain) let S1 keep executing smoothly while S2 computes in background.
HARD_REPLAN_TRIGGERS: frozenset[str] = frozenset(
    {"init", "visibility_lost", "pose_stall", "s3_directive_update", "hazard"}
)


def should_pause_on_trigger(
    reason: str,
    pause_on_replan: bool,
    soft_replan_no_pause: bool,
) -> bool:
    """Return True if S1 should hold still while S2 computes for ``reason``."""
    if not pause_on_replan:
        return False
    if soft_replan_no_pause:
        return reason in HARD_REPLAN_TRIGGERS
    return reason != "budget_expired"


def should_wake_s2_on_s3(
    prev_directive: str,
    prev_hint: str,
    new_directive: str,
    new_hint: str,
    any_tool_ok: bool = False,
) -> bool:
    """Return True if an S3 strategic update should interrupt S2/S1 immediately.

    Fires when:
    - A crafting/equip tool succeeded (`any_tool_ok=True`), OR
    - S3 sets the FIRST non-empty `target_hint` (previously empty) OR changes
      `target_hint` to a different target class, OR
    - `prev_hint` was empty and S3 sets a new non-empty `tactical_directive`
      different from the initial goal string.
    Does NOT fire on mere directive rewording when `target_hint` is unchanged
    (preventing S2<->S3 ping-pong loops).
    """
    if any_tool_ok:
        return True
    old_h = (prev_hint or "").strip().lower()
    new_h = (new_hint or "").strip().lower()
    if new_h and new_h != old_h:
        return True
    old_d = (prev_directive or "").strip().lower()
    new_d = (new_directive or "").strip().lower()
    if not old_h and new_d and new_d != old_d:
        return True
    return False


class StallUnstickReflex:
    """Deterministic subsumption-style unstick cycle triggered on ``pose_stall``."""

    CYCLE: tuple[str, ...] = ("jump_forward", "back_up", "turn_right", "jump_forward")

    def __init__(self) -> None:
        self.streak: int = 0

    def next_primitive(self) -> str:
        prim = self.CYCLE[self.streak % len(self.CYCLE)]
        self.streak += 1
        return prim

    def reset(self) -> None:
        self.streak = 0


_RAW_LOG_KEYS: tuple[str, ...] = (
    "oak_log",
    "birch_log",
    "spruce_log",
    "jungle_log",
    "acacia_log",
    "dark_oak_log",
)


_RAW_PLANK_KEYS: tuple[str, ...] = (
    "oak_planks",
    "birch_planks",
    "spruce_planks",
    "jungle_planks",
    "acacia_planks",
    "dark_oak_planks",
)


def check_s3_wake_on_inv(
    watches: list[tuple[str, int]],
    inv_counts: dict[str, int],
) -> str | None:
    """Return the first ``item>=count`` watch satisfied by ``inv_counts``, or ``None``.

    Supports ``#logs`` (sum of all wood log types), ``#planks`` (sum of all plank
    types), and exact item names (e.g. ``cobblestone``, ``oak_log``).
    """
    for raw_item, raw_target in watches:
        item = (raw_item or "").strip().lower()
        target = int(raw_target or 0)
        if not item or target <= 0:
            continue
        if item in ("#logs", "logs", "log", "wood_log"):
            have = sum(inv_counts.get(k, 0) for k in _RAW_LOG_KEYS)
        elif item in ("#planks", "planks"):
            have = sum(inv_counts.get(k, 0) for k in _RAW_PLANK_KEYS)
        else:
            have = int(inv_counts.get(item, 0))
        if have >= target:
            return f"{item}>={target}"
    return None


def check_raw_material_wake(
    inv_counts: dict[str, int],
    last_wake_ticks: dict[str, int],
    tick: int,
    debounce_ticks: int = 120,
) -> str | None:
    """Return a milestone key if raw materials crossed a craft/smelt threshold (debounced)."""
    total_logs = sum(inv_counts.get(k, 0) for k in _RAW_LOG_KEYS)
    has_wood_or_better_pick = any(
        inv_counts.get(k, 0) > 0 for k in ("wooden_pickaxe", "stone_pickaxe", "iron_pickaxe")
    )
    has_stone_or_better_pick = any(
        inv_counts.get(k, 0) > 0 for k in ("stone_pickaxe", "iron_pickaxe")
    )

    candidates: list[tuple[str, bool]] = [
        ("logs_for_wood_pick", total_logs >= 3 and not has_wood_or_better_pick),
        ("cobble_for_stone_pick", inv_counts.get("cobblestone", 0) >= 3 and not has_stone_or_better_pick),
        ("cobble_for_furnace", inv_counts.get("cobblestone", 0) >= 8 and inv_counts.get("furnace", 0) <= 0),
        (
            "mutton_for_smelt",
            inv_counts.get("mutton", 0) >= 1
            and inv_counts.get("furnace", 0) >= 1
            and inv_counts.get("cooked_mutton", 0) <= 0,
        ),
    ]
    for key, ready in candidates:
        if ready and (tick - last_wake_ticks.get(key, -10_000)) >= debounce_ticks:
            last_wake_ticks[key] = tick
            return key
    return None


def should_skip_duplicate_s3_tools(
    tick: int,
    last_s3_tool_tick: int,
    cooldown_ticks: int = 20,
) -> bool:
    """Guard against duplicate in-flight S3 tool batches arriving within ``cooldown_ticks``."""
    return (tick - last_s3_tool_tick) < cooldown_ticks


class HarnessBridge:
    """Thread-safe bridge between the 20 Hz System 1 loop and async S2/S3 workers."""

    def __init__(self, memory: StructuredMemory, s3_history_interval_ticks: int = 60) -> None:
        self.lock = threading.Lock()
        self.replan_event = threading.Event()
        self.s3_replan_event = threading.Event()
        self.stop_event = threading.Event()

        self.memory = memory
        self.s3_history_interval_ticks: int = max(10, int(s3_history_interval_ticks))
        self.current_tick: int = 0
        self.subtask_start_tick: int = 0
        self.replan_gen: int = 0
        self.latest_frame: np.ndarray | None = None
        self.latest_pose: CameraPose | None = None
        self.frame_history: list[tuple[int, np.ndarray]] = []
        self.s3_frame_history: list[tuple[int, np.ndarray, CameraPose | None]] = []
        self.latest_inv_summary: str = "empty"
        self.latest_craftable: str = ""
        self.latest_proprioception: str = ""
        self.latest_policy_summary: str = ""
        self.pending_reason: str = "init"
        self.s3_pending_reason: str = "init"
        self.last_s3_escalate_tick: int = -10_000
        self.consecutive_s2_grounding_misses: int = 0
        self.current_directive: str = ""
        self.current_target_hint: str = ""

        self.pending_decision: tuple[Any, np.ndarray, CameraPose | None, int] | None = None
        self.pending_s3_decision: Any | None = None
        self.pending_er_decision: tuple[Any, str, np.ndarray, CameraPose | None, int] | None = None
        self._frame_ring: collections.OrderedDict[str, tuple[int, np.ndarray, CameraPose | None]] = (
            collections.OrderedDict()
        )
        self._max_frame_ring: int = 24
        self._pending_tool_req: tuple[list[str], threading.Event, dict[str, Any]] | None = None
        self.events: list[dict[str, Any]] = []

    def update_snapshot(
        self,
        tick: int,
        frame: np.ndarray,
        inv_summary: str,
        policy_ctx: PolicyContext | None = None,
        pose: CameraPose | None = None,
        craftable_text: str = "",
        proprioception_text: str = "",
        policy_summary: str = "",
    ) -> None:
        with self.lock:
            self.current_tick = tick
            self.latest_frame = frame
            self.latest_pose = pose
            if not self.frame_history or (tick - self.frame_history[-1][0]) >= 25:
                self.frame_history.append((tick, frame.copy()))
                if len(self.frame_history) > 4:
                    self.frame_history.pop(0)
            if not self.s3_frame_history or (tick - self.s3_frame_history[-1][0]) >= self.s3_history_interval_ticks:
                self.s3_frame_history.append((tick, frame.copy(), pose))
                if len(self.s3_frame_history) > 5:
                    self.s3_frame_history.pop(0)
            self.latest_inv_summary = inv_summary
            self.latest_craftable = craftable_text
            self.latest_proprioception = proprioception_text
            if policy_summary:
                self.latest_policy_summary = policy_summary
            elif policy_ctx is not None and (policy_ctx.value is not None or policy_ctx.visibility is not None):
                v_str = f"{policy_ctx.value:.3f}" if policy_ctx.value is not None else "n/a"
                vis_str = f"{policy_ctx.visibility:.3f}" if policy_ctx.visibility is not None else "n/a"
                self.latest_policy_summary = f"vpred={v_str}, target_visibility={vis_str}"

    def request_replan(self, tick: int, reason: str, details: dict[str, Any] | None = None) -> int:
        """Increment generation counter, record trigger, and wake S2 worker. Returns new ``gen``."""
        with self.lock:
            self.replan_gen += 1
            gen = self.replan_gen
            self.pending_reason = reason
            self.memory.update_working_state(last_handoff_reason=reason)
            self.events.append(
                {"tick": tick, "type": "handoff_trigger", "reason": reason, "gen": gen, **(details or {})}
            )
        self.replan_event.set()
        return gen

    def read_for_s2(
        self,
    ) -> tuple[int, np.ndarray | None, CameraPose | None, list[np.ndarray], str, str, str, str, str, int, str, int]:
        with self.lock:
            frame = None if self.latest_frame is None else self.latest_frame.copy()
            pose = self.latest_pose
            hist = [f.copy() for t, f in self.frame_history if (self.current_tick - t) >= 20][-2:]
            reason = self.pending_reason
            self.pending_reason = "poll"
            gen = self.replan_gen
            return (
                self.current_tick,
                frame,
                pose,
                hist,
                self.latest_inv_summary,
                self.latest_craftable,
                self.latest_proprioception,
                self.memory.format_for_planner(current_pose=pose),
                reason,
                max(0, self.current_tick - self.subtask_start_tick),
                self.latest_policy_summary,
                gen,
            )

    def post_decision(
        self,
        tick: int,
        decision: Any | None,
        source_frame: np.ndarray,
        source_pose: CameraPose | None,
        meta: dict[str, Any],
        reason: str,
        gen: int = 0,
    ) -> None:
        with self.lock:
            evt: dict[str, Any] = {"tick": tick, "type": "s2_call", "trigger": reason, "gen": gen, **meta}
            if decision is not None:
                evt["decision"] = decision.model_dump()
                self.pending_decision = (decision, source_frame, source_pose, gen)
                rejected = bool(meta.get("grounding_rejected", False))
                explored = bool(meta.get("grounding_explored", False))
                grounded_lbl = str(meta.get("grounded_label") or getattr(decision, "target_label", "") or "")
                if rejected or explored:
                    self.consecutive_s2_grounding_misses += 1
                elif meta.get("point_yx") is not None:
                    self.consecutive_s2_grounding_misses = 0
                if self.memory.last_chunk_report is not None and (
                    rejected or explored or meta.get("point_yx") is not None
                ):
                    self.memory.last_chunk_report.record_s2(
                        grounded_lbl, rejected=rejected, explored=explored
                    )
            self.events.append(evt)

    def reset_s2_grounding_misses(self) -> None:
        with self.lock:
            self.consecutive_s2_grounding_misses = 0

    def consume_decision(self) -> tuple[Any, np.ndarray, CameraPose | None, int] | None:
        with self.lock:
            item = self.pending_decision
            self.pending_decision = None
            return item

    def set_directive(self, directive: str, target_hint: str = "") -> None:
        with self.lock:
            self.current_directive = directive
            self.current_target_hint = target_hint

    def get_directive(self) -> tuple[str, str]:
        with self.lock:
            return self.current_directive, self.current_target_hint

    def request_s3_replan(self, tick: int, reason: str) -> None:
        with self.lock:
            self.s3_pending_reason = reason
            self.events.append({"tick": tick, "type": "s3_trigger", "reason": reason})
        self.s3_replan_event.set()

    def try_escalate_s3(self, tick: int, cooldown_ticks: int = 200, reason: str = "s2_escalate") -> bool:
        """Thread-safely debounce and trigger an S2/detector -> S3 escalation."""
        with self.lock:
            if (tick - self.last_s3_escalate_tick) < cooldown_ticks:
                return False
            self.last_s3_escalate_tick = tick
        self.request_s3_replan(tick, reason)
        return True

    def read_for_local_s2(
        self,
    ) -> tuple[int, np.ndarray | None, CameraPose | None, str, str, str, str, int, str, int]:
        with self.lock:
            frame = None if self.latest_frame is None else self.latest_frame.copy()
            pose = self.latest_pose
            reason = self.pending_reason
            self.pending_reason = "poll"
            gen = self.replan_gen
            return (
                self.current_tick,
                frame,
                pose,
                self.latest_inv_summary,
                self.latest_proprioception,
                self.memory.format_compact_for_local_s2(max_records=2),
                reason,
                max(0, self.current_tick - self.subtask_start_tick),
                self.latest_policy_summary,
                gen,
            )

    def read_recent_frames(self, count: int = 1, min_age_ticks: int = 5) -> list[np.ndarray]:
        """Return up to ``count`` recent historical frames at least ``min_age_ticks`` old."""
        with self.lock:
            hist = [f.copy() for t, f in self.frame_history if (self.current_tick - t) >= min_age_ticks]
            return hist[-count:] if count > 0 else []

    def read_for_s3(
        self,
        history_count: int = 0,
    ) -> tuple[int, np.ndarray | None, list[tuple[int, np.ndarray, CameraPose | None]], str, str, str, str, str, str]:
        with self.lock:
            frame = None if self.latest_frame is None else self.latest_frame.copy()
            hist: list[tuple[int, np.ndarray, CameraPose | None]] = []
            if history_count > 0:
                min_age = max(10, self.s3_history_interval_ticks // 2)
                eligible = [
                    (self.current_tick - t, f.copy(), p)
                    for t, f, p in self.s3_frame_history
                    if (self.current_tick - t) >= min_age
                ]
                hist = eligible[-history_count:]
            reason = self.s3_pending_reason
            self.s3_pending_reason = "poll"
            return (
                self.current_tick,
                frame,
                hist,
                self.current_directive,
                self.latest_inv_summary,
                self.latest_craftable,
                self.latest_proprioception,
                self.memory.format_for_s3(current_pose=self.latest_pose),
                reason,
            )

    def post_s3_decision(
        self,
        tick: int,
        decision: Any | None,
        meta: dict[str, Any],
        reason: str,
    ) -> None:
        with self.lock:
            evt: dict[str, Any] = {"tick": tick, "type": "s3_call", "trigger": reason, **meta}
            if decision is not None:
                evt["decision"] = decision.model_dump()
                self.pending_s3_decision = decision
            self.events.append(evt)

    def consume_s3_decision(self) -> Any | None:
        with self.lock:
            dec = self.pending_s3_decision
            self.pending_s3_decision = None
            return dec

    def execute_tools_sync(self, commands: list[str], timeout_sec: float = 10.0) -> dict[str, Any]:
        """Request synchronous tool execution on the main simulator thread (for S3 native tools)."""
        cmds = [str(c).strip() for c in (commands or []) if isinstance(c, str) and str(c).strip()][:8]
        if not cmds:
            with self.lock:
                return {"results": [], "inventory": self.latest_inv_summary, "held": "unknown"}
        done_evt = threading.Event()
        result_box: dict[str, Any] = {}
        with self.lock:
            self._pending_tool_req = (cmds, done_evt, result_box)
        deadline = threading.Event()
        # Wait in short slices so stop_event interrupts cleanly
        waited = 0.0
        while waited < timeout_sec and not self.stop_event.is_set():
            if done_evt.wait(timeout=0.05):
                return result_box
            waited += 0.05
        return {"results": [{"cmd": c, "ok": False, "msg": "timeout_or_stopped"} for c in cmds], "inventory": self.latest_inv_summary, "held": "unknown"}

    def poll_tool_request(self) -> tuple[list[str], threading.Event, dict[str, Any]] | None:
        """Pop any pending main-thread tool execution request (non-blocking)."""
        with self.lock:
            req = self._pending_tool_req
            self._pending_tool_req = None
            return req

    def _register_frame_locked(
        self,
        tick: int,
        frame: np.ndarray,
        pose: CameraPose | None,
    ) -> str:
        fid = f"f{int(tick)}"
        if fid in self._frame_ring:
            self._frame_ring.move_to_end(fid)
        else:
            self._frame_ring[fid] = (int(tick), frame.copy(), pose)
            while len(self._frame_ring) > self._max_frame_ring:
                self._frame_ring.popitem(last=False)
        return fid

    def lookup_frame(self, frame_id: str) -> tuple[int, np.ndarray, CameraPose | None] | None:
        """Resolve a tagged ``frame_id`` (e.g. ``'f180'``) from the ring buffer."""
        with self.lock:
            entry = self._frame_ring.get(str(frame_id or "").strip())
            if entry is None:
                return None
            t, f, p = entry
            return (t, f.copy(), p)

    def read_for_er(
        self,
        history_count: int = 2,
    ) -> tuple[
        int,
        str,
        np.ndarray | None,
        CameraPose | None,
        list[tuple[str, int, np.ndarray, CameraPose | None]],
        str,
        str,
        str,
        str,
        int,
    ]:
        """Snapshot current + tagged rolling history frames into the ring buffer for ER 2."""
        with self.lock:
            if self.latest_frame is None:
                return (self.current_tick, "", None, None, [], self.latest_inv_summary, "", "", self.pending_reason, self.replan_gen)
            cur_frame = self.latest_frame.copy()
            cur_pose = self.latest_pose
            cur_fid = self._register_frame_locked(self.current_tick, cur_frame, cur_pose)

            tagged_hist: list[tuple[str, int, np.ndarray, CameraPose | None]] = []
            if history_count > 0:
                min_age = max(10, self.s3_history_interval_ticks // 2)
                eligible = [
                    (t, f, p)
                    for t, f, p in self.s3_frame_history
                    if (self.current_tick - t) >= min_age
                ][-history_count:]
                for ht, hf, hp in eligible:
                    hfid = self._register_frame_locked(ht, hf, hp)
                    tagged_hist.append((hfid, self.current_tick - ht, hf.copy(), hp))

            reason = self.pending_reason
            self.pending_reason = "poll"
            gen = self.replan_gen
            return (
                self.current_tick,
                cur_fid,
                cur_frame,
                cur_pose,
                tagged_hist,
                self.latest_inv_summary,
                self.latest_proprioception,
                self.memory.format_for_s3(current_pose=cur_pose),
                reason,
                gen,
            )

    def post_er_decision(
        self,
        tick: int,
        decision: Any | None,
        fallback_frame_id: str,
        fallback_frame: np.ndarray,
        fallback_pose: CameraPose | None,
        meta: dict[str, Any],
        reason: str,
        gen: int = 0,
    ) -> None:
        with self.lock:
            evt: dict[str, Any] = {"tick": tick, "type": "er_call", "trigger": reason, "gen": gen, **meta}
            if decision is not None:
                evt["decision"] = decision.model_dump()
                self.pending_er_decision = (decision, fallback_frame_id, fallback_frame, fallback_pose, gen)
            self.events.append(evt)

    def consume_er_decision(self) -> tuple[Any, str, np.ndarray, CameraPose | None, int] | None:
        with self.lock:
            item = self.pending_er_decision
            self.pending_er_decision = None
            return item
