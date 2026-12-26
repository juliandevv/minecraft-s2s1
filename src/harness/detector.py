"""Policy-coupled StateDetector for System 1 -> System 2 handoffs.

Contract-driven, HiSTEVE-aligned handoff triggers (no STEVE-1 heuristic stall checks):
1. ``inventory_gain``: target cluster harvested (when ``"inventory_gain"`` is in the
   active ``SubtaskSpec.progress_signals``; latched once per subtask).
2. ``budget_expired``: subtask tick budget reached (latched once per subtask).
3. ``visibility_lost`` / ``visibility_drop``: policy-coupled target visibility
   from ``PolicyContext.visibility`` (when ``"visibility_lost"`` is in
   ``SubtaskSpec.failure_signatures`` and a target mask is active).
4. ``value_drop``: policy-coupled critic collapse from ``PolicyContext.value``
   (when ``val_drop_delta > 0`` and ``"value_stagnation"`` is in
   ``SubtaskSpec.failure_signatures``).
"""

from __future__ import annotations

import collections
import math
from dataclasses import dataclass, field

from .interfaces import HandoffSignal, PolicyContext
from .subtasks import SubtaskSpec, get_subtask


@dataclass
class DetectorConfig:
    vis_low_threshold: float = 0.15
    vis_low_ticks: int = 50
    vis_drop_delta: float = 0.45
    vis_drop_sustain_ticks: int = 12
    val_drop_delta: float = 0.75
    val_drop_sustain_ticks: int = 30
    val_trend_window_ticks: int = 40
    cooldown_ticks: int = 40
    min_ticks_before_failure: int = 40
    min_inv_gain_for_handoff: int = 1


@dataclass
class StepObservation:
    """Environment-agnostic per-tick telemetry consumed by ``StateDetector``."""

    tick: int
    position_xyz: tuple[float, float, float] | None = None
    inventory_counts: dict[str, int] = field(default_factory=dict)
    attack_active: bool = False
    policy_ctx: PolicyContext | None = None


def _inv_delta_positive(start_counts: dict[str, int], cur_counts: dict[str, int]) -> dict[str, int]:
    """Return items whose count increased since subtask start."""
    gains: dict[str, int] = {}
    for item, qty in cur_counts.items():
        diff = qty - start_counts.get(item, 0)
        if diff > 0:
            gains[item] = diff
    return gains


def _xz_distance(a: tuple[float, float, float], b: tuple[float, float, float]) -> float:
    return math.hypot(a[0] - b[0], a[2] - b[2])


class StateDetector:
    """Monitors System 1 execution and emits ``HandoffSignal`` when System 2 should replan."""

    def __init__(self, config: DetectorConfig | None = None) -> None:
        self.cfg = config or DetectorConfig()
        self.subtask_id: str = "explore_for"
        self.subtask_spec: SubtaskSpec = get_subtask("explore_for")
        self.subtask_start_tick: int = 0
        self.budget_ticks: int = 160
        self.has_target_mask: bool = False
        self.start_inventory: dict[str, int] = {}
        self.last_handoff_tick: int = -10_000

        self._start_pos: tuple[float, float, float] | None = None
        self._last_pos: tuple[float, float, float] | None = None
        self._vis_low_streak: int = 0
        self._vis_peak: float = 0.0
        self._vis_drop_streak: int = 0
        self._val_history: collections.deque[float] = collections.deque(
            maxlen=max(4, int(self.cfg.val_trend_window_ticks))
        )
        self._val_peak: float | None = None
        self._val_drop_streak: int = 0
        self._completion_fired: bool = False
        self._budget_fired: bool = False

    def reset_subtask(
        self,
        tick: int,
        subtask_id: str,
        budget_ticks: int,
        initial_inventory: dict[str, int] | None = None,
        has_target_mask: bool = False,
        subtask_spec: SubtaskSpec | None = None,
    ) -> None:
        self.subtask_id = subtask_id
        self.subtask_spec = subtask_spec if subtask_spec is not None else get_subtask(subtask_id)
        self.subtask_start_tick = tick
        self.budget_ticks = max(20, int(budget_ticks))
        self.has_target_mask = bool(has_target_mask)
        self.start_inventory = dict(initial_inventory or {})
        self._start_pos = None
        self._last_pos = None
        self._vis_low_streak = 0
        self._vis_peak = 0.0
        self._vis_drop_streak = 0
        self._val_history.clear()
        self._val_peak = None
        self._val_drop_streak = 0
        self._completion_fired = False
        self._budget_fired = False

    def current_displacement(self) -> float:
        if self._start_pos is None or self._last_pos is None:
            return 0.0
        return _xz_distance(self._start_pos, self._last_pos)

    def value_trend(self) -> float | None:
        """Return rolling critic value delta (recent mean minus earliest mean), or ``None``."""
        if len(self._val_history) < 4:
            return None
        vals = list(self._val_history)
        k = max(1, len(vals) // 4)
        early = sum(vals[:k]) / k
        late = sum(vals[-k:]) / k
        return late - early

    def format_policy_summary(self, policy_ctx: PolicyContext | None) -> str:
        """Format compact S1 telemetry with rolling value trend and visibility peak for S2."""
        if policy_ctx is None:
            return ""
        parts: list[str] = []
        if policy_ctx.value is not None:
            trend = self.value_trend()
            if trend is not None:
                parts.append(f"vpred={policy_ctx.value:+.3f} (trend {trend:+.2f})")
            else:
                parts.append(f"vpred={policy_ctx.value:+.3f}")
        if policy_ctx.visibility is not None:
            parts.append(f"target_visibility={policy_ctx.visibility:.3f} (peak {self._vis_peak:.2f})")
        return ", ".join(parts)

    def update(self, obs: StepObservation) -> HandoffSignal:
        tick = obs.tick
        elapsed = tick - self.subtask_start_tick
        gains = _inv_delta_positive(self.start_inventory, obs.inventory_counts)

        if obs.position_xyz is not None:
            if self._start_pos is None:
                self._start_pos = obs.position_xyz
            self._last_pos = obs.position_xyz

        vis: float | None = None
        val: float | None = None
        if obs.policy_ctx is not None:
            if obs.policy_ctx.visibility is not None:
                vis = obs.policy_ctx.visibility
                if vis > self._vis_peak:
                    self._vis_peak = vis
                if vis < self.cfg.vis_low_threshold:
                    self._vis_low_streak += 1
                else:
                    self._vis_low_streak = 0
                if self._vis_peak >= 0.55 and (self._vis_peak - vis) >= self.cfg.vis_drop_delta:
                    self._vis_drop_streak += 1
                else:
                    self._vis_drop_streak = 0

            if obs.policy_ctx.value is not None:
                val = obs.policy_ctx.value
                self._val_history.append(val)
                if self._val_peak is None or val > self._val_peak:
                    self._val_peak = val
                if (
                    self.cfg.val_drop_delta > 0.0
                    and self._val_peak is not None
                    and (self._val_peak - val) >= self.cfg.val_drop_delta
                ):
                    self._val_drop_streak += 1
                else:
                    self._val_drop_streak = 0

        progress_signals = self.subtask_spec.progress_signals
        failure_signatures = self.subtask_spec.failure_signatures

        # 1. Completion trigger: inventory gain when declared in subtask contract
        total_gain_qty = sum(gains.values())
        if (
            total_gain_qty >= self.cfg.min_inv_gain_for_handoff
            and not self._completion_fired
            and "inventory_gain" in progress_signals
        ):
            self._completion_fired = True
            self.last_handoff_tick = tick
            return HandoffSignal(
                should_handoff=True,
                reason="inventory_gain",
                score=1.0,
                details={"gains": gains, "total_gain": total_gain_qty, "elapsed": elapsed},
            )

        # 2. Budget expiry (fires once per subtask)
        if elapsed >= self.budget_ticks and not self._budget_fired:
            self._budget_fired = True
            self.last_handoff_tick = tick
            return HandoffSignal(
                should_handoff=True,
                reason="budget_expired",
                score=1.0,
                details={"elapsed": elapsed, "budget": self.budget_ticks},
            )

        # Respect warmup and cooldown before firing policy-coupled failure handoffs
        if elapsed < self.cfg.min_ticks_before_failure:
            return HandoffSignal(should_handoff=False, reason="warmup", score=0.0)
        if (tick - self.last_handoff_tick) < self.cfg.cooldown_ticks:
            return HandoffSignal(should_handoff=False, reason="cooldown", score=0.0)

        # 3. Policy-coupled visibility lost / dropped (when contract watches visibility_lost)
        if self.has_target_mask and vis is not None and "visibility_lost" in failure_signatures:
            if self._vis_low_streak >= self.cfg.vis_low_ticks:
                self.last_handoff_tick = tick
                return HandoffSignal(
                    should_handoff=True,
                    reason="visibility_lost",
                    score=1.0 - vis,
                    details={"visibility": round(vis, 3), "low_streak": self._vis_low_streak},
                )
            if self._vis_drop_streak >= self.cfg.vis_drop_sustain_ticks:
                self.last_handoff_tick = tick
                return HandoffSignal(
                    should_handoff=True,
                    reason="visibility_drop",
                    score=round(self._vis_peak - vis, 3),
                    details={"visibility": round(vis, 3), "peak": round(self._vis_peak, 3)},
                )

        # 4. Policy-coupled critic value collapse (when contract watches value_stagnation)
        if (
            self.has_target_mask
            and val is not None
            and self.cfg.val_drop_delta > 0.0
            and "value_stagnation" in failure_signatures
            and self._val_drop_streak >= self.cfg.val_drop_sustain_ticks
        ):
            self.last_handoff_tick = tick
            drop = (self._val_peak - val) if self._val_peak is not None else 0.0
            return HandoffSignal(
                should_handoff=True,
                reason="value_drop",
                score=round(drop, 3),
                details={
                    "value": round(val, 3),
                    "peak": round(self._val_peak, 3) if self._val_peak is not None else None,
                    "drop_streak": self._val_drop_streak,
                },
            )

        return HandoffSignal(should_handoff=False, reason="ok", score=0.0)
