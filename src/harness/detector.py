"""Policy-coupled + multi-signal StateDetector for System 1 -> System 2 handoffs.

Combines:
1. Inventory-gain completion trigger (for acquisition/hunting subtasks).
2. Subtask budget expiry.
3. Air-punching / attack lock-in (high attack rate with zero inventory delta).
4. Pose displacement stall (dXZ < min_displacement_m over window with zero inv delta).
5. Policy-coupled visibility drop / sustained low (from ``PolicyContext.visibility``).
6. Policy-coupled value stagnation (from ``PolicyContext.value``).
"""

from __future__ import annotations

import collections
import math
from dataclasses import dataclass, field

from .interfaces import HandoffSignal, PolicyContext


@dataclass
class DetectorConfig:
    pose_window_ticks: int = 80
    min_displacement_m: float = 1.0
    attack_window_ticks: int = 60
    attack_rate_threshold: float = 0.85
    vis_low_threshold: float = 0.15
    vis_low_ticks: int = 50
    vis_drop_delta: float = 0.45
    vis_drop_sustain_ticks: int = 12
    value_window_ticks: int = 80
    value_stagnation_eps: float = 0.05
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
        self.subtask_start_tick: int = 0
        self.budget_ticks: int = 160
        self.has_target_mask: bool = False
        self.start_inventory: dict[str, int] = {}
        self.last_handoff_tick: int = -10_000

        self._poses: collections.deque[tuple[int, tuple[float, float, float]]] = collections.deque()
        self._attacks: collections.deque[tuple[int, int]] = collections.deque()
        self._vis_history: collections.deque[tuple[int, float]] = collections.deque()
        self._val_history: collections.deque[tuple[int, float]] = collections.deque()
        self._vis_low_streak: int = 0
        self._vis_peak: float = 0.0
        self._vis_drop_streak: int = 0
        self._completion_fired: bool = False
        self._budget_fired: bool = False

    def reset_subtask(
        self,
        tick: int,
        subtask_id: str,
        budget_ticks: int,
        initial_inventory: dict[str, int] | None = None,
        has_target_mask: bool = False,
    ) -> None:
        self.subtask_id = subtask_id
        self.subtask_start_tick = tick
        self.budget_ticks = max(20, int(budget_ticks))
        self.has_target_mask = bool(has_target_mask)
        self.start_inventory = dict(initial_inventory or {})
        self._poses.clear()
        self._attacks.clear()
        self._vis_history.clear()
        self._val_history.clear()
        self._vis_low_streak = 0
        self._vis_peak = 0.0
        self._vis_drop_streak = 0
        self._completion_fired = False
        self._budget_fired = False

    def current_displacement(self) -> float:
        if len(self._poses) < 2:
            return 0.0
        return _xz_distance(self._poses[0][1], self._poses[-1][1])

    def update(self, obs: StepObservation) -> HandoffSignal:
        tick = obs.tick
        elapsed = tick - self.subtask_start_tick
        gains = _inv_delta_positive(self.start_inventory, obs.inventory_counts)
        inv_gained = bool(gains)

        # Record rolling histories
        if obs.position_xyz is not None:
            self._poses.append((tick, obs.position_xyz))
            while len(self._poses) > 2 and (tick - self._poses[0][0]) > self.cfg.pose_window_ticks:
                self._poses.popleft()

        self._attacks.append((tick, 1 if obs.attack_active else 0))
        while len(self._attacks) > 2 and (tick - self._attacks[0][0]) > self.cfg.attack_window_ticks:
            self._attacks.popleft()

        vis: float | None = None
        val: float | None = None
        if obs.policy_ctx is not None:
            vis = obs.policy_ctx.visibility
            val = obs.policy_ctx.value
            if vis is not None:
                self._vis_history.append((tick, vis))
                while len(self._vis_history) > 2 and (tick - self._vis_history[0][0]) > self.cfg.pose_window_ticks:
                    self._vis_history.popleft()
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
            if val is not None:
                self._val_history.append((tick, val))
                while len(self._val_history) > 2 and (tick - self._val_history[0][0]) > self.cfg.value_window_ticks:
                    self._val_history.popleft()

        # 1. Completion trigger: inventory gain during acquisition/hunting (fires once per subtask)
        total_gain_qty = sum(gains.values())
        if (
            total_gain_qty >= self.cfg.min_inv_gain_for_handoff
            and not self._completion_fired
            and self.subtask_id in ("acquire_resource", "hunt_target")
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

        # Respect warmup and cooldown before firing failure triggers
        if elapsed < self.cfg.min_ticks_before_failure:
            return HandoffSignal(should_handoff=False, reason="warmup", score=0.0)
        if (tick - self.last_handoff_tick) < self.cfg.cooldown_ticks:
            return HandoffSignal(should_handoff=False, reason="cooldown", score=0.0)

    # 3. Air-punching / attack lock-in
        # When policy reports high visibility + positive value during mining/hunting,
        # the agent is actively breaking a target block (bare-hand wood = 60 ticks);
        # require a much longer timeout (2.2x window) before declaring a lock-in.
        actively_engaged = (
            self.subtask_id in ("acquire_resource", "hunt_target")
            and self.has_target_mask
            and vis is not None
            and vis >= 0.55
            and (val is None or val > 0.0)
        )
        effective_attack_ticks = (
            int(self.cfg.attack_window_ticks * 2.2) if actively_engaged else self.cfg.attack_window_ticks
        )
        if not inv_gained and elapsed >= effective_attack_ticks and len(self._attacks) >= self.cfg.attack_window_ticks // 2:
            span = tick - self._attacks[0][0]
            if span >= self.cfg.attack_window_ticks - 2:
                attack_rate = sum(a for _, a in self._attacks) / float(len(self._attacks))
                if attack_rate > self.cfg.attack_rate_threshold:
                    self.last_handoff_tick = tick
                    return HandoffSignal(
                        should_handoff=True,
                        reason="attack_lock_in",
                        score=attack_rate,
                        details={"attack_rate": round(attack_rate, 3), "elapsed": elapsed, "engaged": actively_engaged},
                    )

        # 4. Pose displacement stall
        # Standing still while actively mining/attacking a visible target is expected
        # contact manipulation, NOT a navigation stall.
        dxz: float | None = None
        recent_attack_rate = (
            sum(a for _, a in self._attacks) / float(len(self._attacks)) if self._attacks else 0.0
        )
        suppress_pose_stall = actively_engaged and recent_attack_rate >= 0.35
        if not inv_gained and not suppress_pose_stall and len(self._poses) >= 2:
            span = tick - self._poses[0][0]
            if span >= self.cfg.pose_window_ticks - 2:
                dxz = _xz_distance(self._poses[0][1], self._poses[-1][1])
                if dxz < self.cfg.min_displacement_m:
                    self.last_handoff_tick = tick
                    return HandoffSignal(
                        should_handoff=True,
                        reason="pose_stall",
                        score=1.0 - min(1.0, dxz / max(1e-6, self.cfg.min_displacement_m)),
                        details={"dxz_m": round(dxz, 3), "window_ticks": span},
                    )

        # 5. Policy-coupled visibility lost (only meaningful when a target mask is active)
        if self.has_target_mask and vis is not None:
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

        # 6. Policy-coupled value stagnation (when also not making spatial/inventory progress)
        if not inv_gained and len(self._val_history) >= 10:
            v_span = tick - self._val_history[0][0]
            if v_span >= self.cfg.value_window_ticks - 2:
                vals = [v for _, v in self._val_history]
                v_range = max(vals) - min(vals)
                stagnant_pose = (dxz is None) or (dxz < self.cfg.min_displacement_m * 1.5)
                if v_range < self.cfg.value_stagnation_eps and stagnant_pose:
                    self.last_handoff_tick = tick
                    return HandoffSignal(
                        should_handoff=True,
                        reason="value_stagnation",
                        score=1.0 - min(1.0, v_range / max(1e-6, self.cfg.value_stagnation_eps)),
                        details={"v_range": round(v_range, 4), "v_last": round(vals[-1], 4)},
                    )

        return HandoffSignal(should_handoff=False, reason="ok", score=0.0)
