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
    val_drop_delta: float = 0.45
    val_drop_sustain_ticks: int = 30
    val_trend_window_ticks: int = 40
    stall_window_ticks: int = 40
    stall_min_disp_m: float = 0.35
    stall_inv_suppress_ticks: int = 40
    hazard_health_drop: float = 1.0
    hazard_water_ticks: int = 30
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
    health: float | None = None
    in_water: bool = False
    air: float | None = None
    pitch_deg: float | None = None


_LOG_KEYWORDS = ("log", "wood", "tree", "trunk", "oak", "birch", "spruce", "jungle", "acacia", "dark_oak")
_STONE_KEYWORDS = ("stone", "cobble", "rock", "cliff", "cave")
_ORE_KEYWORDS = ("coal", "iron", "gold", "diamond", "copper", "redstone", "lapis", "emerald", "ore")
_MOB_KEYWORDS = ("sheep", "cow", "pig", "chicken", "wool", "beef", "pork", "leather", "feather", "mutton", "mob", "animal", "meat", "food")
_MOB_DROP_ITEMS = ("wool", "beef", "porkchop", "mutton", "chicken", "leather", "feather", "egg", "rabbit", "bone", "string", "rotten_flesh", "meat")
_UNIVERSAL_JUNK = frozenset({"wheat_seeds", "seeds", "stick", "apple", "grass", "tall_grass", "flint"})


def _is_junk_item(item: str) -> bool:
    low = item.lower()
    return low in _UNIVERSAL_JUNK or low.endswith("_sapling") or low == "sapling" or low.endswith("_seeds")


def _relevant_inventory_gains(
    gains: dict[str, int],
    target_label: str,
    target_hint: str,
    default_threshold: int,
) -> tuple[dict[str, int], int]:
    """Filter ``gains`` by target relevance and return ``(relevant_gains, required_qty)``.

    When neither ``target_label`` nor ``target_hint`` is specified, preserves
    legacy behavior (all gains count toward ``default_threshold``).
    """
    if not gains:
        return {}, default_threshold

    target_text = f"{target_label} {target_hint}".strip().lower()
    if not target_text:
        return dict(gains), default_threshold

    # 1. Ores (check before stone so "iron_ore" uses threshold 1)
    if any(k in target_text for k in _ORE_KEYWORDS):
        rel = {
            item: qty
            for item, qty in gains.items()
            if any(k in item.lower() for k in ("ore", "coal", "raw_", "diamond", "emerald", "redstone", "lapis", "iron", "gold", "copper"))
        }
        return rel, 1

    # 2. Mob drops / hunting
    if any(k in target_text for k in _MOB_KEYWORDS):
        rel = {
            item: qty
            for item, qty in gains.items()
            if any(k in item.lower() for k in _MOB_DROP_ITEMS)
        }
        return rel, 1

    # 3. Logs / trees (ignore seeds, saplings, sticks, dirt, gravel)
    if any(k in target_text for k in _LOG_KEYWORDS):
        rel = {
            item: qty
            for item, qty in gains.items()
            if ("log" in item.lower() or "wood" in item.lower()) and not _is_junk_item(item)
        }
        return rel, 2

    # 4. Stone / cobblestone (ignore dirt, gravel, sand, flint, seeds, saplings)
    if any(k in target_text for k in _STONE_KEYWORDS):
        rel = {
            item: qty
            for item, qty in gains.items()
            if any(k in item.lower() for k in ("cobblestone", "stone", "coal", "ore", "iron"))
            and not _is_junk_item(item)
        }
        return rel, 2

    # 5. Direct token match against target_text (e.g. crafted items, sand, dirt when explicitly requested)
    tokens = [tok for tok in target_text.replace("_", " ").split() if len(tok) >= 3]
    direct = {
        item: qty
        for item, qty in gains.items()
        if any(tok in item.lower() for tok in tokens)
    }
    if direct:
        return direct, 1

    # 6. Fallback: ignore universal junk unless explicitly targeted, use default_threshold
    non_junk = {item: qty for item, qty in gains.items() if not _is_junk_item(item)}
    return non_junk, default_threshold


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


def _xyz_distance(a: tuple[float, float, float], b: tuple[float, float, float]) -> float:
    return math.sqrt((a[0] - b[0]) ** 2 + (a[1] - b[1]) ** 2 + (a[2] - b[2]) ** 2)


class StateDetector:
    """Monitors System 1 execution and emits ``HandoffSignal`` when System 2 should replan."""

    def __init__(self, config: DetectorConfig | None = None) -> None:
        self.cfg = config or DetectorConfig()
        self.subtask_id: str = "explore_for"
        self.subtask_spec: SubtaskSpec = get_subtask("explore_for")
        self.subtask_start_tick: int = 0
        self.budget_ticks: int = 160
        self.has_target_mask: bool = False
        self.target_label: str = ""
        self.target_hint: str = ""
        self.start_inventory: dict[str, int] = {}
        self.last_handoff_tick: int = -10_000

        self._start_pos: tuple[float, float, float] | None = None
        self._last_pos: tuple[float, float, float] | None = None
        self._pos_history: collections.deque[tuple[int, tuple[float, float, float]]] = collections.deque(
            maxlen=max(4, int(self.cfg.stall_window_ticks) + 2)
        )
        self._prev_inv_counts: dict[str, int] = {}
        self._last_inv_gain_tick: int = -10_000
        self._last_health: float | None = None
        self._water_streak: int = 0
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
        target_label: str = "",
        target_hint: str = "",
    ) -> None:
        self.subtask_id = subtask_id
        self.subtask_spec = subtask_spec if subtask_spec is not None else get_subtask(subtask_id)
        self.subtask_start_tick = tick
        self.budget_ticks = max(6, int(budget_ticks))
        self.has_target_mask = bool(has_target_mask)
        self.target_label = (target_label or "").strip().lower()
        self.target_hint = (target_hint or "").strip().lower()
        self.start_inventory = dict(initial_inventory or {})
        self._prev_inv_counts = dict(self.start_inventory)
        self._last_inv_gain_tick = -10_000
        self._start_pos = None
        self._last_pos = None
        self._pos_history.clear()
        self._water_streak = 0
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

        # Track most recent tick with any positive inventory change (suppresses false pose_stall while harvesting)
        if _inv_delta_positive(self._prev_inv_counts, obs.inventory_counts):
            self._last_inv_gain_tick = tick
        self._prev_inv_counts = dict(obs.inventory_counts)

        if obs.position_xyz is not None:
            if self._start_pos is None:
                self._start_pos = obs.position_xyz
            self._last_pos = obs.position_xyz
            self._pos_history.append((tick, obs.position_xyz))

        # 0. Urgent hazard trigger (health drop or stuck in water; fail-safe if telemetry absent)
        hazard_cooldown_ok = (tick - self.last_handoff_tick) >= min(20, self.cfg.cooldown_ticks)
        if obs.health is not None:
            if (
                self._last_health is not None
                and (self._last_health - obs.health) >= self.cfg.hazard_health_drop
                and hazard_cooldown_ok
            ):
                prev_hp = self._last_health
                self._last_health = obs.health
                self.last_handoff_tick = tick
                return HandoffSignal(
                    should_handoff=True,
                    reason="hazard",
                    score=1.0,
                    details={"hazard": "health_drop", "prev_health": round(prev_hp, 2), "health": round(obs.health, 2)},
                )
            self._last_health = obs.health

        if self.subtask_id != "swim_escape" and self.cfg.hazard_water_ticks > 0:
            underwater = bool(obs.in_water) or (obs.air is not None and obs.air < 290.0)
            if underwater:
                self._water_streak += 1
            else:
                self._water_streak = 0
            if self._water_streak >= self.cfg.hazard_water_ticks and hazard_cooldown_ok:
                streak = self._water_streak
                self._water_streak = 0
                self.last_handoff_tick = tick
                return HandoffSignal(
                    should_handoff=True,
                    reason="hazard",
                    score=1.0,
                    details={"hazard": "stuck_in_water", "water_streak": streak, "air": obs.air},
                )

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

        # 1. Completion trigger: target-aware inventory gain when declared in subtask contract
        rel_gains, required_qty = _relevant_inventory_gains(
            gains,
            target_label=self.target_label,
            target_hint=self.target_hint,
            default_threshold=self.cfg.min_inv_gain_for_handoff,
        )
        total_rel_qty = sum(rel_gains.values())
        if (
            total_rel_qty >= required_qty
            and not self._completion_fired
            and "inventory_gain" in progress_signals
        ):
            self._completion_fired = True
            self.last_handoff_tick = tick
            return HandoffSignal(
                should_handoff=True,
                reason="inventory_gain",
                score=1.0,
                details={
                    "gains": rel_gains,
                    "all_gains": gains,
                    "total_gain": total_rel_qty,
                    "required_gain": required_qty,
                    "elapsed": elapsed,
                },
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

        # Respect warmup and cooldown before firing failure handoffs
        if elapsed < self.cfg.min_ticks_before_failure:
            return HandoffSignal(should_handoff=False, reason="warmup", score=0.0)
        if (tick - self.last_handoff_tick) < self.cfg.cooldown_ticks:
            return HandoffSignal(should_handoff=False, reason="cooldown", score=0.0)

        # 3. Sliding-window pose_stall (non-ego movement/mining subtasks; suppressed by recent inv gain or active visible mining)
        if (
            not self.subtask_spec.is_ego_primitive
            and "pose_stall" in failure_signatures
            and self.cfg.stall_window_ticks > 0
            and self.cfg.stall_min_disp_m > 0.0
            and len(self._pos_history) >= 2
            and (tick - self._last_inv_gain_tick) >= self.cfg.stall_inv_suppress_ticks
        ):
            actively_mining_visible = (
                self.subtask_id == "acquire_resource"
                and obs.attack_active
                and (vis is None or vis >= 0.5)
            )
            if not actively_mining_visible:
                oldest_tick, oldest_pos = self._pos_history[0]
                if (tick - oldest_tick) >= self.cfg.stall_window_ticks and self._last_pos is not None:
                    win_disp = _xyz_distance(oldest_pos, self._last_pos)
                    if win_disp < self.cfg.stall_min_disp_m:
                        self.last_handoff_tick = tick
                        self._pos_history.clear()
                        return HandoffSignal(
                            should_handoff=True,
                            reason="pose_stall",
                            score=round(1.0 - min(1.0, win_disp / max(1e-6, self.cfg.stall_min_disp_m)), 3),
                            details={
                                "window_ticks": tick - oldest_tick,
                                "disp_m": round(win_disp, 3),
                                "min_disp_m": self.cfg.stall_min_disp_m,
                            },
                        )

        # 4. Policy-coupled visibility lost / dropped (when contract watches visibility_lost)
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
