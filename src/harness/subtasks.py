"""Capability-aware subtask catalog for the HiSTEVE-style harness.

Verified ROCKET-1/2/3 ``cross_view_obj_id`` mapping (from CraftJarvis/ROCKET-1
README, MineStudio ``SEG_RE_MAP``, and CraftJarvis/ROCKET-3 ``policy.py``):
- ``-1``: absent / null goal (maps to embedding index 0 via ``obj_id + 1``)
- ``0``:  Hunt     (approach animals/mobs and attack/kill)
- ``2``:  Mine     (approach and break/mine target block)
- ``3``:  Interact (approach and right-click/use target; ``SEG_RE_MAP[1] = 3``)
- ``4``:  Craft    (GUI cursor craft — handled deterministically by tools.py)
- ``5``:  Switch   (hotbar switch — handled deterministically by tools.py)
- ``6``:  Approach (navigate toward target without destructive action)
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

ActionMaskProfile = Literal["gathering", "navigation", "building", "combat"]

# Exact CraftJarvis ROCKET-1/2/3 cross_view_obj_id table.
INTERACTION_TYPE_TO_ID: dict[str, int] = {
    "none": -1,
    "explore": -1,
    "null": -1,
    "hunt": 0,
    "use": 3,        # MineStudio SEG_RE_MAP maps 1 -> 3 (interact)
    "mine": 2,
    "break": 2,
    "interact": 3,
    "place": 3,
    "craft": 4,
    "switch": 5,
    "approach": 6,
}


@dataclass(frozen=True)
class SubtaskSpec:
    """Declarative capability specification for one System 2 -> System 1 subtask."""

    subtask_id: str
    description: str
    interaction_type: str
    interaction_id: int
    action_mask_profile: ActionMaskProfile
    default_budget_ticks: int
    progress_signals: tuple[str, ...]
    failure_signatures: tuple[str, ...]
    completion_criterion: str
    requires_target_mask: bool = True
    is_ego_primitive: bool = False
    fallback_text_prompt: str = "chop trees"


SUBTASK_CATALOG: dict[str, SubtaskSpec] = {
    "explore_for": SubtaskSpec(
        subtask_id="explore_for",
        description="Walk or swivel toward a visible clearing, horizon, or left/right edge waypoint to locate targets.",
        interaction_type="approach",
        interaction_id=6,
        action_mask_profile="navigation",
        default_budget_ticks=140,
        progress_signals=("pose_displacement", "visual_novelty"),
        failure_signatures=("pose_stall", "budget_expired"),
        completion_criterion="target_visible_or_repositioned",
        requires_target_mask=True,
        fallback_text_prompt="climb up",
    ),
    "approach_target": SubtaskSpec(
        subtask_id="approach_target",
        description="Navigate toward a visible target point/region without mining it.",
        interaction_type="approach",
        interaction_id=6,
        action_mask_profile="navigation",
        default_budget_ticks=180,
        progress_signals=("pose_displacement", "target_visibility", "value_increase"),
        failure_signatures=("pose_stall", "visibility_lost", "value_stagnation", "budget_expired"),
        completion_criterion="reached_target_proximity",
        requires_target_mask=True,
        fallback_text_prompt="climb up",
    ),
    "acquire_resource": SubtaskSpec(
        subtask_id="acquire_resource",
        description="Approach and mine/harvest a visible resource block or small 2-3 block cluster (e.g. tree trunk, dirt patch, stone).",
        interaction_type="mine",
        interaction_id=2,
        action_mask_profile="gathering",
        default_budget_ticks=280,
        progress_signals=("inventory_gain", "target_visibility", "pose_displacement"),
        failure_signatures=("attack_lock_in", "pose_stall", "visibility_lost", "value_stagnation", "budget_expired"),
        completion_criterion="inventory_increased",
        requires_target_mask=True,
        fallback_text_prompt="chop trees",
    ),
    "hunt_target": SubtaskSpec(
        subtask_id="hunt_target",
        description="Pursue and attack a visible animal or mob target.",
        interaction_type="hunt",
        interaction_id=0,
        action_mask_profile="combat",
        default_budget_ticks=200,
        progress_signals=("inventory_gain", "target_visibility", "pose_displacement"),
        failure_signatures=("attack_lock_in", "pose_stall", "visibility_lost", "budget_expired"),
        completion_criterion="target_defeated_or_drop_collected",
        requires_target_mask=True,
        fallback_text_prompt="kill sheep",
    ),
    "interact_target": SubtaskSpec(
        subtask_id="interact_target",
        description="Approach and right-click/interact with a visible workstation, door, or chest.",
        interaction_type="interact",
        interaction_id=3,
        action_mask_profile="building",
        default_budget_ticks=140,
        progress_signals=("pose_displacement", "target_visibility"),
        failure_signatures=("pose_stall", "visibility_lost", "budget_expired"),
        completion_criterion="interaction_triggered",
        requires_target_mask=True,
        fallback_text_prompt="place dirt blocks",
    ),
    "place_block": SubtaskSpec(
        subtask_id="place_block",
        description="Place the currently held block at a visible target surface.",
        interaction_type="interact",
        interaction_id=3,
        action_mask_profile="building",
        default_budget_ticks=120,
        progress_signals=("inventory_delta", "target_visibility"),
        failure_signatures=("pose_stall", "budget_expired"),
        completion_criterion="block_placed",
        requires_target_mask=True,
        fallback_text_prompt="place dirt blocks",
    ),
    "swim_escape": SubtaskSpec(
        subtask_id="swim_escape",
        description="Swim upward and toward shore to escape water.",
        interaction_type="none",
        interaction_id=-1,
        action_mask_profile="navigation",
        default_budget_ticks=100,
        progress_signals=("pose_displacement",),
        failure_signatures=("pose_stall", "budget_expired"),
        completion_criterion="exited_water",
        requires_target_mask=False,
        fallback_text_prompt="swim",
    ),
    # Ego-centric reposition / escape ("home") primitives — robotics analog to retract_ee / rotate_base / tilt_cam
    "back_up": SubtaskSpec(
        subtask_id="back_up",
        description="Walk backward ~1.2s while leveling pitch to horizon (escape leaves, corners, or too-close walls).",
        interaction_type="none",
        interaction_id=-1,
        action_mask_profile="navigation",
        default_budget_ticks=26,
        progress_signals=("pose_displacement",),
        failure_signatures=("budget_expired",),
        completion_criterion="repositioned_clear",
        requires_target_mask=False,
        is_ego_primitive=True,
        fallback_text_prompt="climb up",
    ),
    "turn_left": SubtaskSpec(
        subtask_id="turn_left",
        description="Smoothly turn camera ~75 deg left while leveling pitch to scan new terrain.",
        interaction_type="none",
        interaction_id=-1,
        action_mask_profile="navigation",
        default_budget_ticks=18,
        progress_signals=("visual_novelty",),
        failure_signatures=("budget_expired",),
        completion_criterion="turned_left",
        requires_target_mask=False,
        is_ego_primitive=True,
        fallback_text_prompt="climb up",
    ),
    "turn_right": SubtaskSpec(
        subtask_id="turn_right",
        description="Smoothly turn camera ~75 deg right while leveling pitch to scan new terrain.",
        interaction_type="none",
        interaction_id=-1,
        action_mask_profile="navigation",
        default_budget_ticks=18,
        progress_signals=("visual_novelty",),
        failure_signatures=("budget_expired",),
        completion_criterion="turned_right",
        requires_target_mask=False,
        is_ego_primitive=True,
        fallback_text_prompt="climb up",
    ),
    "level_pitch": SubtaskSpec(
        subtask_id="level_pitch",
        description="Home camera pitch smoothly back to level horizon (0 deg) when looking too far up or down.",
        interaction_type="none",
        interaction_id=-1,
        action_mask_profile="navigation",
        default_budget_ticks=14,
        progress_signals=("pitch_leveled",),
        failure_signatures=("budget_expired",),
        completion_criterion="pitch_at_horizon",
        requires_target_mask=False,
        is_ego_primitive=True,
        fallback_text_prompt="climb up",
    ),
    "look_down": SubtaskSpec(
        subtask_id="look_down",
        description="Tilt camera downward (+55 deg) to inspect and mine dirt/stone blocks below feet.",
        interaction_type="none",
        interaction_id=-1,
        action_mask_profile="navigation",
        default_budget_ticks=14,
        progress_signals=("ground_visible",),
        failure_signatures=("budget_expired",),
        completion_criterion="looking_at_ground",
        requires_target_mask=False,
        is_ego_primitive=True,
        fallback_text_prompt="dig down",
    ),
    "jump_forward": SubtaskSpec(
        subtask_id="jump_forward",
        description="Jump forward ~0.8s while pitching slightly up to climb ledges, escape 1-block holes, or clear obstacles.",
        interaction_type="none",
        interaction_id=-1,
        action_mask_profile="navigation",
        default_budget_ticks=16,
        progress_signals=("pose_displacement",),
        failure_signatures=("budget_expired",),
        completion_criterion="cleared_obstacle",
        requires_target_mask=False,
        is_ego_primitive=True,
        fallback_text_prompt="climb up",
    ),
    "dig_down": SubtaskSpec(
        subtask_id="dig_down",
        description="Pitch down (~+82 deg) and continuously dig through dirt/grass to expose stone and mine cobblestone.",
        interaction_type="none",
        interaction_id=-1,
        action_mask_profile="gathering",
        default_budget_ticks=55,
        progress_signals=("inventory_gain",),
        failure_signatures=("budget_expired",),
        completion_criterion="stone_exposed_or_cobblestone_mined",
        requires_target_mask=False,
        is_ego_primitive=True,
        fallback_text_prompt="dig down",
    ),
    "staircase_out": SubtaskSpec(
        subtask_id="staircase_out",
        description="Carve a 1x2 staircase upward and walk/jump out of a deep mining pit back to the surface.",
        interaction_type="none",
        interaction_id=-1,
        action_mask_profile="gathering",
        default_budget_ticks=60,
        progress_signals=("pose_displacement",),
        failure_signatures=("budget_expired",),
        completion_criterion="climbed_out_of_pit",
        requires_target_mask=False,
        is_ego_primitive=True,
        fallback_text_prompt="climb up",
    ),
}

# ROCKET-3 empirically emits USE%=0% on interact_target / place_block; exclude from S2 catalogs unless opt-in.
DEAD_USE_SUBTASKS: frozenset[str] = frozenset({"interact_target", "place_block"})


def build_active_catalog(
    ego_primitives: bool = True,
    include_use_subtasks: bool = False,
    include_dig_down: bool = True,
) -> dict[str, SubtaskSpec]:
    """Filter ``SUBTASK_CATALOG`` for S2/local-S2 based on enabled capabilities."""
    out: dict[str, SubtaskSpec] = {}
    for k, spec in SUBTASK_CATALOG.items():
        if not ego_primitives and spec.is_ego_primitive:
            continue
        if not include_use_subtasks and k in DEAD_USE_SUBTASKS:
            continue
        if not include_dig_down and k == "dig_down":
            continue
        out[k] = spec
    return out


def get_subtask(subtask_id: str) -> SubtaskSpec:
    """Look up a ``SubtaskSpec`` by ID, defaulting to ``explore_for`` if unknown."""
    return SUBTASK_CATALOG.get(subtask_id, SUBTASK_CATALOG["explore_for"])


def resolve_interaction_id(interaction_type: str | None, subtask_id: str | None = None) -> int:
    """Resolve an interaction type string (or fallback subtask) to ROCKET ``obj_id``."""
    if interaction_type:
        key = interaction_type.strip().lower()
        if key in INTERACTION_TYPE_TO_ID:
            return INTERACTION_TYPE_TO_ID[key]
    if subtask_id and subtask_id in SUBTASK_CATALOG:
        return SUBTASK_CATALOG[subtask_id].interaction_id
    return -1
