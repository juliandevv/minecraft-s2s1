"""Deterministic inventory, crafting, and hotbar tools for System 2 fallback commands.

Continuous visuomotor policies (STEVE-1) perform poorly on 2D crafting grids and
inventory UI. System 2 invokes these tools via its `fallback_command` field
(e.g., "craft:planks", "craft:wooden_pickaxe", "equip:dirt", "hotbar:1").

All crafting recipes verify actual inventory counts before executing Minecraft
slash commands via `sim.env.execute_cmd(...)` so the agent cannot conjure items
it has not gathered.
"""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
from typing import Any

LOG_TYPES = (
    "oak_log",
    "birch_log",
    "spruce_log",
    "jungle_log",
    "acacia_log",
    "dark_oak_log",
)

PLANK_TYPES = (
    "oak_planks",
    "birch_planks",
    "spruce_planks",
    "jungle_planks",
    "acacia_planks",
    "dark_oak_planks",
)


@dataclass(frozen=True)
class Recipe:
    """A crafting recipe with ingredient requirements (item or tag) and output."""

    name: str
    ingredients: tuple[tuple[str, int], ...]  # ("#logs" | "#planks" | item_id, count)
    output_item: str
    output_count: int
    requires_table: bool = False


RECIPES: dict[str, Recipe] = {
    "planks": Recipe("planks", (("#logs", 1),), "oak_planks", 4, requires_table=False),
    "sticks": Recipe("sticks", (("#planks", 2),), "stick", 4, requires_table=False),
    "crafting_table": Recipe("crafting_table", (("#planks", 4),), "crafting_table", 1, requires_table=False),
    "wooden_pickaxe": Recipe("wooden_pickaxe", (("#planks", 3), ("stick", 2)), "wooden_pickaxe", 1, requires_table=True),
    "wooden_axe": Recipe("wooden_axe", (("#planks", 3), ("stick", 2)), "wooden_axe", 1, requires_table=True),
    "wooden_sword": Recipe("wooden_sword", (("#planks", 2), ("stick", 1)), "wooden_sword", 1, requires_table=True),
    "wooden_shovel": Recipe("wooden_shovel", (("#planks", 1), ("stick", 2)), "wooden_shovel", 1, requires_table=True),
    "stone_pickaxe": Recipe("stone_pickaxe", (("cobblestone", 3), ("stick", 2)), "stone_pickaxe", 1, requires_table=True),
    "stone_axe": Recipe("stone_axe", (("cobblestone", 3), ("stick", 2)), "stone_axe", 1, requires_table=True),
    "stone_sword": Recipe("stone_sword", (("cobblestone", 2), ("stick", 1)), "stone_sword", 1, requires_table=True),
    "furnace": Recipe("furnace", (("cobblestone", 8),), "furnace", 1, requires_table=True),
    "torch": Recipe("torch", (("coal", 1), ("stick", 1)), "torch", 4, requires_table=False),
}

ALLOWED_FALLBACK_HELP = (
    "craft:planks, craft:sticks, craft:crafting_table, craft:wooden_pickaxe, "
    "craft:wooden_axe, craft:wooden_sword, craft:stone_pickaxe, craft:stone_axe, "
    "craft:furnace, craft:torch, equip:<item_name>, hotbar:<1-9>"
)


def parse_inventory(info: dict[str, Any]) -> dict[int, tuple[str, int]]:
    """Extract {slot_idx: (item_type, quantity)} from MineStudio `info`."""
    raw = info.get("inventory")
    if not raw:
        return {}
    slots: dict[int, tuple[str, int]] = {}
    if isinstance(raw, dict):
        for slot_key, entry in raw.items():
            if not isinstance(entry, dict):
                continue
            item = str(entry.get("type", "none"))
            qty = int(entry.get("quantity", 0))
            if item and item not in ("none", "air") and qty > 0:
                try:
                    slot_idx = int(slot_key)
                except (TypeError, ValueError):
                    continue
                slots[slot_idx] = (item, qty)
    return slots


def inventory_counts(info: dict[str, Any]) -> Counter[str]:
    counts: Counter[str] = Counter()
    for item, qty in parse_inventory(info).values():
        counts[item] += qty
    return counts


def summarize_inventory(info: dict[str, Any], max_items: int = 12) -> str:
    """Compact human/VLM-readable inventory summary."""
    counts = inventory_counts(info)
    if not counts:
        return "empty"
    parts = [f"{item}: {qty}" for item, qty in counts.most_common(max_items)]
    return ", ".join(parts)


def _resolve_ingredient(req: str, counts: Counter[str], needed: int) -> list[tuple[str, int]] | None:
    """Return concrete [(item_id, take_count), ...] satisfying `req`, or None."""
    if req == "#logs":
        candidates = LOG_TYPES
    elif req == "#planks":
        candidates = PLANK_TYPES
    else:
        candidates = (req,)

    remaining = needed
    plan: list[tuple[str, int]] = []
    for item in candidates:
        avail = counts.get(item, 0)
        if avail <= 0:
            continue
        take = min(avail, remaining)
        plan.append((item, take))
        remaining -= take
        if remaining == 0:
            return plan
    return None


def _run_cmd(sim: Any, cmd: str, settle_ticks: int = 3) -> tuple[dict[str, Any], dict[str, Any]]:
    """Execute a Minecraft slash command and step a few noop ticks so inventory syncs."""
    raw_obs, _reward, _done, raw_info = sim.env.execute_cmd(cmd)
    obs, info = sim._wrap_obs_info(raw_obs, raw_info)
    for _ in range(settle_ticks):
        obs, _r, _term, _trunc, info = sim.step(sim.noop_action())
    return obs, info


def _select_hotbar_slot(sim: Any, slot_1_to_9: int) -> tuple[dict[str, Any], dict[str, Any]]:
    """Press hotbar key 1..9 for one tick to select that hotbar slot."""
    env_action = sim.env.noop_action()
    env_action[f"hotbar.{slot_1_to_9}"] = 1
    raw_obs, _r, _done, raw_info = sim.env.step(env_action)
    obs, info = sim._wrap_obs_info(raw_obs, raw_info)
    return obs, info


def execute_fallback_command(
    sim: Any,
    command: str,
    obs: dict[str, Any],
    info: dict[str, Any],
    table_nearby: bool = False,
) -> tuple[bool, str, dict[str, Any], dict[str, Any]]:
    """Execute a deterministic fallback command from System 2.

    Returns:
        (ok, message, updated_obs, updated_info)
    """
    cmd = (command or "").strip().lower()
    if not cmd:
        return False, "Empty fallback command", obs, info

    if cmd.startswith("craft:"):
        recipe_name = cmd.split(":", 1)[1].strip()
        recipe = RECIPES.get(recipe_name)
        if recipe is None:
            return False, f"Unknown recipe '{recipe_name}' (valid: {', '.join(RECIPES)})", obs, info

        counts = inventory_counts(info)
        if recipe.requires_table and not table_nearby:
            if counts.get("crafting_table", 0) > 0:
                return (
                    False,
                    f"Cannot craft {recipe_name}: crafting_table is in inventory — equip:crafting_table and place_block on the ground first",
                    obs,
                    info,
                )
            return False, f"Cannot craft {recipe_name}: craft and place a crafting_table nearby first", obs, info

        deductions: list[tuple[str, int]] = []
        working_counts = counts.copy()
        for req_item, req_qty in recipe.ingredients:
            plan = _resolve_ingredient(req_item, working_counts, req_qty)
            if plan is None:
                have = sum(working_counts.get(c, 0) for c in (LOG_TYPES if req_item == "#logs" else PLANK_TYPES if req_item == "#planks" else (req_item,)))
                return False, f"Cannot craft {recipe_name}: need {req_qty} {req_item}, have {have}", obs, info
            for item_id, take in plan:
                working_counts[item_id] -= take
                deductions.append((item_id, take))

        for item_id, take in deductions:
            obs, info = _run_cmd(sim, f"/clear @p minecraft:{item_id} {take}")
        obs, info = _run_cmd(sim, f"/give @p minecraft:{recipe.output_item} {recipe.output_count}")
        return True, f"Crafted {recipe.output_count}x {recipe.output_item}", obs, info

    if cmd.startswith("hotbar:"):
        slot_str = cmd.split(":", 1)[1].strip()
        try:
            slot_num = int(slot_str)
            if not 1 <= slot_num <= 9:
                raise ValueError
        except ValueError:
            return False, f"Invalid hotbar slot '{slot_str}' (must be 1..9)", obs, info
        obs, info = _select_hotbar_slot(sim, slot_num)
        return True, f"Selected hotbar slot {slot_num}", obs, info

    if cmd.startswith("equip:"):
        target = cmd.split(":", 1)[1].strip()
        slots = parse_inventory(info)
        # Prefer item already in hotbar (slots 0..8)
        for slot_idx in range(9):
            if slot_idx in slots and slots[slot_idx][0] == target:
                obs, info = _select_hotbar_slot(sim, slot_idx + 1)
                return True, f"Equipped {target} from hotbar slot {slot_idx + 1}", obs, info

        # Otherwise find in backpack (slots 9..35) and move to hotbar slot 0 (key 1)
        for slot_idx, (item, qty) in slots.items():
            if item == target:
                # Move item into hotbar.0 (preserving anything currently in slot 0 if possible)
                if 0 in slots:
                    old_item, old_qty = slots[0]
                    obs, info = _run_cmd(sim, f"/replaceitem entity @p inventory.{slot_idx - 9} minecraft:{old_item} {old_qty}")
                else:
                    obs, info = _run_cmd(sim, f"/replaceitem entity @p inventory.{slot_idx - 9} minecraft:air")
                obs, info = _run_cmd(sim, f"/replaceitem entity @p hotbar.0 minecraft:{item} {qty}")
                obs, info = _select_hotbar_slot(sim, 1)
                return True, f"Moved {target} from backpack slot {slot_idx} to hotbar 1 and equipped", obs, info

        return False, f"Cannot equip '{target}': not found in inventory ({summarize_inventory(info)})", obs, info

    return False, f"Unsupported fallback_command '{command}'", obs, info


def list_craftable_commands(info: dict[str, Any], table_nearby: bool = False) -> list[str]:
    """Return ``craft:<name>`` commands currently satisfiable from ground-truth inventory."""
    counts = inventory_counts(info)
    craftable: list[str] = []
    for name, recipe in RECIPES.items():
        if recipe.requires_table and not table_nearby:
            continue
        working = counts.copy()
        ok = True
        for req_item, req_qty in recipe.ingredients:
            plan = _resolve_ingredient(req_item, working, req_qty)
            if plan is None:
                ok = False
                break
            for item_id, take in plan:
                working[item_id] -= take
        if ok:
            craftable.append(f"craft:{name}")
    return craftable
