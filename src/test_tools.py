"""Live headless smoke test for deterministic inventory/crafting/equip tools."""

from __future__ import annotations

import os
import time

from minestudio.simulator import MinecraftSim
from minestudio.simulator.entry import check_engine

from tools import execute_fallback_command, parse_inventory, summarize_inventory


def main() -> None:
    if os.environ.get("DISPLAY") == ":0":
        raise SystemExit("Refusing to run on DISPLAY=:0 — use scripts/run_headless.sh")

    check_engine(skip_confirmation=True)
    t0 = time.perf_counter()
    sim = MinecraftSim(action_type="agent", obs_size=(128, 128), render_size=(640, 360), seed=0, preferred_spawn_biome="forest")
    obs, info = sim.reset()
    print(f"[test_tools] reset in {time.perf_counter() - t0:.1f}s", flush=True)
    print(f"[test_tools] initial inventory: {summarize_inventory(info)}", flush=True)

    try:
        # 1. Negative test: crafting planks with empty inventory must fail cleanly
        ok, msg, obs, info = execute_fallback_command(sim, "craft:planks", obs, info)
        print(f"[test_tools] craft:planks (empty) -> ok={ok} msg={msg!r}", flush=True)
        assert not ok, "Should fail when inventory has no logs"

        # 2. Seed 3 oak_logs via command (simulating gathered wood)
        raw_obs, _, _, raw_info = sim.env.execute_cmd("/give @p minecraft:oak_log 3")
        obs, info = sim._wrap_obs_info(raw_obs, raw_info)
        print(f"[test_tools] after /give 3 oak_log: {summarize_inventory(info)} | raw_slots={parse_inventory(info)}", flush=True)

        # 3. Craft planks x3 -> 12 planks, sticks -> 4 sticks, crafting_table -> 1, wooden_pickaxe -> 1
        for cmd in [
            "craft:planks",
            "craft:planks",
            "craft:planks",
            "craft:sticks",
            "craft:crafting_table",
            "craft:wooden_pickaxe",
            "equip:wooden_pickaxe",
            "hotbar:2",
        ]:
            ok, msg, obs, info = execute_fallback_command(sim, cmd, obs, info)
            print(f"[test_tools] {cmd:22s} -> ok={ok} msg={msg!r} | inv={summarize_inventory(info)}", flush=True)
            assert ok, f"Command {cmd} failed: {msg}"

        print("[test_tools] ALL TOOL CHECKS PASSED!", flush=True)
    finally:
        sim.close()


if __name__ == "__main__":
    main()
