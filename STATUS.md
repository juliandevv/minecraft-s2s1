# Status — minecraft-s2s1

**Updated:** 2026-12-26
**Target machine:** `ada` (WSL2 Ubuntu 24.04, RTX 3500 Ada 12 GB)
**Milestone:** M3b verified (ROCKET-3 + one-shot SAM-2.1-tiny + Design-1 harness + world-placed crafting table gating)

## Current state
- Environment on `ada` WSL2: `~/venvs/minestudio` (`torch 2.4.1+cu124`, `timm 1.0.32`, `transformers 4.57.6` w/ native `Sam2Model`, `minestudio 1.1.3`, `google-genai 2.33.0`).
- **M1–M2 (STEVE-1 baseline):** Verified at `32–40 Hz`, `2.3 GB` VRAM; 20-trial breadth sweep identified STEVE-1 as bottleneck.
- **M3a–M3b (Portable HiSTEVE Harness + ROCKET-3 + SAM-2.1-tiny):**
  - Unit tests (`src/test_harness.py`): **18/18 OK** (subtasks, masking, memory, minimal 3-trigger detector, 3D pinhole re-projection, placed-table gate).
  - Isolated ROCKET-3 (lossless goal-patch cache): **87.4 Hz** (`11.45 ms`), `1.0 GB` VRAM.
  - Winning `configs/rocket3.toml` recipe: `reset_memory_on_goal`, `pause_on_replan`, `max_cam_deg=12.0`, `use_sam2=true` (`facebook/sam2.1-hiera-tiny`, 1%–16% tight cluster masks), minimal 3-trigger `StateDetector` (`inventory_gain`, `visibility_drop/lost`, `budget_expired`), `crafting_memory`, `ego_primitives` (`back_up`, `turn_left/right`, `level_pitch`, `look_down`), `rich_s2` (3-frame history + proprioception), `reproject_3d`, and world-placed `crafting_table` proximity gating (`<= 6 m`).
  - Live verification (`seed=42`, `forest`, `1,439 MiB` VRAM, `22–28 Hz`, `0.59–0.67°` mean yaw, `89–90%` target lock): autonomously gathered logs, placed crafting table in world, crafted & equipped `wooden_pickaxe`, dug down through dirt, and mined `cobblestone: 2` (`ctrl/docs/research/2026-12-26_rocket3-harness-ablation.md`).

## Next steps
1. Optional **M4**: Split S2 into Cloud S3 planner + local 2B/3B tactical grounder (`Qwen2.5-VL-3B` / `Moondream2`) to cut ~1.5 s replan pause down to ~200 ms, or port `src/harness/` to MuJoCo / Isaac Lab.

## Key WSL2 gotchas solved
- Force IPv4 (`urllib3_cn.allowed_gai_family = lambda: socket.AF_INET`) and uninstall `hf-xet` to avoid WSL2 IPv6 CDN hangs on Hugging Face downloads.
- Always launch via `scripts/run_headless.sh` (`xvfb-run -a`, `WAYLAND_DISPLAY` unset) so WSLg never pops up a window on the Windows host.
