# Status — minecraft-s2s1

**Updated:** 2026-12-26
**Target machine:** `ada` (WSL2 Ubuntu 24.04, RTX 3500 Ada 12 GB)
**Milestone:** M2 verified — ready for M3 (multi-step survival + failure-mode taxonomy)

## Current state
- Environment built on `ada` WSL2: `~/venvs/minestudio` (`uv`, Python 3.10.22, `torch 2.4.1+cu124`, `minestudio 1.1.3`, `google-genai 2.33.0`, `transformers 4.57.6`, `cuda-python 12.8.0`, `psutil`), `openjdk-8-jdk`, `xvfb`, engine persisted in `/home/ju/.minestudio`.
- **M1 passed** (`src/m1_baseline.py` via `scripts/run_headless.sh`): 400 ticks, **29.58 Hz** mean, **2.3 GB** peak VRAM (`ctrl/runs/minecraft-s2s1/2026-12-26_m1_ada.json`).
- **Deterministic tools verified** (`src/tools.py`, `src/test_tools.py`): ingredient-checked `craft:*` (planks, sticks, crafting_table, wooden/stone tools, furnace, torch), `equip:<item>`, `hotbar:<1-9>`, and ground-truth `summarize_inventory(info)`.
- **M2 verified** (`src/m2_orchestrator.py` + `src/system2.py`): 600 ticks, **32.04 Hz** mean (**37.8 Hz** warmed, **42.6 ms** p95), **2.3 GB** peak VRAM, **4/4** `gemini-3.5-flash-lite` free-tier calls OK (**1.69 s** mean latency, 0 `429`s, ~764 in / ~66 out tokens/call), gathered 3 `birch_log` (`ctrl/runs/minecraft-s2s1/2026-12-26_m2_ada.json`).

## Next steps (on `ada` WSL2)
1. Tune System 2 prompt with explicit crafting progression hints + run a longer **Milestone 3** multi-step survival test (2,000–4,000 ticks) to exercise skill switching, tool crafting, stall recovery, and free-tier RPM limits over 1–3+ minutes.
2. Log S2->S1 handoff failure modes and map them to physical robot VLA lessons.

## Key WSL2 gotchas solved
- Force IPv4 (`urllib3_cn.allowed_gai_family = lambda: socket.AF_INET`) and uninstall `hf-xet` to avoid WSL2 IPv6 CDN hangs on Hugging Face downloads.
- Always launch via `scripts/run_headless.sh` (`xvfb-run -a`, `WAYLAND_DISPLAY` unset) so WSLg never pops up a window on the Windows host.
