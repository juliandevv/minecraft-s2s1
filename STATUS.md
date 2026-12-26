# Status — minecraft-s2s1

**Updated:** 2026-12-26
**Target machine:** `ada` (WSL2 Ubuntu 24.04, RTX 3500 Ada 12 GB)
**Milestone:** M3a verified (portable HiSTEVE-style harness + ROCKET-3 live smoke test passed) — ready for M3b (multi-step survival + optional SAM-2 one-shot mask)

## Current state
- Environment built on `ada` WSL2: `~/venvs/minestudio` (`uv`, Python 3.10.22, `torch 2.4.1+cu124`, `timm 1.0.32`, `minestudio 1.1.3`, `google-genai 2.33.0`, `transformers 4.57.6`, `cuda-python 12.8.0`, `psutil`), `openjdk-8-jdk`, `xvfb`, engine persisted in `/home/ju/.minestudio`.
- **M1 passed** (`src/m1_baseline.py` via `scripts/run_headless.sh`): 400 ticks, **29.58 Hz** mean, **2.3 GB** peak VRAM (`ctrl/runs/minecraft-s2s1/2026-12-26_m1_ada.json`).
- **Deterministic tools verified** (`src/tools.py`, `src/test_tools.py`): ingredient-checked `craft:*` (planks, sticks, crafting_table, wooden/stone tools, furnace, torch), `equip:<item>`, `hotbar:<1-9>`, and ground-truth `summarize_inventory(info)`.
- **M2 passed** (`src/m2_orchestrator.py` + `src/system2.py`): 600 ticks, **32.04 Hz** mean (**37.8 Hz** warmed, **42.6 ms** p95), **2.3 GB** peak VRAM, **4/4** `gemini-3.5-flash-lite` free-tier calls OK (**1.69 s** mean latency, 0 `429`s, ~764 in / ~66 out tokens/call), gathered 3 `birch_log` (`ctrl/runs/minecraft-s2s1/2026-12-26_m2_ada.json`).
- **M3a passed (HiSTEVE harness + ROCKET-3)** (`src/harness/`, `src/agents/rocket3_agent.py`, `src/run_agent.py`, `configs/rocket3.toml`):
  - Unit tests (`src/test_harness.py`): **14/14 OK** on both `brick` and `ada`.
  - CUDA synthetic smoke (`src/smoke_rocket3.py`, `CraftJarvis/ROCKET-3-1.5x` `rocket3.ckpt`): **52.85 Hz** (`18.92 ms` mean), **1,020 MB** peak PyTorch VRAM, all aux heads (`vpred`, `exist`, `point`, `bbox`) finite.
  - Live headless MineStudio smoke (350 ticks, `seed=0`, `biome=forest`): **20.90 Hz** mean (`58.85 ms` p95), **1,211 MiB** peak `nvidia-smi` VRAM (~half of STEVE-1), **8/8** Gemini 2D pointing calls OK (`1.78 s` mean), **0** stray hotbar/UI actions, policy-coupled `visibility` (`0.0004–0.9999`) + `value` (`-0.98–0.75`) driving handoffs, gathered **`birch_log: 2`** in 17.5 s (`ctrl/runs/minecraft-s2s1/2026-12-26_rocket3_smoke_ada.json`).

## Next steps (on `ada` WSL2)
1. Run a longer **M3b** multi-step survival run (2,000–4,000 ticks, wooden -> stone pickaxe) with `configs/rocket3.toml`, and optionally enable one-shot **SAM-2** in `src/agents/masking.py` to compare against the bbox/flood-fill mask fallback.
2. Run a direct A/B comparison (`--backend rocket3` vs. `--backend steve1`) on the same seed/goal and log robotics-transferable failure modes.

## Key WSL2 gotchas solved
- Force IPv4 (`urllib3_cn.allowed_gai_family = lambda: socket.AF_INET`) and uninstall `hf-xet` to avoid WSL2 IPv6 CDN hangs on Hugging Face downloads.
- Always launch via `scripts/run_headless.sh` (`xvfb-run -a`, `WAYLAND_DISPLAY` unset) so WSLg never pops up a window on the Windows host.
