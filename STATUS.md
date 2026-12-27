# Status — minecraft-s2s1

**Updated:** 2026-12-27
**Target machine:** `ada` (WSL2 Ubuntu 24.04, RTX 3500 Ada 12 GB)
**Milestone:** M4 verified (`486de54`, 3-layer S3 Gemini + S2 local Qwen3-VL-4B + S1 ROCKET-3 + SAM-2.1-tiny)

## Current state
- Environment on `ada` WSL2: `~/venvs/minestudio` (`torch 2.4.1+cu124`, `timm 1.0.32`, `transformers 4.57.6` w/ native `Sam2Model`, `minestudio 1.1.3`, `google-genai 2.33.0`, `llama-server` CUDA).
- **Unit tests (`src/test_harness.py`):** **45/45 OK** (generation-ID bridge, RTC pause policy, locomotion-gated `pose_stall`, target-aware `inventory_gain`, native-aspect SAM-2, parallax-guarded 3D re-projection, `PlanState` DEPS reflection, `dig_down` / `staircase_out` / `jump_forward`, idempotent recipes & smelting).
- **M1–M3b:** STEVE-1 baseline (`32–40 Hz`), ROCKET-3 + SAM-2.1-tiny + Design-1 2-layer harness (`87.4 Hz` isolated / `22–28 Hz` live, `1.44 GB` VRAM).
- **M4 (3-Layer S3 + Local S2 + S1 — verified on `ada`, `486de54`):**
  - **Architecture:** Cloud S3 (`gemini-3.5-flash-lite`, strategic `PlanState` + 8-cmd batch crafting) + Local S2 (`Qwen3-VL-4B-Instruct Q4_K_M` via `llama-server`, ultra-compact 4-key `s/t/p/e` schema @ **`274–437 ms`**) + Local S1 (`ROCKET-3` + native-aspect `SAM-2.1-tiny` + RTC `soft_replan_no_pause` + `auto_unstick_on_stall` + `dig_down` / `staircase_out` @ **`22–50 Hz`**).
  - **Efficiency:** **`5.65–5.73 GB`** total VRAM (within 12 GB `ada` budget), **`6.1×` fewer cloud tokens** (`20.2k` vs `124.6k` avg), **`3.7×` faster S2** (`359 ms` vs `1,348 ms`), **`2.4–3.9%`** paused ticks.
  - **Flagship Results:**
    - `extreme_hills` speed record: full `stone_pickaxe` + `goal_completed=True` in **`1,107 ticks`** (`55.4 s`, `25.8 Hz`).
    - Full Stone Age Kit (`wooden_pickaxe` → `stone_pickaxe` → `furnace` → `stone_sword` + `coal: 2` + `mutton: 2`) in **`2,444 ticks`** (`40.3 Hz`, `314 ms` local S2).
    - **3/3 causal ablations validated** (`-dig_down`, `-StallReflex`, `-RTC SyncPause`).
    - Full overnight report: `ctrl/docs/research/2026-12-27_minecraft-s1s2s3-overnight-report.md`.

## Next steps
1. Port `src/harness/` (3-layer `HarnessBridge`, `StateDetector`, `PlanState`, `EnvAdapter`) to a physical-robot sim backend (MuJoCo / Isaac Lab on `office` RTX 5070 Ti).

## Key WSL2 gotchas solved
- Force IPv4 (`urllib3_cn.allowed_gai_family = lambda: socket.AF_INET`) and uninstall `hf-xet` to avoid WSL2 IPv6 CDN hangs on Hugging Face downloads.
- Always launch via `scripts/run_headless.sh` (`xvfb-run -a`, `WAYLAND_DISPLAY` unset) so WSLg never pops up a window on the Windows host.
