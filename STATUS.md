# Status — minecraft-s2s1

**Updated:** 2026-12-26
**Target machine:** `ada` (WSL2 Ubuntu 24.04, RTX 3500 Ada 12 GB)
**Milestone:** M1 complete — ready for M2 (async `gemini-3.5-flash-lite` System 2 loop)

## Current state
- Environment built on `ada` WSL2: `~/venvs/minestudio` (`uv`, Python 3.10.22, `torch 2.4.1+cu124`, `minestudio 1.1.3`, `google-genai 2.33.0`, `transformers 4.57.6`, `cuda-python 12.8.0`, `psutil`), `openjdk-8-jdk`, `xvfb`, engine persisted in `/home/ju/.minestudio`.
- **M1 passed** (`src/m1_baseline.py` via `scripts/run_headless.sh`, 100% headless Xvfb):
  - 400 ticks of `"chop trees"`, **29.58 Hz** mean (**34.6 Hz** warmed, **46.5 ms** p95 tick), **13.0 ms** STEVE-1 `bf16` infer, **17.0 ms** sim step.
  - Peak VRAM: **2,347 MiB (~2.3 GB)** (`nvidia-smi`), well under the 8 GB budget.
  - Run record logged to `ctrl/runs/minecraft-s2s1/2026-12-26_m1_ada.json`; MP4 saved to `outputs/m1/m1_20261226T130136Z.mp4` on `ada`.
- `GEMINI_API_KEY` placed in untracked `~/minecraft-s2s1/.env` on `ada`.

## Next steps (on `ada` WSL2)
1. Implement **Milestone 2** async System 2 worker (`gemini-3.5-flash-lite`, `media_resolution=medium`, `thinking_level=minimal`) polling 512px frames every 4 s and swapping cached MineCLIP embeddings without blocking the 20 Hz loop.
2. Add the 3 s SSIM stall watchdog and deterministic `fallback_command` hook.
3. Run M2 validation + log run record to `ctrl/runs/minecraft-s2s1/`.

## Key WSL2 gotchas solved
- Force IPv4 (`urllib3_cn.allowed_gai_family = lambda: socket.AF_INET`) and uninstall `hf-xet` to avoid WSL2 IPv6 CDN hangs on Hugging Face downloads.
- Always launch via `scripts/run_headless.sh` (`xvfb-run -a`, `WAYLAND_DISPLAY` unset) so WSLg never pops up a window on the Windows host.
