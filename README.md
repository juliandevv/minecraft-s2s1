# Minecraft System 2 + System 1 Prototype

**Read when:** setting up, running, or iterating on the async dual-system Minecraft
agent on `ada` (or `office`).
**Status:** scaffolded — ready for Milestone 1 bring-up on `ada` (WSL2 Ubuntu 24.04).
Tracked in the [`ctrl`](https://github.com/juliandevv/ctrl) hub (full source guide at
`ctrl/docs/research/2026-12-26_minecraft-s2s1-guide.md`).

## Goal

Stand up a zero-hardware proof-of-concept of a hierarchical robotics control loop —
pairing a slow cloud Frontier VLM (**System 2**, ~0.2–0.5 Hz) with a fast local 20 Hz
visuomotor policy (**System 1**, STEVE-1) — to test async orchestration, prompt
grounding, stall watchdogs, and failure recovery before investing in physical robot
hardware.

## Architecture (Async 4-Layer Stack)

**Core rule:** keep the VLM completely out of the 20 Hz motor loop. System 1 steps
continuously using the latest cached MineCLIP goal embedding; System 2 polls downscaled
frames asynchronously every 3–5 s (or on stall detection) and swaps the embedding only
when the sub-goal changes.

| Layer | Cadence | Stack | Role |
|---|---|---|---|
| **System 2** | ~0.2–0.5 Hz (3–5 s) | Cloud Vision API (`google-genai`, e.g. Gemini Flash / Flash-Lite) | Planning, progress tracking, recovery, strict-JSON sub-goal selection. 0 GB local VRAM. |
| **Harness & Glue** | Event-driven + async | Python `asyncio`/threading + JSON schema | Enforces constrained skill menu, rolling 5-action memory, SSIM stall watchdog, deterministic UI/crafting commands. |
| **System 1** | 20 Hz (50 ms/tick) | [STEVE-1](https://github.com/Shalev-Lifshitz/STEVE-1) (VPT + MineCLIP + CVAE) via [MineStudio](https://github.com/CraftJarvis/MineStudio) | RGB frame + cached goal embedding -> continuous mouse deltas & key presses (CFG `lambda = 5..7`). |
| **Env Bridge** | 20 Hz | MineStudio (`MinecraftSim` + OpenJDK 8) | Minecraft Java gym loop, RGB capture, resets, `custom_init_commands`. |

## Compute & VRAM budget (`ada` — RTX 3500 Ada 12 GB, WSL2)

| Component | Est. VRAM | Est. CPU / RAM | Notes |
|---|---|---|---|
| STEVE-1 (VPT + MineCLIP + CVAE) | ~4.0–5.5 GB | 2–4 cores / 2 GB | `torch.inference_mode()` + fp16/bf16 autocast; compute text prior only on prompt change |
| Minecraft Java / MineStudio | ~1.0–2.0 GB | 4 cores / 4–6 GB | Use VirtualGL (`MINESTUDIO_GPU_RENDER=1`); fallback `xvfb` |
| Cloud VLM API | 0 GB | negligible | ~\$0.01–\$0.05 per 5-min run at 4 s cadence |
| **Total local** | **~5.5–7.5 GB** | **6–8 cores / 6–8 GB** | Leaves ~4.5–6.5 GB VRAM headroom on 12 GB card |

## Environment setup checklist (`ada` WSL2 Ubuntu 24.04)

1. **Conda env (Python 3.10 + OpenJDK 8):**
   ```bash
   conda create -n minestudio python=3.10 -y
   conda activate minestudio
   conda install --channel=conda-forge openjdk=8 -y
   ```
2. **PyTorch (CUDA 12.x for Ada `sm_89`) + MineStudio + GenAI SDK:**
   ```bash
   pip install torch torchvision --index-url https://download.pytorch.org/whl/cu124
   pip install MineStudio google-genai pillow
   ```
3. **GPU rendering:** install VirtualGL (recommended) or `xvfb` fallback; export
   `GEMINI_API_KEY` (never commit).
4. **Verify simulator:**
   ```bash
   MINESTUDIO_GPU_RENDER=1 python -m minestudio.simulator.entry
   ```
   *(Docker alternative: official MineStudio container with `--gpus all`.)*

## Harness contract (`configs/default.toml`)

- **Constrained skill menu:** ~10 s (~200-tick) primitives where STEVE-1 grounds well
  (`"chop trees"`, `"collect dirt"`, `"mine stone"`, `"gather wood"`, `"explore"`,
  `"walk forward"`, `"swim"`, `"look around"`, `"build a dirt tower"`, `"dig down"`,
  `"dig a hole"`, `"kill sheep"`).
- **Structured System 2 JSON output:**
  ```json
  {
    "observation": "Standing in a forest clearing facing oak trees; 4 logs in hotbar.",
    "status": "in_progress",
    "skill_prompt": "chop trees",
    "max_ticks": 200,
    "fallback_command": null
  }
  ```
- **Guardrails:**
  - **Stall watchdog:** pixel/SSIM diff over 3 s window; triggers immediate System 2
    replan if stuck.
  - **UI offload:** crafting/hotbar/gear handled by deterministic MineStudio callbacks
    via `fallback_command`.
  - **Visual goal escape hatch:** MineCLIP visual embeddings from short reference clips
    when text prompts fail to ground.

## Milestones

- [ ] **M1 — Local 20 Hz baseline:** Load `MinecraftSim` + pretrained STEVE-1 on `ada`,
  run hardcoded `"chop trees"` for 400 ticks, verify steady 20 Hz and <8 GB VRAM, log
  run record to `ctrl/runs/minecraft-s2s1/`.
- [ ] **M2 — Async VLM loop:** Background thread polls downscaled frame every 4 s,
  calls Gemini Flash, swaps cached MineCLIP embedding without stalling the 20 Hz loop.
- [ ] **M3 — Multi-step survival test:** Multi-stage objective (gather wood -> clear
  patch -> build basic shelter/bunker) + failure-mode log mapping S2->S1 handoff drift
  to physical robot VLA lessons.
