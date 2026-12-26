# minecraft-s2s1

Start at `STATUS.md` for current state and `README.md` for architecture and setup.

## ctrl Hub

This repo is tracked by the [`ctrl`](https://github.com/juliandevv/ctrl) hub (`C:\ctrl`
on `brick`, `/home/ju/ctrl` on `ada`). Shared hardware profiles, cross-machine rules,
decisions, and run-record conventions live there:
- Machines & paths: `ctrl/machines.toml` (`ada` WSL2 is the primary target)
- Decisions: `ctrl/docs/DECISIONS.md`
- Run records: `ctrl/runs/minecraft-s2s1/` (schema in `ctrl/runs/README.md`)

## Project rules

- **Never block the 20 Hz motor loop.** System 2 (cloud VLM) must run asynchronously
  in a background thread/task and only swap the cached MineCLIP goal embedding when
  the prompt changes.
- **Keep VRAM under 8 GB on `ada` (RTX 3500 Ada 12 GB).** Run STEVE-1 under
  `torch.inference_mode()` + fp16/bf16 autocast, `obs_size = [128, 128]` or `[224, 224]`,
  `render_size = [640, 360]`, and cap the loop at 20 Hz to avoid thermal throttling.
- **Config-driven runs.** Put prompt menus, VLM models, cadence, and watchdog thresholds
  in `configs/*.toml` — never duplicate scripts for parameter sweeps.
- **Public repo — no secrets or videos in git.** Keep `GEMINI_API_KEY` in environment /
  `.env` (gitignored). Store rollout videos on local SSD or Drive and log metrics in
  `ctrl/runs/minecraft-s2s1/`.
- **Offload UI/crafting.** Do not ask STEVE-1 to navigate 2D crafting grids; use
  deterministic MineStudio callbacks / `fallback_command`.
