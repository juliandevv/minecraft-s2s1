# Status — minecraft-s2s1

**Updated:** 2026-12-26
**Target machine:** `ada` (WSL2 Ubuntu 24.04, RTX 3500 Ada 12 GB)
**Milestone:** Pre-M1 (scaffolded on `brick`, ready to clone & set up on `ada`)

## Current state
- Project structure, local `AGENTS.md`/`CLAUDE.md`, `README.md`, and starter
  `configs/default.toml` created from the Drive architecture & setup guide.
- No code or simulator environment installed yet (`brick` has no CUDA GPU).

## Next steps (on `ada` WSL2)
1. Clone `juliandevv/ctrl` and `juliandevv/minecraft-s2s1` into `/home/ju/` and update
   `ada` env details in `ctrl/machines.toml`.
2. Decide between Conda + VirtualGL in WSL2 vs MineStudio Docker (`ctrl/docs/DECISIONS.md`
   #21), then run `python -m minestudio.simulator.entry` to verify `MinecraftSim`.
3. Implement **Milestone 1** baseline script in `src/` reading `configs/default.toml`:
   400 ticks of `"chop trees"` with STEVE-1, logging mean Hz and peak VRAM to
   `ctrl/runs/minecraft-s2s1/`.

## Open blockers / decisions
- Confirm WSL2 Conda + VirtualGL vs Docker preference on `ada` (`ctrl/docs/DECISIONS.md` #21).
- Confirm exact Gemini model ID to use for M2 (`configs/default.toml`).
