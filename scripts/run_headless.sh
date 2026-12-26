#!/usr/bin/env bash
# Launch any Python script in minecraft-s2s1 100% headlessly via Xvfb.
# Guarantees no WSLg window popups on Windows hosts.
set -euo pipefail

VENV="${MINESTUDIO_VENV:-$HOME/venvs/minestudio}"
export MINESTUDIO_DIR="${MINESTUDIO_DIR:-$HOME/.minestudio}"
export MINESTUDIO_GPU_RENDER=0
unset WAYLAND_DISPLAY

exec xvfb-run -a "$VENV/bin/python" -u "$@"
