"""Milestone 1 baseline: local 20 Hz STEVE-1 rollout in MineStudio.

Reads settings from a TOML config (default: configs/default.toml), runs a fixed
text-conditioned STEVE-1 policy for N ticks, measures steady-state tick rate
and peak GPU VRAM, saves an MP4 rollout video, and optionally writes a run
record JSON.
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import os
import platform
import socket
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
import urllib3.util.connection as urllib3_cn

try:
    import tomllib  # Python 3.11+
except ModuleNotFoundError:
    import tomli as tomllib  # Python 3.10


def force_ipv4() -> None:
    """Avoid WSL2 IPv6 blackholes on Hugging Face CDN redirects."""
    urllib3_cn.allowed_gai_family = lambda: socket.AF_INET


def get_nvidia_smi_mem_mb() -> int | None:
    try:
        out = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
            text=True,
            timeout=5,
        ).strip()
        return int(out.splitlines()[0].strip())
    except Exception:
        return None


def get_git_sha(repo_dir: Path) -> str:
    try:
        return subprocess.check_output(
            ["git", "-C", str(repo_dir), "rev-parse", "--short", "HEAD"],
            text=True,
            timeout=5,
        ).strip()
    except Exception:
        return "unknown"


def load_config(path: Path) -> dict[str, Any]:
    with path.open("rb") as f:
        return tomllib.load(f)


def resolve_amp_dtype(dtype_name: str) -> torch.dtype | None:
    key = dtype_name.lower().strip()
    if key == "bf16":
        return torch.bfloat16
    if key == "fp16":
        return torch.float16
    if key in ("fp32", "float32", "none"):
        return None
    raise ValueError(f"Unsupported dtype: {dtype_name}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Milestone 1: STEVE-1 local 20 Hz baseline")
    parser.add_argument("--config", type=Path, default=Path("configs/default.toml"))
    parser.add_argument("--prompt", type=str, default=None, help="Override [system1].default_prompt")
    parser.add_argument("--ticks", type=int, default=400, help="Number of ticks to run (default: 400)")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--biome", type=str, default="forest")
    parser.add_argument("--checkpoint", type=str, default="CraftJarvis/MineStudio_STEVE-1.official")
    parser.add_argument("--out-dir", type=Path, default=Path("outputs/m1"))
    parser.add_argument("--run-record", type=Path, default=None, help="Optional path to write JSON run record")
    parser.add_argument("--allow-gui", action="store_true", help="Allow running on WSLg DISPLAY=:0")
    args = parser.parse_args()

    if not args.allow_gui and os.environ.get("DISPLAY") == ":0":
        raise SystemExit(
            "Refusing to run on DISPLAY=:0 (would pop up a window). "
            "Use scripts/run_headless.sh (xvfb-run) or pass --allow-gui."
        )

    force_ipv4()
    cfg = load_config(args.config)
    sim_cfg = cfg["sim"]
    s1_cfg = cfg["system1"]

    prompt = args.prompt or s1_cfg["default_prompt"]
    cfg_lambda = float(s1_cfg.get("cfg_lambda", 6.0))
    amp_dtype = resolve_amp_dtype(s1_cfg.get("dtype", "bf16"))
    obs_size = tuple(sim_cfg.get("obs_size", [128, 128]))
    render_size = tuple(sim_cfg.get("render_size", [640, 360]))
    target_hz = float(sim_cfg.get("target_hz", 20))

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type != "cuda":
        raise SystemExit("CUDA GPU is required for STEVE-1 baseline.")

    args.out_dir.mkdir(parents=True, exist_ok=True)
    run_stamp = dt.datetime.now(dt.timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    video_path = args.out_dir / f"m1_{run_stamp}.mp4"

    print(f"[m1] device={torch.cuda.get_device_name(0)} dtype={amp_dtype} cfg_lambda={cfg_lambda}", flush=True)
    print(f"[m1] prompt={prompt!r} ticks={args.ticks} obs={obs_size} render={render_size}", flush=True)

    from minestudio.models import SteveOnePolicy
    from minestudio.simulator import MinecraftSim
    from minestudio.simulator.entry import check_engine

    check_engine(skip_confirmation=True)

    t_load = time.perf_counter()
    torch.cuda.reset_peak_memory_stats()
    model = SteveOnePolicy.from_pretrained(args.checkpoint).to(device).eval()
    load_sec = time.perf_counter() - t_load
    print(f"[m1] loaded STEVE-1 in {load_sec:.1f}s (alloc={torch.cuda.memory_allocated()/1e9:.2f} GB)", flush=True)

    with torch.inference_mode():
        condition = model.prepare_condition({"cond_scale": cfg_lambda, "text": prompt})
        memory = model.initial_state(condition, batch_size=1)

    t_reset = time.perf_counter()
    sim = MinecraftSim(
        action_type="agent",
        obs_size=obs_size,
        render_size=render_size,
        seed=args.seed,
        preferred_spawn_biome=args.biome,
    )
    obs, info = sim.reset()
    reset_sec = time.perf_counter() - t_reset
    print(f"[m1] MinecraftSim reset in {reset_sec:.1f}s", flush=True)

    import av

    first_frame = np.ascontiguousarray(info.get("pov", obs["image"]), dtype=np.uint8)
    h, w = first_frame.shape[:2]
    container = av.open(str(video_path), mode="w")
    stream = container.add_stream("libx264", rate=int(target_hz))
    stream.width = w
    stream.height = h
    stream.pix_fmt = "yuv420p"

    tick_dts: list[float] = []
    infer_dts: list[float] = []
    step_dts: list[float] = []
    peak_smi_mb = get_nvidia_smi_mem_mb() or 0

    try:
        with torch.inference_mode():
            for tick in range(args.ticks):
                t_tick0 = time.perf_counter()

                # Record full-res render frame if available, else obs frame
                frame = np.ascontiguousarray(info.get("pov", obs["image"]), dtype=np.uint8)
                av_frame = av.VideoFrame.from_ndarray(frame, format="rgb24")
                for packet in stream.encode(av_frame):
                    container.mux(packet)

                # Prepare (B=1, T=1, H, W, C) image tensor for STEVE-1
                img_t = torch.from_numpy(obs["image"]).to(device=device, non_blocking=True)
                img_t = img_t.unsqueeze(0).unsqueeze(0)

                t_inf0 = time.perf_counter()
                if amp_dtype is not None:
                    with torch.amp.autocast("cuda", dtype=amp_dtype):
                        latents, memory = model(condition, input={"image": img_t}, state_in=memory)
                else:
                    latents, memory = model(condition, input={"image": img_t}, state_in=memory)
                action_t = model.pi_head.sample(latents["pi_logits"], deterministic=False)
                torch.cuda.synchronize()
                t_inf1 = time.perf_counter()

                action = {k: v[0, 0].detach().cpu().numpy() for k, v in action_t.items()}

                t_step0 = time.perf_counter()
                obs, reward, terminated, truncated, info = sim.step(action)
                t_step1 = time.perf_counter()

                tick_dts.append(t_step1 - t_tick0)
                infer_dts.append(t_inf1 - t_inf0)
                step_dts.append(t_step1 - t_step0)

                if (tick + 1) % 100 == 0:
                    cur_smi = get_nvidia_smi_mem_mb() or 0
                    peak_smi_mb = max(peak_smi_mb, cur_smi)
                    recent_hz = 100.0 / sum(tick_dts[-100:])
                    print(
                        f"[m1] tick {tick+1}/{args.ticks} | recent={recent_hz:.1f} Hz | "
                        f"infer={np.mean(infer_dts[-100:])*1e3:.1f} ms | "
                        f"sim={np.mean(step_dts[-100:])*1e3:.1f} ms | "
                        f"nvidia-smi={cur_smi} MiB",
                        flush=True,
                    )

                if terminated or truncated:
                    print(f"[m1] episode ended early at tick {tick+1} (term={terminated}, trunc={truncated})", flush=True)
                    break
    finally:
        for packet in stream.encode():
            container.mux(packet)
        container.close()
        sim.close()

    # Drop first 5 warmup ticks from steady-state stats
    steady = tick_dts[5:] if len(tick_dts) > 10 else tick_dts
    mean_tick_ms = float(np.mean(steady) * 1e3)
    p95_tick_ms = float(np.percentile(steady, 95) * 1e3)
    mean_hz = 1000.0 / mean_tick_ms
    mean_infer_ms = float(np.mean(infer_dts[5:] if len(infer_dts) > 10 else infer_dts) * 1e3)
    mean_sim_ms = float(np.mean(step_dts[5:] if len(step_dts) > 10 else step_dts) * 1e3)
    peak_torch_mb = round(torch.cuda.max_memory_allocated() / (1024 ** 2), 1)
    peak_smi_mb = max(peak_smi_mb, get_nvidia_smi_mem_mb() or 0)

    summary = {
        "run_id": f"m1_{run_stamp}",
        "timestamp_utc": run_stamp,
        "milestone": "M1",
        "host": platform.node(),
        "gpu": torch.cuda.get_device_name(0),
        "git_sha": get_git_sha(Path.cwd()),
        "config": str(args.config),
        "checkpoint": args.checkpoint,
        "prompt": prompt,
        "cfg_lambda": cfg_lambda,
        "dtype": str(s1_cfg.get("dtype", "bf16")),
        "obs_size": list(obs_size),
        "render_size": list(render_size),
        "seed": args.seed,
        "biome": args.biome,
        "ticks_completed": len(tick_dts),
        "load_sec": round(load_sec, 2),
        "reset_sec": round(reset_sec, 2),
        "mean_hz": round(mean_hz, 2),
        "mean_tick_ms": round(mean_tick_ms, 2),
        "p95_tick_ms": round(p95_tick_ms, 2),
        "mean_infer_ms": round(mean_infer_ms, 2),
        "mean_sim_ms": round(mean_sim_ms, 2),
        "peak_torch_vram_mb": peak_torch_mb,
        "peak_nvidia_smi_vram_mb": peak_smi_mb,
        "target_hz": target_hz,
        "passed_m1_criteria": bool(mean_hz >= target_hz and peak_smi_mb < 8192 and len(tick_dts) == args.ticks),
        "video_path": str(video_path),
    }

    print("=== M1 SUMMARY ===", flush=True)
    print(json.dumps(summary, indent=2), flush=True)

    if args.run_record is not None:
        args.run_record.parent.mkdir(parents=True, exist_ok=True)
        args.run_record.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
        print(f"[m1] wrote run record to {args.run_record}", flush=True)


if __name__ == "__main__":
    main()
