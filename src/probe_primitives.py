"""Empirical grounding probe for well-known STEVE-1 text prompts (pure System 1).

Runs a sequence of STEVE-1 prompts inside one persistent MinecraftSim episode
(avoiding 27s cold boots between prompts), measuring per-prompt tick rate,
inventory deltas, action activity (attack/forward/jump/camera), and 3-second
SSIM distribution to understand how well STEVE-1 grounds each primitive and
how cleanly it transitions on embedding swaps.
"""

from __future__ import annotations

import argparse
import collections
import datetime as dt
import json
import os
import socket
import time
from pathlib import Path
from typing import Any

import av
import numpy as np
import torch
import urllib3.util.connection as urllib3_cn
from PIL import Image
from skimage.metrics import structural_similarity as ssim

from tools import inventory_counts, summarize_inventory

DEFAULT_PROMPTS = [
    "chop trees",
    "collect dirt",
    "explore",
    "dig down",
    "build a dirt tower",
]


def to_gray_thumb(frame_rgb: np.ndarray, size: int = 64) -> np.ndarray:
    return np.asarray(Image.fromarray(frame_rgb).convert("L").resize((size, size), Image.BILINEAR), dtype=np.uint8)


def main() -> None:
    parser = argparse.ArgumentParser(description="Probe well-known STEVE-1 prompts sequentially")
    parser.add_argument("--ticks-per-prompt", type=int, default=250)
    parser.add_argument("--cfg-lambda", type=float, default=6.0)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--biome", type=str, default="forest")
    parser.add_argument("--reset-memory", action="store_true", help="Reset STEVE-1 recurrent state on each prompt switch")
    parser.add_argument("--out-dir", type=Path, default=Path("outputs/probe"))
    parser.add_argument("--run-record", type=Path, default=None)
    args = parser.parse_args()

    if os.environ.get("DISPLAY") == ":0":
        raise SystemExit("Refusing to run on DISPLAY=:0 — use scripts/run_headless.sh")

    urllib3_cn.allowed_gai_family = lambda: socket.AF_INET
    device = torch.device("cuda")
    args.out_dir.mkdir(parents=True, exist_ok=True)
    stamp = dt.datetime.now(dt.timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    video_path = args.out_dir / f"probe_{stamp}.mp4"

    from minestudio.models import SteveOnePolicy
    from minestudio.simulator import MinecraftSim
    from minestudio.simulator.entry import check_engine

    check_engine(skip_confirmation=True)
    model = SteveOnePolicy.from_pretrained("CraftJarvis/MineStudio_STEVE-1.official").to(device).eval()

    sim = MinecraftSim(
        action_type="agent",
        obs_size=(128, 128),
        render_size=(640, 360),
        seed=args.seed,
        preferred_spawn_biome=args.biome,
    )
    obs, info = sim.reset()

    first_frame = np.ascontiguousarray(info.get("pov", obs["image"]), dtype=np.uint8)
    h, w = first_frame.shape[:2]
    container = av.open(str(video_path), mode="w")
    stream = container.add_stream("libx264", rate=20)
    stream.width, stream.height, stream.pix_fmt = w, h, "yuv420p"

    results: list[dict[str, Any]] = []
    memory = None

    try:
        with torch.inference_mode():
            for idx, prompt in enumerate(DEFAULT_PROMPTS):
                condition = model.prepare_condition({"cond_scale": args.cfg_lambda, "text": prompt})
                if memory is None or args.reset_memory:
                    memory = model.initial_state(condition, batch_size=1)

                inv_before = inventory_counts(info)
                tick_dts: list[float] = []
                ssim_3s: list[float] = []
                ring: collections.deque[tuple[int, np.ndarray]] = collections.deque(maxlen=70)
                cam_nonzero = 0
                btn_nonzero = 0

                for t in range(args.ticks_per_prompt):
                    t0 = time.perf_counter()
                    frame = np.ascontiguousarray(info.get("pov", obs["image"]), dtype=np.uint8)
                    av_frame = av.VideoFrame.from_ndarray(frame, format="rgb24")
                    for pkt in stream.encode(av_frame):
                        container.mux(pkt)

                    if t % 10 == 0:
                        thumb = to_gray_thumb(frame)
                        ring.append((t, thumb))
                        if len(ring) >= 2 and (t - ring[0][0]) >= 60:
                            ssim_3s.append(float(ssim(ring[0][1], thumb)))

                    img_t = torch.from_numpy(obs["image"]).to(device=device, non_blocking=True).unsqueeze(0).unsqueeze(0)
                    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                        latents, memory = model(condition, input={"image": img_t}, state_in=memory)
                    action_t = model.pi_head.sample(latents["pi_logits"], deterministic=False)
                    torch.cuda.synchronize()
                    action = {k: v[0, 0].detach().cpu().numpy() for k, v in action_t.items()}
                    if int(action.get("camera", 60)) != 60:  # 60 is center no-op bin in 11x11 camera grid
                        cam_nonzero += 1
                    if int(action.get("buttons", 0)) != 0:
                        btn_nonzero += 1

                    obs, _r, terminated, truncated, info = sim.step(action)
                    tick_dts.append(time.perf_counter() - t0)
                    if terminated or truncated:
                        break

                inv_after = inventory_counts(info)
                delta = {k: inv_after[k] - inv_before.get(k, 0) for k in set(inv_after) | set(inv_before) if inv_after[k] - inv_before.get(k, 0) != 0}
                rec = {
                    "order": idx + 1,
                    "prompt": prompt,
                    "ticks": len(tick_dts),
                    "mean_hz": round(len(tick_dts) / sum(tick_dts), 2),
                    "inv_delta": delta,
                    "inv_after": summarize_inventory(info),
                    "ssim_3s_mean": round(float(np.mean(ssim_3s)), 4) if ssim_3s else None,
                    "ssim_3s_max": round(float(np.max(ssim_3s)), 4) if ssim_3s else None,
                    "ssim_ge_096_count": sum(1 for s in ssim_3s if s >= 0.96),
                    "camera_active_pct": round(100.0 * cam_nonzero / max(1, len(tick_dts)), 1),
                    "buttons_active_pct": round(100.0 * btn_nonzero / max(1, len(tick_dts)), 1),
                }
                results.append(rec)
                print(f"[probe] {idx+1}/{len(DEFAULT_PROMPTS)} {prompt!r:20s} | {rec['mean_hz']:5.1f} Hz | delta={delta} | ssim3s(mean/max)={rec['ssim_3s_mean']}/{rec['ssim_3s_max']} | cam={rec['camera_active_pct']}% btn={rec['buttons_active_pct']}%", flush=True)
    finally:
        for pkt in stream.encode():
            container.mux(pkt)
        container.close()
        sim.close()

    summary = {
        "run_id": f"probe_{stamp}",
        "timestamp_utc": stamp,
        "ticks_per_prompt": args.ticks_per_prompt,
        "cfg_lambda": args.cfg_lambda,
        "reset_memory": args.reset_memory,
        "seed": args.seed,
        "biome": args.biome,
        "video_path": str(video_path),
        "results": results,
    }
    print("=== PROBE SUMMARY ===", flush=True)
    print(json.dumps(summary, indent=2), flush=True)
    if args.run_record is not None:
        args.run_record.parent.mkdir(parents=True, exist_ok=True)
        args.run_record.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
