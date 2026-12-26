"""CUDA synthetic smoke test for Rocket3Agent (no Minecraft simulator needed).

Verifies checkpoint download/load, forward pass, auxiliary head shapes/values
(vpred, visibility=sigmoid(exist), target_point, target_bbox), action sampling,
VRAM usage, and steady-state latency/Hz.
"""

from __future__ import annotations

import argparse
import json
import time

import numpy as np
import torch

from agents.rocket3_agent import Rocket3Agent
from harness.interfaces import GoalSpec


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=str, default=None, help="Optional local rocket3.ckpt path")
    parser.add_argument("--repo-id", type=str, default="CraftJarvis/ROCKET-3-1.5x")
    parser.add_argument("--filename", type=str, default="rocket3.ckpt")
    parser.add_argument("--device", type=str, default="cuda")
    parser.add_argument("--dtype", type=str, default="bf16")
    parser.add_argument("--warmup", type=int, default=5)
    parser.add_argument("--steps", type=int, default=30)
    args = parser.parse_args()

    if args.device == "cuda" and not torch.cuda.is_available():
        raise SystemExit("CUDA requested but not available.")

    if args.device == "cuda":
        torch.cuda.reset_peak_memory_stats()

    t_load0 = time.perf_counter()
    agent = Rocket3Agent(
        repo_id=args.repo_id,
        filename=args.filename,
        checkpoint_path=args.checkpoint,
        device=args.device,
        dtype=args.dtype,
    )
    load_sec = time.perf_counter() - t_load0

    rng = np.random.default_rng(0)
    goal_img = rng.integers(0, 255, size=(360, 640, 3), dtype=np.uint8)
    obs_img = rng.integers(0, 255, size=(224, 224, 3), dtype=np.uint8)

    agent.set_goal(
        GoalSpec(
            skill_id="acquire_resource",
            instruction="Mine the wood block in the center",
            interaction_type="mine",
            target_bbox_yxyx=(350, 420, 650, 580),
            goal_image=goal_img,
        )
    )
    assert agent.has_target_mask, "Expected non-empty goal mask"

    dts_ms: list[float] = []
    last_action = None
    last_ctx = None
    for i in range(args.warmup + args.steps):
        t0 = time.perf_counter()
        action, ctx = agent.act({"image": obs_img})
        dt_ms = (time.perf_counter() - t0) * 1e3
        if i >= args.warmup:
            dts_ms.append(dt_ms)
        last_action = action
        last_ctx = ctx

    assert last_action is not None and {"buttons", "camera"} <= set(last_action.keys())
    assert last_ctx is not None
    assert last_ctx.value is not None and np.isfinite(last_ctx.value)
    assert last_ctx.visibility is not None and 0.0 <= last_ctx.visibility <= 1.0
    assert last_ctx.target_point is not None and len(last_ctx.target_point) == 2
    assert last_ctx.target_bbox is not None and len(last_ctx.target_bbox) == 4

    mean_ms = float(np.mean(dts_ms))
    p95_ms = float(np.percentile(dts_ms, 95))
    peak_vram_mb = (
        round(torch.cuda.max_memory_allocated() / (1024 ** 2), 1)
        if args.device == "cuda"
        else 0.0
    )

    report = {
        "checkpoint": agent.checkpoint_path,
        "device": str(agent.device),
        "dtype": args.dtype,
        "load_sec": round(load_sec, 2),
        "num_view_tokens": agent.policy.num_view_tokens,
        "use_prev_action": agent.policy.use_prev_action,
        "steps_timed": args.steps,
        "mean_ms": round(mean_ms, 2),
        "p95_ms": round(p95_ms, 2),
        "mean_hz": round(1000.0 / mean_ms, 2),
        "peak_torch_vram_mb": peak_vram_mb,
        "sample_ctx": {
            "value": round(last_ctx.value, 4),
            "visibility": round(last_ctx.visibility, 4),
            "target_point": [round(x, 4) for x in last_ctx.target_point],
            "target_bbox": [round(x, 4) for x in last_ctx.target_bbox],
        },
        "action_keys": sorted(last_action.keys()),
    }
    print(json.dumps(report, indent=2), flush=True)


if __name__ == "__main__":
    main()
