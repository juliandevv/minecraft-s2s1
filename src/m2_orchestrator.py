"""Milestone 2: Async System 2 (cloud VLM) + System 1 (20 Hz STEVE-1) loop.

Core invariant: System 2 runs in a background daemon thread and NEVER blocks
the 20 Hz System 1 motor loop. MineCLIP embeddings are recomputed only when
System 2 changes `skill_prompt`. Includes a 3-second SSIM stall watchdog and
deterministic crafting/equip fallback tools.
"""

from __future__ import annotations

import argparse
import collections
import datetime as dt
import json
import os
import platform
import socket
import subprocess
import threading
import time
from pathlib import Path
from typing import Any

import av
import numpy as np
import torch
import urllib3.util.connection as urllib3_cn
from PIL import Image
from skimage.metrics import structural_similarity as ssim

from system2 import System2Decision, System2Orchestrator
from tools import execute_fallback_command, parse_inventory, summarize_inventory

try:
    import tomllib
except ModuleNotFoundError:
    import tomli as tomllib


def force_ipv4() -> None:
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


def to_gray_thumb(frame_rgb: np.ndarray, size: int = 64) -> np.ndarray:
    img = Image.fromarray(frame_rgb).convert("L").resize((size, size), Image.BILINEAR)
    return np.asarray(img, dtype=np.uint8)


class SharedBridge:
    """Lock-protected state shared between the 20 Hz main loop and S2 thread."""

    def __init__(self, initial_skill: str, history_length: int) -> None:
        self.lock = threading.Lock()
        self.replan_event = threading.Event()
        self.stop_event = threading.Event()

        self.latest_frame: np.ndarray | None = None
        self.latest_inventory: str = "empty"
        self.current_skill: str = initial_skill
        self.current_tick: int = 0
        self.skill_start_tick: int = 0
        self.last_inv_change_tick: int = 0
        self.stall_pending: bool = False
        self.history: collections.deque[str] = collections.deque(maxlen=history_length)

        self.pending_decision: System2Decision | None = None
        self.events: list[dict[str, Any]] = []

    def update_snapshot(self, tick: int, frame: np.ndarray, inv_summary: str) -> None:
        with self.lock:
            self.current_tick = tick
            self.latest_frame = frame
            if inv_summary != self.latest_inventory:
                self.last_inv_change_tick = tick
                self.latest_inventory = inv_summary

    def trigger_stall(self, tick: int, score: float) -> None:
        with self.lock:
            self.stall_pending = True
            self.history.append(
                f"tick {tick}: STALL watchdog fired (SSIM={score:.3f}) while running '{self.current_skill}' — pick a DIFFERENT skill!"
            )
            self.events.append(
                {"tick": tick, "type": "stall_watchdog", "ssim": round(score, 4), "skill": self.current_skill}
            )
        self.replan_event.set()

    def push_history(self, entry: str) -> None:
        with self.lock:
            self.history.append(entry)

    def read_for_s2(self) -> tuple[int, np.ndarray | None, str, str, list[str], bool, int, int]:
        with self.lock:
            frame = None if self.latest_frame is None else self.latest_frame.copy()
            stalled = self.stall_pending
            self.stall_pending = False
            return (
                self.current_tick,
                frame,
                self.latest_inventory,
                self.current_skill,
                list(self.history),
                stalled,
                max(0, self.current_tick - self.skill_start_tick),
                max(0, self.current_tick - self.last_inv_change_tick),
            )

    def post_decision(self, tick: int, decision: System2Decision | None, meta: dict[str, Any], stalled: bool) -> None:
        with self.lock:
            evt: dict[str, Any] = {"tick": tick, "type": "s2_call", "stalled_trigger": stalled, **meta}
            if decision is not None:
                evt["decision"] = decision.model_dump()
                self.pending_decision = decision
            self.events.append(evt)

    def consume_decision(self) -> System2Decision | None:
        with self.lock:
            dec = self.pending_decision
            self.pending_decision = None
            return dec


def s2_worker_loop(
    bridge: SharedBridge,
    s2: System2Orchestrator,
    goal: str,
    poll_interval_sec: float,
) -> None:
    while not bridge.stop_event.is_set():
        # Wait for either poll_interval_sec or immediate stall replan trigger
        bridge.replan_event.wait(timeout=poll_interval_sec)
        bridge.replan_event.clear()
        if bridge.stop_event.is_set():
            break

        tick, frame, inv_summary, current_skill, history, stalled, ticks_on_skill, ticks_since_inv = bridge.read_for_s2()
        if frame is None:
            continue

        decision, meta = s2.decide(
            frame_rgb=frame,
            goal=goal,
            inventory_summary=inv_summary,
            current_skill=current_skill,
            history=history,
            stalled=stalled,
            ticks_on_skill=ticks_on_skill,
            ticks_since_inv_change=ticks_since_inv,
        )
        bridge.post_decision(tick, decision, meta, stalled)
        if decision is not None:
            print(
                f"[s2 @ tick {tick}] skill={decision.skill_prompt!r} status={decision.status} "
                f"fb={decision.fallback_command!r} ({meta.get('latency_ms')} ms, "
                f"tok={meta.get('input_tokens')}/{meta.get('output_tokens')}) | {decision.observation}",
                flush=True,
            )
        elif meta.get("skipped") != "backoff":
            print(f"[s2 @ tick {tick}] ERROR: {meta}", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description="Milestone 2: Async System 2 + System 1 Minecraft loop")
    parser.add_argument("--config", type=Path, default=Path("configs/default.toml"))
    parser.add_argument(
        "--goal",
        type=str,
        default="Gather wood logs from nearby trees, craft planks, sticks, a crafting table, and a wooden pickaxe.",
    )
    parser.add_argument("--ticks", type=int, default=600, help="Total ticks (600 = 30s at 20 Hz)")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--biome", type=str, default="forest")
    parser.add_argument("--checkpoint", type=str, default="CraftJarvis/MineStudio_STEVE-1.official")
    parser.add_argument("--out-dir", type=Path, default=Path("outputs/m2"))
    parser.add_argument("--run-record", type=Path, default=None)
    parser.add_argument("--no-tools", action="store_true", help="Disable custom fallback_command tools (pure S2<->S1 test)")
    parser.add_argument("--reset-memory-on-switch", action="store_true", help="Reset STEVE-1 recurrent memory when skill changes")
    parser.add_argument("--empty-hand-on-switch", action="store_true", help="Select an empty hotbar slot on skill switch so STEVE-1 does not place gathered blocks")
    parser.add_argument("--min-skill-ticks", type=int, default=0, help="Minimum ticks to dwell on a skill before allowing non-emergency switches")
    parser.add_argument("--poll-interval", type=float, default=None, help="Override [system2].poll_interval_sec")
    parser.add_argument("--no-action-mask", action="store_true", help="Disable skill-scoped action masking")
    parser.add_argument("--allow-gui", action="store_true")
    args = parser.parse_args()

    if not args.allow_gui and os.environ.get("DISPLAY") == ":0":
        raise SystemExit("Refusing to run on DISPLAY=:0 — use scripts/run_headless.sh or --allow-gui.")

    force_ipv4()
    cfg = load_config(args.config)
    sim_cfg = cfg["sim"]
    s1_cfg = cfg["system1"]
    s2_cfg = cfg["system2"]
    wd_cfg = cfg["watchdog"]
    allowed_skills: list[str] = list(cfg["skills"]["allowed"])
    gathering_skills: set[str] = set(cfg["skills"].get("gathering", ["chop trees", "get dirt", "dig down", "mine stone"]))
    skill_cfg_map: dict[str, float] = {k: float(v) for k, v in cfg["skills"].get("cfg_lambda", {}).items()}
    mask_enabled = not args.no_action_mask

    target_hz = float(sim_cfg.get("target_hz", 20))
    obs_size = tuple(sim_cfg.get("obs_size", [128, 128]))
    render_size = tuple(sim_cfg.get("render_size", [640, 360]))
    cfg_lambda = float(s1_cfg.get("cfg_lambda", 6.0))
    amp_dtype = resolve_amp_dtype(s1_cfg.get("dtype", "bf16"))
    initial_skill = s1_cfg.get("default_prompt", "chop trees")

    s2 = System2Orchestrator(
        model=s2_cfg["model"],
        allowed_skills=allowed_skills,
        media_resolution=s2_cfg.get("media_resolution", "medium"),
        thinking_level=s2_cfg.get("thinking_level", "minimal"),
        frame_max_dim=int(s2_cfg.get("frame_max_dim", 512)),
        enable_tools=not args.no_tools,
    )

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type != "cuda":
        raise SystemExit("CUDA GPU is required for STEVE-1.")

    args.out_dir.mkdir(parents=True, exist_ok=True)
    run_stamp = dt.datetime.now(dt.timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    video_path = args.out_dir / f"m2_{run_stamp}.mp4"
    events_path = args.out_dir / f"m2_{run_stamp}_events.jsonl"

    print(
        f"[m2] S1=STEVE-1 ({amp_dtype}) | S2={s2_cfg['model']} (poll={s2_cfg['poll_interval_sec']}s) | "
        f"ticks={args.ticks} | goal={args.goal!r}",
        flush=True,
    )

    from minestudio.models import SteveOnePolicy
    from minestudio.simulator import MinecraftSim
    from minestudio.simulator.entry import check_engine

    check_engine(skip_confirmation=True)
    torch.cuda.reset_peak_memory_stats()
    model = SteveOnePolicy.from_pretrained(args.checkpoint).to(device).eval()

    embed_cache: dict[str, dict[str, Any]] = {}

    def get_condition(skill: str) -> dict[str, Any]:
        if skill not in embed_cache:
            scale = skill_cfg_map.get(skill, cfg_lambda)
            print(f"[s1] encoding skill {skill!r} with cfg_lambda={scale}", flush=True)
            with torch.inference_mode():
                embed_cache[skill] = model.prepare_condition({"cond_scale": scale, "text": skill})
        return embed_cache[skill]

    condition = get_condition(initial_skill)
    with torch.inference_mode():
        memory = model.initial_state(condition, batch_size=1)

    sim = MinecraftSim(
        action_type="agent",
        obs_size=obs_size,
        render_size=render_size,
        seed=args.seed,
        preferred_spawn_biome=args.biome,
    )
    obs, info = sim.reset()

    first_frame = np.ascontiguousarray(info.get("pov", obs["image"]), dtype=np.uint8)
    h, w = first_frame.shape[:2]
    container = av.open(str(video_path), mode="w")
    stream = container.add_stream("libx264", rate=int(target_hz))
    stream.width = w
    stream.height = h
    stream.pix_fmt = "yuv420p"

    bridge = SharedBridge(initial_skill=initial_skill, history_length=int(s2_cfg.get("history_length", 5)))
    bridge.events.append({
        "tick": 0,
        "type": "meta",
        "goal": args.goal,
        "model": s2_cfg["model"],
        "min_skill_ticks": args.min_skill_ticks,
        "empty_hand_on_switch": args.empty_hand_on_switch,
    })
    bridge.update_snapshot(0, first_frame, summarize_inventory(info))

    poll_interval = float(args.poll_interval if args.poll_interval is not None else s2_cfg.get("poll_interval_sec", 4.0))
    worker = threading.Thread(
        target=s2_worker_loop,
        args=(bridge, s2, args.goal, poll_interval),
        daemon=True,
    )
    worker.start()
    # Kick an immediate initial S2 plan at tick 0
    bridge.replan_event.set()

    wd_enabled = bool(wd_cfg.get("enabled", True))
    wd_window_ticks = max(20, int(float(wd_cfg.get("window_sec", 3.0)) * target_hz))
    wd_thresh = float(wd_cfg.get("ssim_stall_threshold", 0.96))
    thumb_ring: collections.deque[tuple[int, np.ndarray]] = collections.deque(maxlen=wd_window_ticks + 5)
    last_stall_tick = -wd_window_ticks

    tick_dts: list[float] = []
    skill_switches = 0
    tool_calls = 0
    stall_triggers = 0
    masked_counts = {"use": 0, "hotbar": 0, "inventory": 0, "drop": 0}
    current_skill = initial_skill
    last_ssim: float | None = None
    peak_smi_mb = get_nvidia_smi_mem_mb() or 0

    try:
        with torch.inference_mode():
            for tick in range(args.ticks):
                t0 = time.perf_counter()

                frame = np.ascontiguousarray(info.get("pov", obs["image"]), dtype=np.uint8)
                av_frame = av.VideoFrame.from_ndarray(frame, format="rgb24")
                for packet in stream.encode(av_frame):
                    container.mux(packet)

                # Update snapshot for background S2 thread (every 5 ticks to keep overhead tiny)
                if tick % 5 == 0:
                    bridge.update_snapshot(tick, frame, summarize_inventory(info))

                # 3-second SSIM stall watchdog (check every 10 ticks)
                if wd_enabled and tick % 10 == 0:
                    thumb = to_gray_thumb(frame)
                    thumb_ring.append((tick, thumb))
                    if len(thumb_ring) >= 2 and (tick - thumb_ring[0][0]) >= wd_window_ticks:
                        score = float(ssim(thumb_ring[0][1], thumb))
                        last_ssim = score
                        if score >= wd_thresh and (tick - last_stall_tick) >= wd_window_ticks:
                            stall_triggers += 1
                            last_stall_tick = tick
                            if args.reset_memory_on_switch:
                                memory = model.initial_state(condition, batch_size=1)
                            bridge.trigger_stall(tick, score)
                            print(f"[watchdog @ tick {tick}] STALL detected (SSIM={score:.4f} >= {wd_thresh})", flush=True)

                # Log periodic state snapshot for HUD overlay (every 20 ticks = 1s)
                if tick % 20 == 0:
                    recent_window = tick_dts[-20:] if tick_dts else [0.05]
                    recent_hz = len(recent_window) / max(1e-6, sum(recent_window))
                    with bridge.lock:
                        bridge.events.append({
                            "tick": tick,
                            "type": "state",
                            "skill": current_skill,
                            "inv": summarize_inventory(info),
                            "hz": round(recent_hz, 1),
                            "ssim": round(last_ssim, 3) if last_ssim is not None else None,
                        })

                # Non-blocking check for new System 2 decision
                dec = bridge.consume_decision()
                if dec is not None:
                    if dec.fallback_command and not args.no_tools:
                        ok, msg, obs, info = execute_fallback_command(sim, dec.fallback_command, obs, info)
                        tool_calls += 1
                        bridge.push_history(f"tick {tick}: tool {dec.fallback_command} -> {'OK' if ok else 'FAIL'} ({msg})")
                        with bridge.lock:
                            bridge.events.append({"tick": tick, "type": "tool", "cmd": dec.fallback_command, "ok": ok, "msg": msg})
                        print(f"[tool @ tick {tick}] {dec.fallback_command} -> ok={ok}: {msg}", flush=True)

                    if dec.skill_prompt != current_skill:
                        ticks_on_cur = tick - bridge.skill_start_tick
                        is_emergency = (dec.skill_prompt == "swim") or ((tick - last_stall_tick) <= 80)
                        if args.min_skill_ticks > 0 and ticks_on_cur < args.min_skill_ticks and not is_emergency:
                            print(
                                f"[dwell @ tick {tick}] holding {current_skill!r} ({ticks_on_cur}/{args.min_skill_ticks} ticks); "
                                f"deferred switch to {dec.skill_prompt!r}",
                                flush=True,
                            )
                        else:
                            if args.empty_hand_on_switch:
                                slots = parse_inventory(info)
                                empty_slot = next((s + 1 for s in range(9) if s not in slots), None)
                                if empty_slot is not None:
                                    _ok, _msg, obs, info = execute_fallback_command(sim, f"hotbar:{empty_slot}", obs, info)
                                    print(f"[hand @ tick {tick}] selected empty hotbar slot {empty_slot}", flush=True)
                            current_skill = dec.skill_prompt
                            condition = get_condition(current_skill)
                            if args.reset_memory_on_switch:
                                memory = model.initial_state(condition, batch_size=1)
                            skill_switches += 1
                            with bridge.lock:
                                bridge.current_skill = current_skill
                                bridge.skill_start_tick = tick
                            bridge.push_history(f"tick {tick}: switched skill -> '{current_skill}'")
                            print(f"[switch @ tick {tick}] -> {current_skill!r} (reset_mem={args.reset_memory_on_switch})", flush=True)

                # System 1 (STEVE-1) forward pass
                img_t = torch.from_numpy(obs["image"]).to(device=device, non_blocking=True).unsqueeze(0).unsqueeze(0)
                if amp_dtype is not None:
                    with torch.amp.autocast("cuda", dtype=amp_dtype):
                        latents, memory = model(condition, input={"image": img_t}, state_in=memory)
                else:
                    latents, memory = model(condition, input={"image": img_t}, state_in=memory)
                action_t = model.pi_head.sample(latents["pi_logits"], deterministic=False)
                torch.cuda.synchronize()

                action = {k: v[0, 0].detach().cpu().numpy() for k, v in action_t.items()}
                if mask_enabled:
                    env_action = sim.agent_action_to_env_action(action)
                    if int(np.asarray(env_action.get("inventory", 0)).item()) != 0:
                        masked_counts["inventory"] += 1
                    env_action["inventory"] = 0
                    if int(np.asarray(env_action.get("drop", 0)).item()) != 0:
                        masked_counts["drop"] += 1
                    env_action["drop"] = 0
                    for s_i in range(1, 10):
                        if int(np.asarray(env_action.get(f"hotbar.{s_i}", 0)).item()) != 0:
                            masked_counts["hotbar"] += 1
                        env_action[f"hotbar.{s_i}"] = 0
                    if current_skill in gathering_skills:
                        if int(np.asarray(env_action.get("use", 0)).item()) != 0:
                            masked_counts["use"] += 1
                        env_action["use"] = 0
                    raw_obs, reward, done, raw_info = sim.env.step(env_action)
                    obs, info = sim._wrap_obs_info(raw_obs, raw_info)
                    terminated, truncated = bool(done), False
                else:
                    obs, reward, terminated, truncated, info = sim.step(action)

                tick_dts.append(time.perf_counter() - t0)

                if (tick + 1) % 100 == 0:
                    cur_smi = get_nvidia_smi_mem_mb() or 0
                    peak_smi_mb = max(peak_smi_mb, cur_smi)
                    recent_hz = 100.0 / sum(tick_dts[-100:])
                    print(
                        f"[m2] tick {tick+1}/{args.ticks} | recent={recent_hz:.1f} Hz | "
                        f"skill={current_skill!r} | inv={summarize_inventory(info)} | vram={cur_smi} MiB",
                        flush=True,
                    )

                if terminated or truncated:
                    break
    finally:
        bridge.stop_event.set()
        bridge.replan_event.set()
        worker.join(timeout=5.0)
        for packet in stream.encode():
            container.mux(packet)
        container.close()
        sim.close()

    with events_path.open("w", encoding="utf-8") as f:
        for evt in bridge.events:
            f.write(json.dumps(evt) + "\n")

    steady = tick_dts[5:] if len(tick_dts) > 10 else tick_dts
    mean_tick_ms = float(np.mean(steady) * 1e3)
    p95_tick_ms = float(np.percentile(steady, 95) * 1e3)
    mean_hz = 1000.0 / mean_tick_ms
    peak_torch_mb = round(torch.cuda.max_memory_allocated() / (1024 ** 2), 1)
    peak_smi_mb = max(peak_smi_mb, get_nvidia_smi_mem_mb() or 0)

    summary = {
        "run_id": f"m2_{run_stamp}",
        "timestamp_utc": run_stamp,
        "milestone": "M2",
        "host": platform.node(),
        "gpu": torch.cuda.get_device_name(0),
        "git_sha": get_git_sha(Path.cwd()),
        "config": str(args.config),
        "goal": args.goal,
        "s2_model": s2_cfg["model"],
        "cfg_lambda_default": cfg_lambda,
        "skill_cfg_lambda": {s: skill_cfg_map.get(s, cfg_lambda) for s in embed_cache},
        "watchdog_enabled": wd_enabled,
        "action_mask_enabled": mask_enabled,
        "masked_counts": masked_counts,
        "tools_enabled": not args.no_tools,
        "reset_memory_on_switch": args.reset_memory_on_switch,
        "ticks_completed": len(tick_dts),
        "mean_hz": round(mean_hz, 2),
        "mean_tick_ms": round(mean_tick_ms, 2),
        "p95_tick_ms": round(p95_tick_ms, 2),
        "peak_torch_vram_mb": peak_torch_mb,
        "peak_nvidia_smi_vram_mb": peak_smi_mb,
        "skill_switches": skill_switches,
        "cached_skills": list(embed_cache.keys()),
        "tool_calls": tool_calls,
        "stall_triggers": stall_triggers,
        "final_inventory": summarize_inventory(info),
        "s2_stats": s2.stats.summary(),
        "video_path": str(video_path),
        "events_path": str(events_path),
    }

    print("=== M2 SUMMARY ===", flush=True)
    print(json.dumps(summary, indent=2), flush=True)

    if args.run_record is not None:
        args.run_record.parent.mkdir(parents=True, exist_ok=True)
        args.run_record.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
        print(f"[m2] wrote run record to {args.run_record}", flush=True)


if __name__ == "__main__":
    main()
