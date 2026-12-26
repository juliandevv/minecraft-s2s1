"""Comprehensive single-task breadth experiment for STEVE-1 (pure System 1).

Runs ~20 isolated 1-task trials (300 ticks = 15s each) inside ONE persistent
MinecraftSim session to avoid 27s cold boots between trials. Resets player
state, biome, inventory, and STEVE-1 recurrent memory cleanly between trials,
decodes exact MineStudio env actions (buttons, camera, hotbar), tracks
inventory gains/losses, player displacement/pitch, 3s SSIM stalls, and writes
both a detailed JSON run record and a single stitched, HUD-labeled MP4.
"""

from __future__ import annotations

import argparse
import collections
import datetime as dt
import json
import math
import os
import platform
import socket
import subprocess
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import av
import numpy as np
import torch
import urllib3.util.connection as urllib3_cn
from PIL import Image, ImageDraw, ImageFont
from skimage.metrics import structural_similarity as ssim

from tools import inventory_counts, summarize_inventory


@dataclass(frozen=True)
class TrialSpec:
    trial_id: str
    category: str
    prompt: str
    biome: str
    cfg_lambda: float = 6.0
    seed_items: tuple[tuple[str, int], ...] = ()
    select_slot: int | None = None
    extra_cmds: tuple[str, ...] = ()
    notes: str = ""


TRIALS: list[TrialSpec] = [
    # --- Wood (forest) ---
    TrialSpec("wood_chop_trees", "wood", "chop trees", "forest", 6.0),
    TrialSpec("wood_chop_down_tree", "wood", "chop down a tree", "forest", 6.0),
    TrialSpec("wood_gather_wood", "wood", "gather wood", "forest", 6.0),
    # --- Dirt / Digging (plains) ---
    TrialSpec("dirt_get_cfg6", "dirt", "get dirt", "plains", 6.0),
    TrialSpec("dirt_get_cfg35", "dirt", "get dirt", "plains", 3.5),
    TrialSpec("dirt_collect_cfg6", "dirt", "collect dirt", "plains", 6.0),
    TrialSpec("dirt_dig_dirt_cfg6", "dirt", "dig dirt", "plains", 6.0),
    TrialSpec("dirt_dig_hole", "dirt", "dig a hole", "plains", 6.0),
    TrialSpec("dirt_dig_down", "dirt", "dig down", "plains", 6.0),
    # --- Stone / Mining (mountains for exposed surface stone) ---
    TrialSpec("stone_mine_bare", "stone", "mine stone", "mountains", 6.0),
    TrialSpec(
        "stone_mine_pickaxe",
        "stone",
        "mine stone",
        "mountains",
        6.0,
        seed_items=(("wooden_pickaxe", 1),),
        select_slot=1,
        notes="Seeded with wooden_pickaxe in hotbar slot 1",
    ),
    # --- Movement / Recovery ---
    TrialSpec("move_explore", "movement", "explore", "forest", 6.0),
    TrialSpec("move_walk_forward", "movement", "walk forward", "plains", 6.0),
    TrialSpec("move_look_around", "movement", "look around", "forest", 6.0),
    TrialSpec("move_climb_up", "movement", "climb up", "mountains", 6.0),
    TrialSpec("move_swim", "movement", "swim", "river", 6.0),
    # --- Building (seeded with 32 dirt in hotbar slot 1) ---
    TrialSpec(
        "build_dirt_tower",
        "building",
        "build a dirt tower",
        "plains",
        6.0,
        seed_items=(("dirt", 32),),
        select_slot=1,
        notes="Seeded with 32 dirt in hotbar slot 1",
    ),
    TrialSpec(
        "build_place_dirt",
        "building",
        "place dirt blocks",
        "plains",
        6.0,
        seed_items=(("dirt", 32),),
        select_slot=1,
        notes="Seeded with 32 dirt in hotbar slot 1",
    ),
    # --- Other ---
    TrialSpec(
        "other_kill_sheep",
        "other",
        "kill sheep",
        "plains",
        6.0,
        extra_cmds=(
            "/summon minecraft:sheep ~3 ~1 ~3",
            "/summon minecraft:sheep ~-3 ~1 ~4",
        ),
        notes="Plains + 2 summoned sheep nearby (~3-4 blocks away)",
    ),
    TrialSpec("other_break_flowers", "other", "break flowers", "flower_forest", 6.0),
]

BUTTON_KEYS = (
    "attack",
    "use",
    "forward",
    "back",
    "left",
    "right",
    "jump",
    "sprint",
    "sneak",
    "drop",
    "inventory",
)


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


def load_font(size: int = 12) -> ImageFont.ImageFont:
    for candidate in (
        "/usr/share/fonts/truetype/dejavu/DejaVuSansMono.ttf",
        "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
        "C:/Windows/Fonts/consola.ttf",
    ):
        if Path(candidate).exists():
            try:
                return ImageFont.truetype(candidate, size=size)
            except Exception:
                pass
    return ImageFont.load_default()


def to_gray_thumb(frame_rgb: np.ndarray, size: int = 64) -> np.ndarray:
    return np.asarray(
        Image.fromarray(frame_rgb).convert("L").resize((size, size), Image.BILINEAR),
        dtype=np.uint8,
    )


def extract_pose(info: dict[str, Any]) -> dict[str, float] | None:
    pos = info.get("player_pos")
    if isinstance(pos, dict) and "x" in pos and "y" in pos and "z" in pos:
        return {
            "x": float(pos["x"]),
            "y": float(pos["y"]),
            "z": float(pos["z"]),
            "pitch": float(pos.get("pitch", 0.0)),
            "yaw": float(pos.get("yaw", 0.0)),
        }
    return None


def run_cmd_settle(
    sim: Any, cmd: str, settle_ticks: int = 2
) -> tuple[dict[str, Any], dict[str, Any]]:
    raw_obs, _r, _done, raw_info = sim.env.execute_cmd(cmd)
    obs, info = sim._wrap_obs_info(raw_obs, raw_info)
    for _ in range(settle_ticks):
        obs, _r, _term, _trunc, info = sim.step(sim.noop_action())
    return obs, info


def select_hotbar_slot(
    sim: Any, slot_1_to_9: int, settle_ticks: int = 2
) -> tuple[dict[str, Any], dict[str, Any]]:
    env_action = sim.env.noop_action()
    env_action[f"hotbar.{slot_1_to_9}"] = 1
    raw_obs, _r, _done, raw_info = sim.env.step(env_action)
    obs, info = sim._wrap_obs_info(raw_obs, raw_info)
    for _ in range(settle_ticks):
        obs, _r, _term, _trunc, info = sim.step(sim.noop_action())
    return obs, info


def reset_trial_state(
    sim: Any,
    spec: TrialSpec,
    trial_idx: int,
    obs: dict[str, Any],
    info: dict[str, Any],
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Cleanly reset player inventory, health, time, weather, and biome."""
    # Spread trials far apart so every trial gets fresh untouched terrain
    tp_x = (trial_idx + 1) * 450
    tp_z = (trial_idx + 1) * 250

    for cmd in (
        "/clear @p",
        "/time set 1000",
        "/weather clear",
        "/effect give @p minecraft:instant_health 1 10",
        "/effect give @p minecraft:saturation 1 10",
        "/kill @e[type=item]",
    ):
        obs, info = run_cmd_settle(sim, cmd, settle_ticks=1)

    # Teleport to target biome and let chunks + gravity settle
    obs, info = run_cmd_settle(
        sim, f"/teleportbiome @a {spec.biome} {tp_x} ~0 {tp_z}", settle_ticks=15
    )

    # Ensure hotbar starts at slot 1 by default
    obs, info = select_hotbar_slot(sim, spec.select_slot or 1, settle_ticks=2)

    # Seed starter items if requested
    for item_id, count in spec.seed_items:
        obs, info = run_cmd_settle(
            sim, f"/give @p minecraft:{item_id} {count}", settle_ticks=3
        )
    if spec.select_slot is not None:
        obs, info = select_hotbar_slot(sim, spec.select_slot, settle_ticks=2)

    # Run any trial-specific setup commands (e.g. summon sheep)
    for cmd in spec.extra_cmds:
        obs, info = run_cmd_settle(sim, cmd, settle_ticks=3)

    return obs, info


def annotate_frame(
    frame_rgb: np.ndarray,
    trial_num: int,
    total_trials: int,
    spec: TrialSpec,
    tick: int,
    total_ticks: int,
    inv_str: str,
    stats_line: str,
    font_sm: ImageFont.ImageFont,
    font_md: ImageFont.ImageFont,
) -> np.ndarray:
    img = Image.fromarray(frame_rgb).convert("RGBA")
    w, h = img.size
    overlay = Image.new("RGBA", (w, h), (0, 0, 0, 0))
    draw = ImageDraw.Draw(overlay)

    # Top bar
    draw.rectangle([(0, 0), (w, 40)], fill=(12, 16, 24, 195))
    top1 = (
        f"[{trial_num:02d}/{total_trials:02d}] \"{spec.prompt}\" "
        f"(cfg={spec.cfg_lambda}, {spec.biome}) | T:{tick:03d}/{total_ticks}"
    )
    draw.text((8, 4), top1, fill=(240, 246, 255, 255), font=font_md)
    draw.text((8, 22), f"INV: {inv_str[:82]}", fill=(180, 235, 190, 255), font=font_sm)

    # Bottom bar
    draw.rectangle([(0, h - 24), (w, h)], fill=(12, 16, 24, 195))
    draw.text((8, h - 19), stats_line, fill=(255, 210, 120, 255), font=font_sm)

    return np.asarray(Image.alpha_composite(img, overlay).convert("RGB"), dtype=np.uint8)


def main() -> None:
    parser = argparse.ArgumentParser(description="STEVE-1 single-task behavioral breadth experiment")
    parser.add_argument("--ticks", type=int, default=300, help="Ticks per trial (default: 300 = 15s)")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--checkpoint", type=str, default="CraftJarvis/MineStudio_STEVE-1.official")
    parser.add_argument("--out-dir", type=Path, default=Path("outputs/breadth"))
    parser.add_argument("--run-record", type=Path, default=None)
    parser.add_argument("--only", type=str, default=None, help="Comma-separated trial_ids to run (debug)")
    args = parser.parse_args()

    if os.environ.get("DISPLAY") == ":0":
        raise SystemExit("Refusing to run on DISPLAY=:0 — use scripts/run_headless.sh")

    force_ipv4()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type != "cuda":
        raise SystemExit("CUDA GPU is required.")

    trials = TRIALS
    if args.only:
        wanted = {s.strip() for s in args.only.split(",") if s.strip()}
        trials = [t for t in TRIALS if t.trial_id in wanted]
        if not trials:
            raise SystemExit(f"No trials matched --only={args.only!r}")

    args.out_dir.mkdir(parents=True, exist_ok=True)
    stamp = dt.datetime.now(dt.timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    video_path = args.out_dir / f"breadth_{stamp}_labeled.mp4"

    from minestudio.models import SteveOnePolicy
    from minestudio.simulator import MinecraftSim
    from minestudio.simulator.entry import check_engine

    check_engine(skip_confirmation=True)
    torch.cuda.reset_peak_memory_stats()

    t_load = time.perf_counter()
    model = SteveOnePolicy.from_pretrained(args.checkpoint).to(device).eval()
    load_sec = time.perf_counter() - t_load
    print(f"[breadth] loaded STEVE-1 in {load_sec:.1f}s | gpu={torch.cuda.get_device_name(0)}", flush=True)

    t_boot = time.perf_counter()
    sim = MinecraftSim(
        action_type="agent",
        obs_size=(128, 128),
        render_size=(640, 360),
        seed=args.seed,
        preferred_spawn_biome="forest",
    )
    obs, info = sim.reset()
    boot_sec = time.perf_counter() - t_boot
    print(f"[breadth] MinecraftSim booted in {boot_sec:.1f}s | trials={len(trials)} x {args.ticks} ticks", flush=True)

    first_frame = np.ascontiguousarray(info.get("pov", obs["image"]), dtype=np.uint8)
    h, w = first_frame.shape[:2]
    container = av.open(str(video_path), mode="w")
    stream = container.add_stream("libx264", rate=20)
    stream.width = w
    stream.height = h
    stream.pix_fmt = "yuv420p"

    font_sm = load_font(12)
    font_md = load_font(13)

    cond_cache: dict[tuple[str, float], dict[str, Any]] = {}
    peak_smi_mb = get_nvidia_smi_mem_mb() or 0
    trial_results: list[dict[str, Any]] = []
    need_hard_reset = False

    try:
        with torch.inference_mode():
            for idx, spec in enumerate(trials):
                if need_hard_reset:
                    obs, info = sim.reset()
                    need_hard_reset = False

                obs, info = reset_trial_state(sim, spec, idx, obs, info)

                cond_key = (spec.prompt, spec.cfg_lambda)
                if cond_key not in cond_cache:
                    cond_cache[cond_key] = model.prepare_condition(
                        {"cond_scale": spec.cfg_lambda, "text": spec.prompt}
                    )
                condition = cond_cache[cond_key]
                # 100% isolated recurrent memory per trial
                memory = model.initial_state(condition, batch_size=1)

                inv_before = dict(inventory_counts(info))
                pose_before = extract_pose(info)

                btn_counts = {k: 0 for k in BUTTON_KEYS}
                hotbar_slot_counts = {i: 0 for i in range(1, 10)}
                hotbar_switch_ticks = 0
                cam_active_ticks = 0
                cam_pitch_deltas: list[float] = []
                cam_yaw_deltas: list[float] = []
                poses_pitch: list[float] = []
                poses_y: list[float] = []
                last_pose = pose_before

                ssim_3s: list[float] = []
                thumb_ring: collections.deque[tuple[int, np.ndarray]] = collections.deque(maxlen=70)
                step_dts: list[float] = []
                terminated_early = False

                for t in range(args.ticks):
                    frame = np.ascontiguousarray(info.get("pov", obs["image"]), dtype=np.uint8)

                    # 3-second SSIM sampling every 10 ticks
                    if t % 10 == 0:
                        thumb = to_gray_thumb(frame)
                        thumb_ring.append((t, thumb))
                        if len(thumb_ring) >= 2 and (t - thumb_ring[0][0]) >= 60:
                            ssim_3s.append(float(ssim(thumb_ring[0][1], thumb)))

                    # Measure pure System 1 + sim step timing (excluding video overlay)
                    t0 = time.perf_counter()
                    img_t = (
                        torch.from_numpy(obs["image"])
                        .to(device=device, non_blocking=True)
                        .unsqueeze(0)
                        .unsqueeze(0)
                    )
                    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                        latents, memory = model(condition, input={"image": img_t}, state_in=memory)
                    action_t = model.pi_head.sample(latents["pi_logits"], deterministic=False)
                    torch.cuda.synchronize()
                    action = {k: v[0, 0].detach().cpu().numpy() for k, v in action_t.items()}

                    # Decode exact env buttons & camera deltas
                    env_act = sim.agent_action_to_env_action(action)
                    for k in BUTTON_KEYS:
                        if int(np.asarray(env_act.get(k, 0)).item()) != 0:
                            btn_counts[k] += 1
                    hb_hit = False
                    for slot_i in range(1, 10):
                        if int(np.asarray(env_act.get(f"hotbar.{slot_i}", 0)).item()) != 0:
                            hotbar_slot_counts[slot_i] += 1
                            hb_hit = True
                    if hb_hit:
                        hotbar_switch_ticks += 1

                    cam = np.asarray(env_act.get("camera", [0.0, 0.0]), dtype=np.float64).reshape(-1)
                    d_pitch = float(cam[0]) if cam.size >= 1 else 0.0
                    d_yaw = float(cam[1]) if cam.size >= 2 else 0.0
                    cam_pitch_deltas.append(d_pitch)
                    cam_yaw_deltas.append(d_yaw)
                    if abs(d_pitch) > 1e-6 or abs(d_yaw) > 1e-6:
                        cam_active_ticks += 1

                    obs, _r, terminated, truncated, info = sim.step(action)
                    step_dts.append(time.perf_counter() - t0)

                    cur_pose = extract_pose(info)
                    if cur_pose is not None:
                        last_pose = cur_pose
                        poses_pitch.append(cur_pose["pitch"])
                        poses_y.append(cur_pose["y"])

                    # Encode labeled HUD frame
                    n_so_far = t + 1
                    atk_p = 100.0 * btn_counts["attack"] / n_so_far
                    use_p = 100.0 * btn_counts["use"] / n_so_far
                    fwd_p = 100.0 * btn_counts["forward"] / n_so_far
                    jmp_p = 100.0 * btn_counts["jump"] / n_so_far
                    last_s = f"{ssim_3s[-1]:.2f}" if ssim_3s else "--"
                    dy_str = (
                        f"{(last_pose['y'] - pose_before['y']):+.1f}"
                        if (pose_before and last_pose)
                        else "--"
                    )
                    stats_line = (
                        f"ATK:{atk_p:4.1f}% USE:{use_p:4.1f}% FWD:{fwd_p:4.1f}% JMP:{jmp_p:4.1f}% "
                        f"HB:{hotbar_switch_ticks:2d} | SSIM3s:{last_s} | dY:{dy_str}"
                    )
                    labeled = annotate_frame(
                        frame,
                        idx + 1,
                        len(trials),
                        spec,
                        n_so_far,
                        args.ticks,
                        summarize_inventory(info),
                        stats_line,
                        font_sm,
                        font_md,
                    )
                    av_frame = av.VideoFrame.from_ndarray(labeled, format="rgb24")
                    for pkt in stream.encode(av_frame):
                        container.mux(pkt)

                    if terminated or truncated:
                        terminated_early = True
                        need_hard_reset = True
                        break

                inv_after = dict(inventory_counts(info))
                all_items = sorted(set(inv_before) | set(inv_after))
                inv_gained = {
                    k: inv_after.get(k, 0) - inv_before.get(k, 0)
                    for k in all_items
                    if inv_after.get(k, 0) > inv_before.get(k, 0)
                }
                inv_lost = {
                    k: inv_before.get(k, 0) - inv_after.get(k, 0)
                    for k in all_items
                    if inv_before.get(k, 0) > inv_after.get(k, 0)
                }

                n_ticks = max(1, len(step_dts))
                steady = step_dts[5:] if len(step_dts) > 10 else step_dts
                mean_hz = len(steady) / max(1e-6, sum(steady))
                cur_smi = get_nvidia_smi_mem_mb() or 0
                peak_smi_mb = max(peak_smi_mb, cur_smi)

                button_pcts = {
                    k: round(100.0 * btn_counts[k] / n_ticks, 1)
                    for k in ("attack", "use", "forward", "back", "left", "right", "jump", "sprint", "sneak", "drop")
                }

                pose_stats: dict[str, Any] = {}
                if pose_before and last_pose:
                    dx = last_pose["x"] - pose_before["x"]
                    dz = last_pose["z"] - pose_before["z"]
                    dy = last_pose["y"] - pose_before["y"]
                    pose_stats = {
                        "displacement_xz": round(math.hypot(dx, dz), 2),
                        "displacement_y": round(dy, 2),
                        "y_min_delta": round(min(poses_y) - pose_before["y"], 2) if poses_y else 0.0,
                        "y_max_delta": round(max(poses_y) - pose_before["y"], 2) if poses_y else 0.0,
                        "pitch_mean_deg": round(float(np.mean(poses_pitch)), 1) if poses_pitch else None,
                        "pitch_steep_down_pct": round(
                            100.0 * sum(1 for p in poses_pitch if p >= 45.0) / max(1, len(poses_pitch)), 1
                        ),
                        "pitch_steep_up_pct": round(
                            100.0 * sum(1 for p in poses_pitch if p <= -45.0) / max(1, len(poses_pitch)), 1
                        ),
                    }

                rec: dict[str, Any] = {
                    "trial_num": idx + 1,
                    "trial_id": spec.trial_id,
                    "category": spec.category,
                    "prompt": spec.prompt,
                    "cfg_lambda": spec.cfg_lambda,
                    "biome": spec.biome,
                    "notes": spec.notes,
                    "ticks": len(step_dts),
                    "terminated_early": terminated_early,
                    "mean_hz": round(mean_hz, 2),
                    "inv_before": inv_before,
                    "inv_after": inv_after,
                    "inv_gained": inv_gained,
                    "inv_lost": inv_lost,
                    "buttons_pct": button_pcts,
                    "inventory_open_count": btn_counts["inventory"],
                    "hotbar_switch_count": hotbar_switch_ticks,
                    "hotbar_slots_hit": {str(k): v for k, v in hotbar_slot_counts.items() if v > 0},
                    "camera": {
                        "active_pct": round(100.0 * cam_active_ticks / n_ticks, 1),
                        "pitch_delta_mean": round(float(np.mean(cam_pitch_deltas)), 3),
                        "pitch_delta_abs_mean": round(float(np.mean(np.abs(cam_pitch_deltas))), 3),
                        "yaw_delta_abs_mean": round(float(np.mean(np.abs(cam_yaw_deltas))), 3),
                    },
                    "pose": pose_stats,
                    "ssim_3s": {
                        "mean": round(float(np.mean(ssim_3s)), 4) if ssim_3s else None,
                        "max": round(float(np.max(ssim_3s)), 4) if ssim_3s else None,
                        "stall_count_ge_096": sum(1 for s in ssim_3s if s >= 0.96),
                    },
                }
                trial_results.append(rec)

                print(
                    f"[{idx+1:02d}/{len(trials):02d}] {spec.trial_id:20s} | {spec.prompt!r:20s} cfg={spec.cfg_lambda:<3} | "
                    f"{rec['mean_hz']:5.1f}Hz | gain={inv_gained} lost={inv_lost} | "
                    f"atk={button_pcts['attack']:4.1f}% use={button_pcts['use']:4.1f}% fwd={button_pcts['forward']:4.1f}% "
                    f"jmp={button_pcts['jump']:4.1f}% hb={hotbar_switch_ticks:2d} inv_open={btn_counts['inventory']} | "
                    f"ssim={rec['ssim_3s']['mean']}/{rec['ssim_3s']['max']}(stalls={rec['ssim_3s']['stall_count_ge_096']})",
                    flush=True,
                )
    finally:
        for pkt in stream.encode():
            container.mux(pkt)
        container.close()
        sim.close()

    peak_torch_mb = round(torch.cuda.max_memory_allocated() / (1024 ** 2), 1)
    peak_smi_mb = max(peak_smi_mb, get_nvidia_smi_mem_mb() or 0)
    overall_hz = round(float(np.mean([r["mean_hz"] for r in trial_results])), 2) if trial_results else 0.0

    summary = {
        "run_id": f"2026-12-26_steve1_breadth_ada",
        "project": "minecraft-s2s1",
        "timestamp_utc": stamp,
        "machine": "ada",
        "host": platform.node(),
        "gpu": torch.cuda.get_device_name(0),
        "git_sha": get_git_sha(Path.cwd()),
        "checkpoint": args.checkpoint,
        "dtype": "bf16",
        "obs_size": [128, 128],
        "render_size": [640, 360],
        "seed": args.seed,
        "ticks_per_trial": args.ticks,
        "num_trials": len(trial_results),
        "load_sec": round(load_sec, 2),
        "boot_sec": round(boot_sec, 2),
        "mean_hz_across_trials": overall_hz,
        "peak_torch_vram_mb": peak_torch_mb,
        "peak_nvidia_smi_vram_mb": peak_smi_mb,
        "artifacts": {
            "video_ada": str(video_path),
            "video_brick": f"C:/minecraft-s2s1/outputs/breadth/{video_path.name}",
        },
        "trials": trial_results,
    }

    print("=== BREADTH EXPERIMENT SUMMARY ===", flush=True)
    print(f"Trials={len(trial_results)} | Mean Hz={overall_hz} | Peak VRAM={peak_smi_mb} MiB (torch={peak_torch_mb} MiB)", flush=True)
    print(f"Video={video_path}", flush=True)

    out_json = args.out_dir / f"breadth_{stamp}.json"
    out_json.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(f"[breadth] wrote local JSON -> {out_json}", flush=True)

    if args.run_record is not None:
        args.run_record.parent.mkdir(parents=True, exist_ok=True)
        args.run_record.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
        print(f"[breadth] wrote run record -> {args.run_record}", flush=True)


if __name__ == "__main__":
    main()
