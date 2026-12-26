"""Render a diagnostic System 1 / System 2 HUD overlay onto a rollout MP4.

Reads a raw rollout video (`*.mp4`) and its corresponding `*_events.jsonl`
event trace from `m2_orchestrator.py` and produces an annotated H.264 MP4
showing:
  - Top bar: Tick / Time, S1 active prompt, Hz, SSIM, Inventory, STALL badge
  - Bottom bar: Latest System 2 status, latency, fallback command, and observation

Usage:
    python src/overlay.py --video outputs/m2/m2_...mp4 --events outputs/m2/m2_..._events.jsonl
"""

from __future__ import annotations

import argparse
import json
import textwrap
from pathlib import Path
from typing import Any

import av
import numpy as np
from PIL import Image, ImageDraw, ImageFont


def load_font(size: int = 13) -> ImageFont.ImageFont:
    for candidate in (
        "/usr/share/fonts/truetype/dejavu/DejaVuSansMono.ttf",
        "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
        "C:/Windows/Fonts/consola.ttf",
        "C:/Windows/Fonts/arial.ttf",
    ):
        if Path(candidate).exists():
            try:
                return ImageFont.truetype(candidate, size=size)
            except Exception:
                pass
    return ImageFont.load_default()


def load_events(path: Path) -> list[dict[str, Any]]:
    events: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                events.append(json.loads(line))
    events.sort(key=lambda e: int(e.get("tick", 0)))
    return events


def draw_hud(
    frame_rgb: np.ndarray,
    tick: int,
    fps: float,
    state: dict[str, Any],
    font_sm: ImageFont.ImageFont,
    font_md: ImageFont.ImageFont,
) -> np.ndarray:
    img = Image.fromarray(frame_rgb).convert("RGBA")
    w, h = img.size
    overlay = Image.new("RGBA", (w, h), (0, 0, 0, 0))
    draw = ImageDraw.Draw(overlay)

    # Spatial overlays for ROCKET-3 (S2 pointed target crosshair/box + live ROCKET-3 predicted centroid)
    s2_pt = state.get("s2_pt")
    s2_box = state.get("s2_box")
    switch_age = tick - state.get("last_switch_tick", -9999)
    if switch_age <= 60:
        # Show Gemini's pointed box/crosshair for 3s after switch
        if isinstance(s2_box, (list, tuple)) and len(s2_box) == 4:
            y0 = int(round(s2_box[0] / 1000.0 * h))
            x0 = int(round(s2_box[1] / 1000.0 * w))
            y1 = int(round(s2_box[2] / 1000.0 * h))
            x1 = int(round(s2_box[3] / 1000.0 * w))
            draw.rectangle([(x0, y0), (x1, y1)], outline=(0, 225, 255, 165), width=2)
        if isinstance(s2_pt, (list, tuple)) and len(s2_pt) == 2:
            py = int(round(s2_pt[0] / 1000.0 * h))
            px = int(round(s2_pt[1] / 1000.0 * w))
            r = 8
            draw.ellipse([(px - r, py - r), (px + r, py + r)], outline=(0, 235, 255, 235), width=2)
            draw.line([(px - 13, py), (px + 13, py)], fill=(0, 235, 255, 235), width=2)
            draw.line([(px, py - 13), (px, py + 13)], fill=(0, 235, 255, 235), width=2)

    pred_pt = state.get("pred_pt")
    vis_val = state.get("vis")
    if isinstance(pred_pt, (list, tuple)) and len(pred_pt) == 2 and isinstance(vis_val, (int, float)) and vis_val >= 0.35:
        # ROCKET-3 predicted target centroid (normalized 0..1 as [x, y] or [y, x])
        px = int(round(max(0.0, min(1.0, float(pred_pt[0]))) * w))
        py = int(round(max(0.0, min(1.0, float(pred_pt[1]))) * h))
        draw.ellipse([(px - 5, py - 5), (px + 5, py + 5)], fill=(80, 255, 110, 210), outline=(10, 40, 15, 230), width=1)

    # Top bar: S1 skill/subtask, tick/time, Hz, V/VIS (or SSIM), inventory
    top_h = 44
    draw.rectangle([(0, 0), (w, top_h)], fill=(12, 16, 24, 195))

    sec = tick / max(1.0, fps)
    hz = state.get("hz")
    hz_str = f"{hz:.1f}Hz" if isinstance(hz, (int, float)) else "--Hz"
    inv = state.get("inv", "empty")

    backend = state.get("backend")
    if backend == "rocket3" or state.get("subtask"):
        sub = state.get("subtask", "?")
        inter = state.get("interaction", "")
        tgt = state.get("target", "")
        mpct = state.get("mask_pct")
        mpct_str = f" {mpct:.1f}%" if isinstance(mpct, (int, float)) else ""
        v_val = state.get("v")
        v_str = f"V:{v_val:+.2f}" if isinstance(v_val, (int, float)) else "V:--"
        vis_str = f"VIS:{vis_val:.2f}" if isinstance(vis_val, (int, float)) else "VIS:--"
        tgt_str = f" '{tgt}'" if tgt else ""
        line1 = f"T:{tick:04d}({sec:4.1f}s) | {sub}[{inter}]{tgt_str}{mpct_str} | {hz_str} | {v_str} {vis_str}"
    else:
        skill = state.get("skill", "?")
        ssim_val = state.get("ssim")
        ssim_str = f"SSIM:{ssim_val:.3f}" if isinstance(ssim_val, (int, float)) else "SSIM:--"
        line1 = f"T:{tick:04d} ({sec:5.1f}s) | S1: \"{skill}\" | {hz_str} | {ssim_str}"

    draw.text((8, 4), line1[:88], fill=(240, 246, 255, 255), font=font_md)
    draw.text((8, 23), f"INV: {inv[:78]}", fill=(180, 230, 190, 255), font=font_sm)

    handoff_reason = state.get("last_handoff_reason")
    is_handoff = (tick - state.get("last_handoff_tick", -9999)) <= 35 and handoff_reason
    is_stalled = (tick - state.get("last_stall_tick", -9999)) <= 40
    if is_handoff:
        badge_text = str(handoff_reason).upper()[:12]
        badge_color = (45, 165, 85, 235) if "gain" in str(handoff_reason) else (215, 95, 35, 235)
        badge_w = max(84, 8 * len(badge_text) + 14)
        draw.rectangle([(w - badge_w - 6, 22), (w - 6, 40)], fill=badge_color)
        draw.text((w - badge_w + 1, 24), badge_text, fill=(255, 255, 255, 255), font=font_sm)
    elif is_stalled:
        badge_w = 92
        draw.rectangle([(w - badge_w - 6, 5), (w - 6, 25)], fill=(210, 40, 40, 235))
        draw.text((w - badge_w + 6, 8), "STALL !!", fill=(255, 255, 255, 255), font=font_md)

    # Initial goal title banner for the first 4 seconds (80 ticks)
    goal_text = state.get("goal")
    if goal_text and tick < 80:
        goal_lines = textwrap.wrap(f"GOAL: {goal_text}", width=max(42, (w - 28) // 7))[:4]
        box_h = 14 + 16 * len(goal_lines)
        box_y = top_h + 10
        draw.rectangle([(10, box_y), (w - 10, box_y + box_h)], fill=(18, 30, 52, 225), outline=(110, 175, 255, 230), width=1)
        for idx, line in enumerate(goal_lines):
            draw.text((18, box_y + 7 + idx * 16), line, fill=(245, 250, 255, 255), font=font_sm)

    # Bottom bar: latest System 2 status, latency, tool, and observation
    obs_text = state.get("s2_obs", "(waiting for first System 2 call...)")
    s2_status = state.get("s2_status", "--")
    s2_lat = state.get("s2_lat_ms")
    s2_lat_str = f"{s2_lat:.0f}ms" if isinstance(s2_lat, (int, float)) else "--"
    s2_tick = state.get("s2_tick")
    s2_age = f"@{s2_tick}" if s2_tick is not None else ""
    s2_err = state.get("s2_err")
    s2_fb = state.get("s2_fb")

    wrapped = textwrap.wrap(obs_text, width=max(40, (w - 16) // 7))[:2]
    bot_h = 22 + 16 * max(1, len(wrapped))
    draw.rectangle([(0, h - bot_h), (w, h)], fill=(12, 16, 24, 195))

    header = f"S2 {s2_age} [{s2_status}] {s2_lat_str}"
    if s2_fb:
        header += f" | TOOL: {s2_fb}"
    if s2_err:
        header += f" | ERR: {s2_err[:36]}"
    header_color = (255, 195, 100, 255) if not s2_err else (255, 110, 110, 255)
    draw.text((8, h - bot_h + 4), header, fill=header_color, font=font_sm)

    for idx, line in enumerate(wrapped):
        draw.text((8, h - bot_h + 20 + idx * 15), line, fill=(230, 235, 245, 255), font=font_sm)

    out = Image.alpha_composite(img, overlay).convert("RGB")
    return np.asarray(out, dtype=np.uint8)


def render_overlay(video_path: Path, events_path: Path, out_path: Path) -> None:
    events = load_events(events_path)
    in_container = av.open(str(video_path))
    in_stream = in_container.streams.video[0]
    fps = float(in_stream.average_rate or 20)
    w, h = in_stream.width, in_stream.height

    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_container = av.open(str(out_path), mode="w")
    out_stream = out_container.add_stream("libx264", rate=int(round(fps)))
    out_stream.width = w
    out_stream.height = h
    out_stream.pix_fmt = "yuv420p"

    font_sm = load_font(12)
    font_md = load_font(13)

    state: dict[str, Any] = {
        "goal": None,
        "backend": None,
        "skill": "chop trees",
        "subtask": None,
        "interaction": "",
        "target": "",
        "mask_pct": None,
        "inv": "empty",
        "hz": None,
        "ssim": None,
        "v": None,
        "vis": None,
        "pred_pt": None,
        "s2_pt": None,
        "s2_box": None,
        "last_switch_tick": -9999,
        "last_stall_tick": -9999,
        "last_handoff_tick": -9999,
        "last_handoff_reason": None,
        "s2_obs": "(waiting for first System 2 call...)",
        "s2_status": "init",
        "s2_lat_ms": None,
        "s2_tick": None,
        "s2_err": None,
        "s2_fb": None,
    }
    evt_idx = 0
    tick = 0

    try:
        for frame in in_container.decode(video=0):
            while evt_idx < len(events) and int(events[evt_idx].get("tick", 0)) <= tick:
                evt = events[evt_idx]
                evt_idx += 1
                etype = evt.get("type")
                if etype == "meta":
                    state["goal"] = evt.get("goal", state["goal"])
                    state["backend"] = evt.get("backend", state["backend"])
                elif etype == "state":
                    state["skill"] = evt.get("skill", state["skill"])
                    state["subtask"] = evt.get("subtask", state["subtask"])
                    state["interaction"] = evt.get("interaction", state["interaction"])
                    state["target"] = evt.get("target", state["target"])
                    state["mask_pct"] = evt.get("mask_pct", state["mask_pct"])
                    state["inv"] = evt.get("inv", state["inv"])
                    state["hz"] = evt.get("hz", state["hz"])
                    state["ssim"] = evt.get("ssim", state["ssim"])
                    state["v"] = evt.get("v", state["v"])
                    state["vis"] = evt.get("vis", state["vis"])
                    state["pred_pt"] = evt.get("pred_pt", state["pred_pt"])
                elif etype == "switch":
                    state["last_switch_tick"] = int(evt.get("tick", tick))
                    state["subtask"] = evt.get("subtask", state["subtask"])
                    state["interaction"] = evt.get("interaction", state["interaction"])
                    state["target"] = evt.get("target", state["target"])
                    state["mask_pct"] = evt.get("mask_pct", state["mask_pct"])
                    state["s2_pt"] = evt.get("pt")
                    state["s2_box"] = evt.get("box")
                elif etype == "handoff_trigger":
                    state["last_handoff_tick"] = int(evt.get("tick", tick))
                    state["last_handoff_reason"] = evt.get("reason")
                elif etype == "stall_watchdog":
                    state["last_stall_tick"] = int(evt.get("tick", tick))
                    state["ssim"] = evt.get("ssim", state["ssim"])
                elif etype == "s2_call":
                    state["s2_tick"] = int(evt.get("tick", tick))
                    state["s2_lat_ms"] = evt.get("latency_ms")
                    dec = evt.get("decision")
                    if dec:
                        state["s2_obs"] = dec.get("observation", "")
                        state["s2_status"] = dec.get("status", dec.get("prev_outcome", "ok"))
                        if "skill_prompt" in dec:
                            state["skill"] = dec["skill_prompt"]
                        if "subtask_id" in dec:
                            state["subtask"] = dec["subtask_id"]
                        state["s2_fb"] = dec.get("fallback_command")
                        state["s2_err"] = None
                    elif evt.get("error"):
                        state["s2_err"] = str(evt.get("error"))
                        state["s2_status"] = "error"
                elif etype == "tool":
                    state["s2_fb"] = f"{evt.get('cmd')} ({'OK' if evt.get('ok') else 'FAIL'})"

            rgb = frame.to_ndarray(format="rgb24")
            annotated = draw_hud(rgb, tick, fps, state, font_sm, font_md)
            av_frame = av.VideoFrame.from_ndarray(annotated, format="rgb24")
            for pkt in out_stream.encode(av_frame):
                out_container.mux(pkt)
            tick += 1
    finally:
        for pkt in out_stream.encode():
            out_container.mux(pkt)
        out_container.close()
        in_container.close()

    print(f"[overlay] rendered {tick} frames -> {out_path} ({out_path.stat().st_size / 1e6:.2f} MB)", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description="Add diagnostic System 1/2 HUD overlay to rollout MP4")
    parser.add_argument("--video", type=Path, required=True)
    parser.add_argument("--events", type=Path, required=True)
    parser.add_argument("--out", type=Path, default=None, help="Output MP4 path (default: <video>_hud.mp4)")
    args = parser.parse_args()

    out_path = args.out or args.video.with_name(f"{args.video.stem}_hud.mp4")
    render_overlay(args.video, args.events, out_path)


if __name__ == "__main__":
    main()
