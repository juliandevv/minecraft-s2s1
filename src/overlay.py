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

    # Top bar: S1 skill, tick/time, Hz, SSIM, inventory
    top_h = 44
    draw.rectangle([(0, 0), (w, top_h)], fill=(12, 16, 24, 195))

    sec = tick / max(1.0, fps)
    skill = state.get("skill", "?")
    hz = state.get("hz")
    hz_str = f"{hz:.1f} Hz" if isinstance(hz, (int, float)) else "-- Hz"
    ssim_val = state.get("ssim")
    ssim_str = f"SSIM:{ssim_val:.3f}" if isinstance(ssim_val, (int, float)) else "SSIM:--"
    inv = state.get("inv", "empty")

    is_stalled = (tick - state.get("last_stall_tick", -9999)) <= 40
    line1 = f"T:{tick:04d} ({sec:5.1f}s) | S1: \"{skill}\" | {hz_str} | {ssim_str}"
    draw.text((8, 4), line1, fill=(240, 246, 255, 255), font=font_md)
    draw.text((8, 23), f"INV: {inv[:78]}", fill=(180, 230, 190, 255), font=font_sm)

    if is_stalled:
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
        "skill": "chop trees",
        "inv": "empty",
        "hz": None,
        "ssim": None,
        "last_stall_tick": -9999,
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
                elif etype == "state":
                    state["skill"] = evt.get("skill", state["skill"])
                    state["inv"] = evt.get("inv", state["inv"])
                    state["hz"] = evt.get("hz", state["hz"])
                    state["ssim"] = evt.get("ssim", state["ssim"])
                elif etype == "stall_watchdog":
                    state["last_stall_tick"] = int(evt.get("tick", tick))
                    state["ssim"] = evt.get("ssim", state["ssim"])
                elif etype == "s2_call":
                    state["s2_tick"] = int(evt.get("tick", tick))
                    state["s2_lat_ms"] = evt.get("latency_ms")
                    dec = evt.get("decision")
                    if dec:
                        state["s2_obs"] = dec.get("observation", "")
                        state["s2_status"] = dec.get("status", "ok")
                        state["skill"] = dec.get("skill_prompt", state["skill"])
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
