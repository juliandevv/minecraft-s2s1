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

    # Spatial overlays for ROCKET-3 (SAM-2 mask tint + ER-2/S2 pointed crosshair/box + live ROCKET-3 predicted centroid)
    s2_pt = state.get("s2_pt")
    s2_box = state.get("s2_box")
    s1_active_low = str(state.get("s1_active") or state.get("backend") or "").lower()
    switch_age = tick - state.get("last_switch_tick", -9999)

    # Render full-frame SAM-2 mask tint + contour right after a ground_target switch (first 40 ticks = 2s)
    sam_mask_img = state.get("sam_mask_img")
    if sam_mask_img is not None and s1_active_low == "rocket" and switch_age <= 40:
        m_resized = sam_mask_img.resize((w, h), Image.NEAREST)
        m_arr = np.asarray(m_resized, dtype=np.uint8) > 127
        if np.any(m_arr):
            # Subtle translucent cyan fill + crisp bright cyan 1px outline
            padded = np.pad(m_arr, 1, mode="constant", constant_values=False)
            eroded = padded[1:-1, 1:-1] & padded[:-2, 1:-1] & padded[2:, 1:-1] & padded[1:-1, :-2] & padded[1:-1, 2:]
            edge = m_arr & (~eroded)
            mask_rgba = np.zeros((h, w, 4), dtype=np.uint8)
            mask_rgba[m_arr] = (0, 225, 255, 65)
            mask_rgba[edge] = (0, 255, 255, 235)
            overlay = Image.alpha_composite(overlay, Image.fromarray(mask_rgba, mode="RGBA"))
            draw = ImageDraw.Draw(overlay)

    if switch_age <= 60:
        # Show Gemini/ER-2 pointed box/crosshair for 3s after switch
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
            draw.ellipse([(px - r, py - r), (px + r, py + r)], outline=(255, 235, 0, 245), width=2)
            draw.line([(px - 13, py), (px + 13, py)], fill=(255, 235, 0, 245), width=2)
            draw.line([(px, py - 13), (px, py + 13)], fill=(255, 235, 0, 245), width=2)
            pt_lbl = "ER2" if state.get("is_er") else "S2"
            draw.text((min(w - 30, px + 10), max(64, py - 12)), pt_lbl, fill=(255, 235, 0, 255), font=font_sm)

    pred_pt = state.get("pred_pt")
    vis_val = state.get("vis")
    if (
        s1_active_low != "motion"
        and isinstance(pred_pt, (list, tuple))
        and len(pred_pt) == 2
        and isinstance(vis_val, (int, float))
        and vis_val >= 0.25
    ):
        # ROCKET-3 live predicted target centroid (normalized 0..1 as [x, y])
        px = int(round(max(0.0, min(1.0, float(pred_pt[0]))) * w))
        py = int(round(max(0.0, min(1.0, float(pred_pt[1]))) * h))
        draw.ellipse([(px - 6, py - 6), (px + 6, py + 6)], fill=(60, 255, 110, 215), outline=(10, 40, 15, 245), width=2)
        draw.line([(px - 10, py), (px + 10, py)], fill=(60, 255, 110, 230), width=1)
        draw.line([(px, py - 10), (px, py + 10)], fill=(60, 255, 110, 230), width=1)
        draw.text((min(w - 30, px + 8), max(64, py + 6)), "R3", fill=(90, 255, 130, 255), font=font_sm)

    # Top-right PiP inset showing active SAM-2 goal mask on O_g while ROCKET-3 is active
    goal_pip_img = state.get("goal_pip_img")
    if goal_pip_img is not None and s1_active_low == "rocket":
        pw, ph = goal_pip_img.size
        px0 = w - pw - 8
        py0 = 66
        draw.rectangle([(px0 - 2, py0 - 15), (px0 + pw + 2, py0 + ph + 2)], fill=(12, 16, 24, 215), outline=(0, 225, 255, 235), width=1)
        fid_tag = state.get("switch_fid") or ""
        reproj_tag = state.get("reproj_status") or ""
        pip_hdr = f"SAM2 {fid_tag} {reproj_tag}".strip()
        draw.text((px0 + 2, py0 - 14), pip_hdr[:24], fill=(140, 240, 255, 255), font=font_sm)
        overlay.paste(goal_pip_img.convert("RGBA"), (px0, py0))

    # Top bar: S1 active controller badge, subtask, tick/time, Hz, V/VIS, inventory
    top_h = 60
    draw.rectangle([(0, 0), (w, top_h)], fill=(12, 16, 24, 200))

    sec = tick / max(1.0, fps)
    hz = state.get("hz")
    hz_str = f"{hz:.1f}Hz" if isinstance(hz, (int, float)) else "--Hz"
    inv = state.get("inv", "empty")
    s1_active = str(state.get("s1_active") or state.get("backend") or "s1").upper()
    if s1_active == "ROCKET":
        s1_badge, s1_col = "S1:ROCKET-3", (0, 175, 220, 235)
    elif s1_active == "MOTION":
        s1_badge, s1_col = "S1:MOTION", (195, 70, 210, 235)
    else:
        s1_badge, s1_col = f"S1:{s1_active[:8]}", (70, 130, 190, 235)

    backend = state.get("backend")
    if backend in ("rocket3", "dual_s1", "motion_policy") or state.get("subtask"):
        sub = state.get("subtask", "?")
        inter = state.get("interaction", "")
        tgt = state.get("target", "")
        mpct = state.get("mask_pct")
        mpct_str = f" {mpct:.1f}%" if isinstance(mpct, (int, float)) and mpct > 0 else ""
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

    draw.text((8, 4), line1[:74], fill=(240, 246, 255, 255), font=font_md)
    # Active S1 controller pill on top-right
    sb_w = max(86, 7 * len(s1_badge) + 12)
    draw.rectangle([(w - sb_w - 6, 3), (w - 6, 20)], fill=s1_col)
    draw.text((w - sb_w, 5), s1_badge, fill=(255, 255, 255, 255), font=font_sm)

    draw.text((8, 22), f"INV: {inv[:78]}", fill=(180, 230, 190, 255), font=font_sm)

    # Tech-tree milestone strip (Wood -> Planks -> Table -> WoodPick -> Cobble -> StonePick)
    inv_low = str(inv).lower()
    milestones = [
        ("LOG", any(k in inv_low for k in ("_log", "planks", "stick", "wooden_pickaxe", "stone_pickaxe"))),
        ("PLANKS", any(k in inv_low for k in ("planks", "crafting_table", "wooden_pickaxe", "stone_pickaxe"))),
        ("TABLE", any(k in inv_low for k in ("crafting_table", "wooden_pickaxe", "stone_pickaxe"))),
        ("WOOD_PICK", any(k in inv_low for k in ("wooden_pickaxe", "stone_pickaxe"))),
        ("COBBLE", any(k in inv_low for k in ("cobblestone", "stone_pickaxe"))),
        ("STONE_PICK", "stone_pickaxe" in inv_low),
    ]
    mx = 8
    for label, done in milestones:
        pw = 7 * len(label) + 10
        pcol = (40, 165, 85, 230) if done else (45, 52, 66, 200)
        tcol = (255, 255, 255, 255) if done else (150, 160, 175, 230)
        draw.rectangle([(mx, 40), (mx + pw, 56)], fill=pcol)
        draw.text((mx + 5, 42), label, fill=tcol, font=font_sm)
        mx += pw + 5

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

    # Bottom bar: System 3 (Tech-Tree Strategic) + System 2 (OpenHA-7B Tactical)
    obs_text = state.get("s2_obs", "(waiting for first System 2 call...)")
    s2_status = state.get("s2_status", "--")
    s2_lat = state.get("s2_lat_ms")
    s2_lat_str = f"{s2_lat:.0f}ms" if isinstance(s2_lat, (int, float)) else "--"
    s2_tick = state.get("s2_tick")
    s2_age = f"@{s2_tick}" if s2_tick is not None else ""
    s2_err = state.get("s2_err")
    s2_fb = state.get("s2_fb")
    s3_dir = state.get("s3_directive")
    s3_tick = state.get("s3_tick")

    wrapped = textwrap.wrap(obs_text.replace("\n", " | "), width=max(44, (w - 16) // 7))[:2]
    has_s3 = bool(s3_dir)
    bot_h = (18 if has_s3 else 0) + 22 + 15 * max(1, len(wrapped))
    draw.rectangle([(0, h - bot_h), (w, h)], fill=(12, 16, 24, 200))

    y_cur = h - bot_h + 4
    if has_s3:
        s3_mode_tag = state.get("s3_mode_tag") or ""
        s3_line = f"S3 @{s3_tick}{s3_mode_tag}: {s3_dir}"
        draw.text((8, y_cur), s3_line[:92], fill=(130, 215, 255, 255), font=font_sm)
        y_cur += 16

    brain_tag = "ER-2" if state.get("is_er") else "S2"
    header = f"{brain_tag} {s2_age} [{s2_status}] {s2_lat_str}"
    if s2_fb:
        header += f" | TOOL: {s2_fb}"
    if s2_err:
        header += f" | ERR: {s2_err[:36]}"
    header_color = (255, 195, 100, 255) if not s2_err else (255, 110, 110, 255)
    draw.text((8, y_cur), header[:94], fill=header_color, font=font_sm)
    y_cur += 16

    for idx, line in enumerate(wrapped):
        draw.text((8, y_cur + idx * 15), line, fill=(230, 235, 245, 255), font=font_sm)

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
        "s1_active": None,
        "s3_directive": None,
        "s3_tick": None,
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
        "sam_mask_img": None,
        "goal_pip_img": None,
        "switch_fid": None,
        "reproj_status": None,
        "is_er": False,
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
                    if evt.get("s1_active"):
                        state["s1_active"] = evt["s1_active"]
                elif etype == "switch":
                    state["last_switch_tick"] = int(evt.get("tick", tick))
                    state["subtask"] = evt.get("subtask", state["subtask"])
                    state["interaction"] = evt.get("interaction", state["interaction"])
                    state["target"] = evt.get("target", state["target"])
                    state["mask_pct"] = evt.get("mask_pct", state["mask_pct"])
                    state["s2_pt"] = evt.get("pt")
                    state["s2_box"] = evt.get("box")
                    state["switch_fid"] = evt.get("frame_id")
                    state["reproj_status"] = evt.get("reproj_status")
                    if evt.get("s1_active"):
                        state["s1_active"] = evt["s1_active"]
                    mask_rel = evt.get("mask_path")
                    if mask_rel:
                        mp = events_path.parent / str(mask_rel)
                        state["sam_mask_img"] = Image.open(mp).convert("L") if mp.exists() else None
                    else:
                        state["sam_mask_img"] = None
                    pip_rel = evt.get("goal_pip_path")
                    if pip_rel:
                        pp = events_path.parent / str(pip_rel)
                        state["goal_pip_img"] = Image.open(pp).convert("RGB") if pp.exists() else None
                    else:
                        state["goal_pip_img"] = None
                elif etype == "er_call":
                    state["is_er"] = True
                    state["s2_tick"] = int(evt.get("tick", tick))
                    state["s2_lat_ms"] = evt.get("latency_ms")
                    dec = evt.get("decision")
                    if dec:
                        kind = str(dec.get("kind", "ok"))
                        if kind == "ground_target":
                            state["s2_status"] = f"GROUND:{dec.get('action', '')}:{dec.get('label', '')}"
                        elif kind == "run_motion":
                            state["s2_status"] = f"MOTION:{dec.get('motion_command', '')}({dec.get('max_ticks', '')}t)"
                        else:
                            state["s2_status"] = "FINISH_GOAL"
                        state["s2_obs"] = dec.get("observation", "")
                        state["s2_err"] = None
                    elif evt.get("error"):
                        state["s2_err"] = str(evt.get("error"))
                        state["s2_status"] = "error"
                elif etype == "s3_call":
                    state["s3_tick"] = int(evt.get("tick", tick))
                    d3 = evt.get("decision") or {}
                    psteps = d3.get("plan_steps") or []
                    if psteps:
                        chunk_parts = []
                        for st in psteps[:3]:
                            m_tag = "M" if st.get("mode") == "motion" else "G"
                            chunk_parts.append(f"{m_tag}:{st.get('command', '')}({st.get('ticks', '')}t)")
                        state["s3_directive"] = " -> ".join(chunk_parts)
                        state["s3_mode_tag"] = f" [CHUNK:{len(psteps)}]"
                    else:
                        if d3.get("tactical_directive"):
                            state["s3_directive"] = d3["tactical_directive"]
                        s3m = d3.get("s2_mode") or ""
                        mc = d3.get("motion_command") or ""
                        if s3m == "motion_then_ground" and mc:
                            state["s3_mode_tag"] = f" [M->G:{mc}]"
                        elif s3m == "motion" and mc:
                            state["s3_mode_tag"] = f" [MOTION:{mc}]"
                        elif s3m:
                            state["s3_mode_tag"] = f" [{s3m.upper()}]"
                        else:
                            state["s3_mode_tag"] = ""
                    if d3.get("fallback_commands"):
                        state["s2_fb"] = ", ".join(str(c) for c in d3["fallback_commands"])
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
                    elif evt.get("raw_output"):
                        state["s2_obs"] = str(evt.get("raw_output"))
                        state["s2_status"] = str(evt.get("grounding_type") or evt.get("motion") or "ok")
                        state["s2_err"] = None
                        if evt.get("point_yx"):
                            state["s2_pt"] = evt.get("point_yx")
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
