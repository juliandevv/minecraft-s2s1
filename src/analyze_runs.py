"""Publication-grade analytics and visualization pipeline for HiSTEVE / ROCKET-3 runs.

Zero hardcoded machine paths. Supports three CLI subcommands:
1. ``compare``: Multi-run markdown summary table + multi-panel ``comparison_metrics.png``.
2. ``timeline``: Multi-track per-tick execution timeline PNG from ``_events.jsonl``.
3. ``contact_sheet``: Key-frame visual grid PNG from ``.mp4`` + ``_events.jsonl``
   (supports ``av``, ``cv2``, ``imageio``, and ``ffmpeg`` CLI fallback).
"""

from __future__ import annotations

import argparse
import glob
import json
import math
import re
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image, ImageDraw, ImageFont

# Okabe-Ito colorblind-safe palette
PALETTE = [
    "#0072B2",  # blue
    "#E69F00",  # orange
    "#009E73",  # bluish green
    "#D55E00",  # vermilion
    "#CC79A7",  # reddish purple
    "#56B4E9",  # sky blue
    "#F0E442",  # yellow
    "#333333",  # charcoal
]

SUBTASK_COLORS: dict[str, str] = {
    "acquire_resource": "#009E73",
    "approach_target": "#0072B2",
    "explore_for": "#56B4E9",
    "hunt_target": "#D55E00",
    "swim_escape": "#0099CC",
    "back_up": "#E69F00",
    "jump_forward": "#F0E442",
    "look_down": "#CC79A7",
    "level_pitch": "#999999",
    "turn_left": "#B8860B",
    "turn_right": "#CD853F",
    "interact_target": "#882255",
    "place_block": "#AA4499",
}

TRIGGER_STYLE: dict[str, tuple[str, str]] = {
    "inventory_gain": ("#009E73", "o"),
    "pose_stall": ("#D55E00", "X"),
    "visibility_lost": ("#CC79A7", "v"),
    "visibility_drop": ("#E69F00", "d"),
    "value_drop": ("#0072B2", "s"),
    "budget_expired": ("#777777", "^"),
    "hazard": ("#FF0000", "P"),
    "s3_directive_update": ("#111111", "*"),
}

MILESTONE_SPEC: list[tuple[str, str, tuple[str, ...]]] = [
    ("logs", "Logs", ("oak_log", "birch_log", "spruce_log", "jungle_log", "acacia_log", "dark_oak_log")),
    ("planks", "Planks", ("planks",)),
    ("sticks", "Sticks", ("stick",)),
    ("table", "Table", ("crafting_table",)),
    ("wood_pick", "Wood Pick", ("wooden_pickaxe",)),
    ("cobble", "Cobble", ("cobblestone",)),
    ("stone_pick", "Stone Pick", ("stone_pickaxe",)),
]


def _setup_pub_style() -> Any:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 9.5,
            "axes.titlesize": 10.5,
            "axes.titleweight": "bold",
            "axes.labelsize": 9.0,
            "xtick.labelsize": 8.2,
            "ytick.labelsize": 8.2,
            "legend.fontsize": 8.0,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.grid": True,
            "grid.alpha": 0.25,
            "grid.linestyle": "--",
            "figure.facecolor": "white",
            "axes.facecolor": "#FAFAFA",
            "savefig.facecolor": "white",
        }
    )
    return plt


def parse_inventory_string(inv_str: str) -> dict[str, int]:
    """Parse ``'oak_log: 3, dirt: 5'`` into ``{'oak_log': 3, 'dirt': 5}``."""
    out: dict[str, int] = {}
    if not inv_str or inv_str.strip().lower() in ("empty", "none", "(empty)"):
        return out
    for part in inv_str.split(","):
        part = part.strip()
        if ":" not in part:
            continue
        name, raw_qty = part.rsplit(":", 1)
        try:
            out[name.strip().lower()] = int(raw_qty.strip())
        except ValueError:
            continue
    return out


def infer_milestones(inv_counts: dict[str, int]) -> dict[str, bool]:
    """Compute progression milestone flags from final inventory counts (with implied prerequisites)."""
    reached: dict[str, bool] = {}
    items = [k for k, v in inv_counts.items() if v > 0]
    for key, _label, patterns in MILESTONE_SPEC:
        reached[key] = any(any(p in it for p in patterns) for it in items)

    # Implied crafting prerequisites (e.g., having wooden_pickaxe proves logs/planks/sticks/table were obtained)
    if reached["stone_pick"]:
        for k in ("logs", "planks", "sticks", "table", "wood_pick", "cobble"):
            reached[k] = True
    elif reached["wood_pick"]:
        for k in ("logs", "planks", "sticks", "table"):
            reached[k] = True
    elif reached["table"] or reached["sticks"] or reached["planks"]:
        reached["logs"] = True
    return reached


def clean_run_label(path: Path) -> str:
    """Create a concise human-readable label from a run JSON filename."""
    stem = path.stem
    stem = re.sub(r"^\d{4}-\d{2}-\d{2}_", "", stem)
    stem = re.sub(r"_(ada|office|brick|colab)$", "", stem)
    stem = stem.replace("rocket3_", "r3_")
    stem = stem.replace("_stone_pickaxe", "")
    if len(stem) > 28:
        stem = stem[:26] + ".."
    return stem


def extract_run_metrics(path: Path, custom_label: str | None = None) -> dict[str, Any]:
    """Extract normalized comparison metrics from a run summary JSON."""
    data = json.loads(path.read_text(encoding="utf-8-sig"))
    ticks = int(data.get("ticks_completed") or 0)
    recipe = data.get("harness_recipe") or {}
    paused_ticks = int(recipe.get("paused_ticks") or 0)
    paused_pct = (100.0 * paused_ticks / max(1, ticks)) if ticks > 0 else 0.0

    s2_stats = data.get("s2_stats") or {}
    s3_stats = data.get("s3_stats") or {}
    aux = data.get("aux_heads") or {}
    cam = data.get("camera_stability") or {}
    disp = data.get("displacement") or {}

    arch = str(data.get("architecture") or ("3layer" if s3_stats else "2layer"))
    inv_str = str(data.get("final_inventory") or "empty")
    inv_counts = parse_inventory_string(inv_str)
    milestones = infer_milestones(inv_counts)

    return {
        "path": str(path),
        "label": custom_label or clean_run_label(path),
        "run_id": str(data.get("run_id") or path.stem),
        "arch": arch,
        "git_sha": str(data.get("git_sha") or "n/a"),
        "ticks": ticks,
        "mean_hz": float(data.get("mean_hz") or 0.0),
        "paused_ticks": paused_ticks,
        "paused_pct": round(paused_pct, 1),
        "s2_latency_ms": float(s2_stats.get("mean_latency_ms") or 0.0),
        "s3_latency_ms": float(s3_stats.get("mean_latency_ms") or 0.0) if s3_stats else None,
        "s2_calls_err": int(s2_stats.get("calls_err") or 0),
        "visibility_mean": float(aux["visibility_mean"]) if aux.get("visibility_mean") is not None else 0.0,
        "value_mean": float(aux["value_mean"]) if aux.get("value_mean") is not None else 0.0,
        "yaw_abs_mean_deg": float(cam.get("yaw_abs_mean_deg") or 0.0),
        "total_path_m": float(disp.get("total_path_m") or 0.0),
        "net_xz_m": float(disp.get("net_xz_m") or 0.0),
        "milestones": milestones,
        "milestone_score": sum(1 for v in milestones.values() if v),
        "goal_completed": bool(data.get("goal_completed", False)),
        "final_inventory": inv_str,
    }


def format_comparison_markdown(rows: list[dict[str, Any]]) -> str:
    """Build a crisp Markdown comparison table."""
    header = (
        "| Run | Arch | Hz | Paused % | S2 ms | S3 ms | Vis Mean | Yaw deg | Path m | Milestones (7) | Final Inventory |\n"
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---|"
    )
    lines = [header]
    for r in rows:
        s3_str = f"{r['s3_latency_ms']:.0f}" if r["s3_latency_ms"] is not None else "—"
        done_tag = " [DONE]" if r["goal_completed"] else ""
        lines.append(
            f"| `{r['label']}` | {r['arch']} | {r['mean_hz']:.2f} | {r['paused_pct']:.1f}% | "
            f"{r['s2_latency_ms']:.0f} | {s3_str} | {r['visibility_mean']:.3f} | "
            f"{r['yaw_abs_mean_deg']:.2f} | {r['total_path_m']:.1f} | "
            f"{r['milestone_score']}/7{done_tag} | {r['final_inventory']} |"
        )
    return "\n".join(lines)


def plot_comparison_metrics(rows: list[dict[str, Any]], out_path: Path, dpi: int = 180) -> None:
    """Render publication-grade multi-panel ``comparison_metrics.png``."""
    plt = _setup_pub_style()
    n = len(rows)
    labels = [r["label"] for r in rows]
    x = np.arange(n)
    colors = [PALETTE[i % len(PALETTE)] for i in range(n)]

    fig = plt.figure(figsize=(max(12.5, 2.2 * n + 6.0), 8.8), constrained_layout=True)
    gs = fig.add_gridspec(3, 3, height_ratios=[1.0, 1.0, 0.85])

    def _bar_panel(ax: Any, values: list[float], title: str, ylabel: str, fmt: str = "{:.1f}", ylim_top: float | None = None) -> None:
        bars = ax.bar(x, values, color=colors, width=0.58, edgecolor="#222222", linewidth=0.6)
        ax.set_title(title)
        ax.set_ylabel(ylabel)
        ax.set_xticks(x)
        ax.set_xticklabels(labels, rotation=18, ha="right")
        vmax = max(values) if values else 1.0
        top = ylim_top if ylim_top is not None else max(1e-3, vmax * 1.22)
        ax.set_ylim(0, top)
        for bar, val in zip(bars, values):
            ax.text(
                bar.get_x() + bar.get_width() / 2.0,
                val + top * 0.025,
                fmt.format(val),
                ha="center",
                va="bottom",
                fontsize=8.0,
                fontweight="bold",
            )

    # Row 1
    _bar_panel(fig.add_subplot(gs[0, 0]), [r["mean_hz"] for r in rows], "Control Loop Throughput", "Hz", "{:.1f}")
    _bar_panel(fig.add_subplot(gs[0, 1]), [r["paused_pct"] for r in rows], "S1 Pause Overhead", "Paused (%)", "{:.1f}%")

    # Grouped latency panel (S2 vs S3)
    ax_lat = fig.add_subplot(gs[0, 2])
    w = 0.34
    s2_vals = [r["s2_latency_ms"] for r in rows]
    s3_vals = [r["s3_latency_ms"] if r["s3_latency_ms"] is not None else 0.0 for r in rows]
    has_any_s3 = any(r["s3_latency_ms"] is not None for r in rows)
    if has_any_s3:
        b1 = ax_lat.bar(x - w / 2, s2_vals, width=w, color=PALETTE[0], edgecolor="#222222", linewidth=0.6, label="S2 Mean")
        b2 = ax_lat.bar(x + w / 2, s3_vals, width=w, color=PALETTE[1], edgecolor="#222222", linewidth=0.6, label="S3 Mean")
        top_lat = max(max(s2_vals + s3_vals, default=100.0) * 1.25, 100.0)
        ax_lat.set_ylim(0, top_lat)
        for bar, v in zip(b1, s2_vals):
            ax_lat.text(bar.get_x() + bar.get_width() / 2, v + top_lat * 0.02, f"{v:.0f}", ha="center", va="bottom", fontsize=7.5)
        for bar, r in zip(b2, rows):
            if r["s3_latency_ms"] is not None:
                v = r["s3_latency_ms"]
                ax_lat.text(bar.get_x() + bar.get_width() / 2, v + top_lat * 0.02, f"{v:.0f}", ha="center", va="bottom", fontsize=7.5)
        ax_lat.legend(frameon=True, loc="upper right")
    else:
        b1 = ax_lat.bar(x, s2_vals, width=0.55, color=colors, edgecolor="#222222", linewidth=0.6)
        top_lat = max(max(s2_vals, default=100.0) * 1.25, 100.0)
        ax_lat.set_ylim(0, top_lat)
        for bar, v in zip(b1, s2_vals):
            ax_lat.text(bar.get_x() + bar.get_width() / 2, v + top_lat * 0.02, f"{v:.0f}", ha="center", va="bottom", fontsize=8.0)
    ax_lat.set_title("Planner Mean Latency")
    ax_lat.set_ylabel("Latency (ms)")
    ax_lat.set_xticks(x)
    ax_lat.set_xticklabels(labels, rotation=18, ha="right")

    # Row 2
    _bar_panel(fig.add_subplot(gs[1, 0]), [r["visibility_mean"] for r in rows], "Mean Target Visibility", "sigmoid(exist)", "{:.2f}", ylim_top=1.15)
    _bar_panel(fig.add_subplot(gs[1, 1]), [r["yaw_abs_mean_deg"] for r in rows], "Camera Yaw Stability", "Mean |dyaw| (deg)", "{:.2f}")
    _bar_panel(fig.add_subplot(gs[1, 2]), [r["total_path_m"] for r in rows], "Total Exploration Path", "Distance (m)", "{:.1f}")

    # Row 3: Inventory Milestone Completion Matrix (full width)
    ax_ms = fig.add_subplot(gs[2, :])
    ms_keys = [m[0] for m in MILESTONE_SPEC]
    ms_labels = [m[1] for m in MILESTONE_SPEC]
    ax_ms.set_title("Progression Milestone Completion (Inventory + Crafted Prerequisites)")
    ax_ms.set_xlim(-0.5, len(ms_keys) - 0.5)
    ax_ms.set_ylim(-0.6, n - 0.4)
    ax_ms.set_xticks(range(len(ms_keys)))
    ax_ms.set_xticklabels(ms_labels, fontweight="bold")
    ax_ms.set_yticks(range(n))
    ax_ms.set_yticklabels(labels)
    ax_ms.invert_yaxis()
    ax_ms.grid(False)

    for ri, r in enumerate(rows):
        for ci, k in enumerate(ms_keys):
            done = r["milestones"].get(k, False)
            ax_ms.scatter(
                ci,
                ri,
                s=220,
                color="#009E73" if done else "#E5E7EB",
                edgecolors="#1F2937" if done else "#9CA3AF",
                linewidths=1.0,
                zorder=3,
            )
            ax_ms.text(
                ci,
                ri,
                "Y" if done else "-",
                ha="center",
                va="center",
                fontsize=8.0,
                fontweight="bold",
                color="white" if done else "#6B7280",
                zorder=4,
            )

    fig.suptitle("HiSTEVE / ROCKET-3 Experiment Comparison", fontsize=13, fontweight="bold")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=dpi)
    plt.close(fig)


def load_events_jsonl(path: Path) -> list[dict[str, Any]]:
    """Read an ``_events.jsonl`` file safely, skipping malformed lines."""
    events: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8-sig") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                events.append(json.loads(line))
            except json.JSONDecodeError:
                continue
    return events


def plot_timeline(
    events_path: Path,
    out_path: Path,
    summary_path: Path | None = None,
    title: str | None = None,
    dpi: int = 180,
) -> None:
    """Render a multi-track execution timeline PNG from ``_events.jsonl``."""
    plt = _setup_pub_style()
    import matplotlib.patches as mpatches
    events = load_events_jsonl(events_path)
    summary = json.loads(summary_path.read_text(encoding="utf-8-sig")) if (summary_path and summary_path.is_file()) else {}

    state_evts = [e for e in events if e.get("type") == "state"]
    switch_evts = [e for e in events if e.get("type") == "switch"]
    handoff_evts = [e for e in events if e.get("type") == "handoff_trigger"]
    s3_evts = [e for e in events if e.get("type") == "s3_call" and isinstance(e.get("decision"), dict)]
    tool_evts = [e for e in events if e.get("type") == "tool"]
    goal_complete_evts = [e for e in events if e.get("type") == "goal_complete"]

    max_tick = max(
        [int(e.get("tick", 0)) for e in events] + [int(summary.get("ticks_completed") or 100)]
    )
    max_tick = max(20, max_tick)

    # Infer paused intervals from state events where both v and vis are None
    paused_spans: list[tuple[int, int]] = []
    in_pause = False
    p_start = 0
    for e in state_evts:
        t = int(e.get("tick", 0))
        is_paused = (e.get("vis") is None and e.get("v") is None)
        if is_paused and not in_pause:
            in_pause = True
            p_start = t
        elif not is_paused and in_pause:
            in_pause = False
            paused_spans.append((p_start, t))
    if in_pause:
        paused_spans.append((p_start, max_tick))

    fig, axes = plt.subplots(
        4,
        1,
        figsize=(14.0, 9.2),
        sharex=True,
        gridspec_kw={"height_ratios": [1.1, 0.9, 1.5, 0.9]},
        constrained_layout=True,
    )
    ax_sub, ax_trig, ax_aux, ax_ms = axes

    # --- Track 1: Active Subtask Bands + S3 Directives ---
    spans: list[tuple[int, int, str]] = []
    if switch_evts:
        if int(switch_evts[0].get("tick", 0)) > 0:
            spans.append((0, int(switch_evts[0]["tick"]), "explore_for"))
        for i, sw in enumerate(switch_evts):
            t0 = int(sw.get("tick", 0))
            t1 = int(switch_evts[i + 1]["tick"]) if (i + 1) < len(switch_evts) else max_tick
            spans.append((t0, max(t0 + 1, t1), str(sw.get("subtask") or "explore_for")))
    elif state_evts:
        cur_sub = str(state_evts[0].get("subtask") or "explore_for")
        t0 = int(state_evts[0].get("tick", 0))
        for e in state_evts[1:]:
            sub = str(e.get("subtask") or cur_sub)
            if sub != cur_sub:
                spans.append((t0, int(e.get("tick", t0)), cur_sub))
                cur_sub = sub
                t0 = int(e.get("tick", t0))
        spans.append((t0, max_tick, cur_sub))

    seen_subs: list[str] = []
    for t0, t1, sub in spans:
        col = SUBTASK_COLORS.get(sub, "#888888")
        ax_sub.barh(0.5, t1 - t0, left=t0, height=0.55, color=col, edgecolor="white", linewidth=0.4)
        if sub not in seen_subs:
            seen_subs.append(sub)

    for idx, s3e in enumerate(s3_evts):
        t = int(s3e.get("tick", 0))
        dec = s3e["decision"]
        hint = str(dec.get("target_hint") or dec.get("tactical_directive") or "")[:18]
        for ax in axes:
            ax.axvline(t, color="#374151", linestyle="--", linewidth=0.8, alpha=0.55)
        y_pos = 0.88 if (idx % 2 == 0) else 0.12
        ax_sub.text(
            t + max_tick * 0.004,
            y_pos,
            f"S3:{hint}" if hint else "S3",
            fontsize=7.2,
            color="#111827",
            va="center",
            bbox={"boxstyle": "round,pad=0.15", "fc": "white", "ec": "#9CA3AF", "alpha": 0.85},
        )

    ax_sub.set_ylim(0, 1.05)
    ax_sub.set_yticks([])
    ax_sub.set_ylabel("Subtask")
    ax_sub.set_title("Subtask Bands & S3 Strategic Directives")
    sub_handles = [mpatches.Patch(color=SUBTASK_COLORS.get(s, "#888888"), label=s) for s in seen_subs]
    if sub_handles:
        ax_sub.legend(handles=sub_handles, loc="upper left", bbox_to_anchor=(1.01, 1.02), frameon=True, title="Subtasks")

    # --- Track 2: Handoff Triggers & Tool Calls ---
    trigger_types_seen: dict[str, tuple[list[int], list[float]]] = {}
    y_map = {k: i for i, k in enumerate(TRIGGER_STYLE.keys())}
    for he in handoff_evts:
        reason = str(he.get("reason") or "other")
        t = int(he.get("tick", 0))
        if reason not in trigger_types_seen:
            trigger_types_seen[reason] = ([], [])
        trigger_types_seen[reason][0].append(t)
        trigger_types_seen[reason][1].append(float(y_map.get(reason, len(y_map))))

    for reason, (ts, ys) in trigger_types_seen.items():
        col, marker = TRIGGER_STYLE.get(reason, ("#555555", "o"))
        ax_trig.scatter(ts, ys, color=col, marker=marker, s=42, label=reason, zorder=4, edgecolors="#111111", linewidths=0.4)

    ok_tools = [e for e in tool_evts if e.get("ok")]
    if ok_tools:
        ax_trig.scatter(
            [int(e["tick"]) for e in ok_tools],
            [-1.0] * len(ok_tools),
            color="#059669",
            marker="D",
            s=46,
            label="tool_ok",
            zorder=5,
            edgecolors="#064E3B",
            linewidths=0.5,
        )

    ax_trig.set_ylabel("Triggers")
    ax_trig.set_yticks([])
    ax_trig.set_title("StateDetector Handoff Triggers & Deterministic Tool Calls")
    if trigger_types_seen or ok_tools:
        ax_trig.legend(loc="upper left", bbox_to_anchor=(1.01, 1.02), frameon=True, ncol=1)

    # --- Track 3: Visibility & Value + Paused Shaded Spans ---
    for p0, p1 in paused_spans:
        ax_aux.axvspan(p0, p1, color="#D1D5DB", alpha=0.45, zorder=1)
    vis_ts = [int(e["tick"]) for e in state_evts if e.get("vis") is not None]
    vis_ys = [float(e["vis"]) for e in state_evts if e.get("vis") is not None]
    val_ts = [int(e["tick"]) for e in state_evts if e.get("v") is not None]
    val_ys = [float(e["v"]) for e in state_evts if e.get("v") is not None]

    if vis_ts:
        ax_aux.plot(vis_ts, vis_ys, color="#0072B2", linewidth=1.3, label="visibility (sigmoid)", zorder=3)
    ax_aux.set_ylim(-0.05, 1.08)
    ax_aux.set_ylabel("Visibility", color="#0072B2")
    ax_aux.set_title("Policy Auxiliary Heads (Visibility & Critic Value) with Paused Intervals Shaded")

    ax_val = ax_aux.twinx()
    ax_val.spines["top"].set_visible(False)
    if val_ts:
        ax_val.plot(val_ts, val_ys, color="#D55E00", linewidth=1.1, alpha=0.85, label="value (vpred)", zorder=2)
    ax_val.set_ylabel("Value (vpred)", color="#D55E00")

    aux_handles = []
    if vis_ts:
        aux_handles.append(mpatches.Patch(color="#0072B2", label="visibility"))
    if val_ts:
        aux_handles.append(mpatches.Patch(color="#D55E00", label="value (vpred)"))
    if paused_spans:
        aux_handles.append(mpatches.Patch(color="#D1D5DB", label="paused"))
    if aux_handles:
        ax_aux.legend(handles=aux_handles, loc="upper left", bbox_to_anchor=(1.06, 1.02), frameon=True)

    # --- Track 4: Inventory Milestones ---
    first_seen: dict[str, int] = {}
    for e in state_evts:
        t = int(e.get("tick", 0))
        inv = parse_inventory_string(str(e.get("inv") or ""))
        for key, _lbl, patterns in MILESTONE_SPEC:
            if key not in first_seen and any(any(p in it for p in patterns) and qty > 0 for it, qty in inv.items()):
                first_seen[key] = t
    for e in goal_complete_evts:
        first_seen["goal_complete"] = int(e.get("tick", 0))

    ms_order = [(k, lbl) for k, lbl, _ in MILESTONE_SPEC] + [("goal_complete", "Goal Done")]
    if first_seen:
        pts_t, pts_y, pts_lbl = [], [], []
        for idx, (k, lbl) in enumerate(ms_order):
            if k in first_seen:
                pts_t.append(first_seen[k])
                pts_y.append(idx)
                pts_lbl.append(f"{lbl} (t={first_seen[k]})")
        ax_ms.scatter(pts_t, pts_y, color="#009E73", s=75, zorder=4, edgecolors="#064E3B", linewidths=0.8)
        for t, y, lbl in zip(pts_t, pts_y, pts_lbl):
            ax_ms.text(t + max_tick * 0.008, y, lbl, va="center", fontsize=8.0, fontweight="bold", color="#065F46")
    ax_ms.set_ylim(-0.7, len(ms_order) - 0.3)
    ax_ms.set_yticks([])
    ax_ms.set_ylabel("Milestones")
    ax_ms.set_xlabel("Episode Tick (20 ticks = 1.0 s)")
    ax_ms.set_xlim(0, max_tick)
    ax_ms.set_title("Inventory Milestone Arrivals")

    # Secondary top axis in seconds
    sec_ax = ax_sub.secondary_xaxis("top", functions=(lambda t: t / 20.0, lambda s: s * 20.0))
    sec_ax.set_xlabel("Elapsed Sim Time (s)")

    run_title = title or f"Execution Timeline — {events_path.stem}"
    if summary.get("mean_hz"):
        run_title += f"  ({summary.get('architecture', '2layer')} | {summary['mean_hz']:.1f} Hz | inv: {summary.get('final_inventory', '')})"
    fig.suptitle(run_title, fontsize=11.5, fontweight="bold")

    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=dpi)
    plt.close(fig)


def _select_key_ticks(events: list[dict[str, Any]], total_frames: int, num_frames: int) -> list[int]:
    """Choose ``num_frames`` chronological ticks combining milestones/handoffs and even spacing."""
    num_frames = max(2, min(num_frames, max(2, total_frames)))
    max_idx = max(0, total_frames - 1)
    min_gap = max(1, max_idx // max(2, num_frames * 2))

    selected: list[int] = [0, max_idx]
    priority_ticks: list[int] = []
    for e in events:
        etype = e.get("type")
        t = int(e.get("tick", 0))
        if t <= 0 or t >= max_idx:
            continue
        if etype == "goal_complete" or (etype == "tool" and e.get("ok")):
            priority_ticks.append(t)
        elif etype == "handoff_trigger" and e.get("reason") in ("inventory_gain", "pose_stall", "hazard", "visibility_lost"):
            priority_ticks.append(t)
        elif etype == "s3_call" and isinstance(e.get("decision"), dict):
            priority_ticks.append(t)

    for t in priority_ticks:
        if len(selected) >= num_frames:
            break
        if all(abs(t - s) >= min_gap for s in selected):
            selected.append(t)

    # Fill remaining slots evenly across the episode
    if len(selected) < num_frames:
        grid = np.linspace(0, max_idx, num_frames, dtype=int).tolist()
        for t in grid:
            if len(selected) >= num_frames:
                break
            if all(abs(t - s) >= max(1, min_gap // 2) for s in selected):
                selected.append(t)
    while len(selected) < num_frames:
        # Fallback: insert midpoint of largest gap
        selected.sort()
        gaps = [(selected[i + 1] - selected[i], i) for i in range(len(selected) - 1)]
        if not gaps:
            break
        _, idx = max(gaps)
        mid = (selected[idx] + selected[idx + 1]) // 2
        if mid in selected:
            break
        selected.append(mid)

    return sorted(set(selected))[:num_frames]


def _extract_frames_from_video(video_path: Path, frame_indices: list[int], fps: float = 20.0) -> tuple[dict[int, np.ndarray], int]:
    """Extract requested frame indices using ``av``, ``cv2``, ``imageio``, or ``ffmpeg`` fallback."""
    wanted = set(frame_indices)
    frames: dict[int, np.ndarray] = {}

    # 1. PyAV
    try:
        import av  # type: ignore

        container = av.open(str(video_path))
        stream = container.streams.video[0]
        total = int(stream.frames or 0)
        idx = 0
        for frame in container.decode(stream):
            if idx in wanted:
                frames[idx] = frame.to_ndarray(format="rgb24")
            idx += 1
            if len(frames) == len(wanted) and total > 0:
                break
        container.close()
        return frames, max(total, idx)
    except ImportError:
        pass

    # 2. OpenCV
    try:
        import cv2  # type: ignore

        cap = cv2.VideoCapture(str(video_path))
        total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        for idx in sorted(wanted):
            cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
            ok, bgr = cap.read()
            if ok and bgr is not None:
                frames[idx] = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        cap.release()
        return frames, max(total, max(wanted, default=0) + 1)
    except ImportError:
        pass

    # 3. imageio
    try:
        import imageio.v3 as iio  # type: ignore

        all_frames = iio.imread(str(video_path))
        total = len(all_frames)
        for idx in sorted(wanted):
            if 0 <= idx < total:
                frames[idx] = np.asarray(all_frames[idx], dtype=np.uint8)
        return frames, total
    except ImportError:
        pass

    # 4. ffmpeg CLI fallback (works on brick & Linux without Python video packages)
    ffmpeg_bin = shutil.which("ffmpeg")
    if not ffmpeg_bin:
        raise RuntimeError("No video decoder available (install av, opencv-python, imageio, or ffmpeg).")

    ffprobe_bin = shutil.which("ffprobe")
    total = max(wanted, default=0) + 1
    if ffprobe_bin:
        try:
            probe = subprocess.check_output(
                [
                    ffprobe_bin,
                    "-v",
                    "error",
                    "-count_packets",
                    "-select_streams",
                    "v:0",
                    "-show_entries",
                    "stream=nb_read_packets",
                    "-of",
                    "csv=p=0",
                    str(video_path),
                ],
                text=True,
                timeout=15,
            ).strip()
            if probe.isdigit():
                total = max(total, int(probe))
        except Exception:
            pass

    for idx in sorted(wanted):
        ts = max(0.0, float(idx) / max(1.0, fps))
        cmd = [
            ffmpeg_bin,
            "-v",
            "error",
            "-ss",
            f"{ts:.3f}",
            "-i",
            str(video_path),
            "-frames:v",
            "1",
            "-f",
            "image2pipe",
            "-vcodec",
            "png",
            "-",
        ]
        res = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, timeout=15)
        if res.returncode == 0 and res.stdout:
            import io

            img = Image.open(io.BytesIO(res.stdout)).convert("RGB")
            frames[idx] = np.asarray(img, dtype=np.uint8)

    return frames, total


def _caption_for_tick(tick: int, events: list[dict[str, Any]], fps: float = 20.0) -> str:
    """Build a concise one-line caption for a contact-sheet tile."""
    subtask = "explore_for"
    inv = ""
    trigger = ""
    for e in events:
        et = int(e.get("tick", 0))
        if et > tick:
            break
        etype = e.get("type")
        if etype == "switch":
            subtask = str(e.get("subtask") or subtask)
        elif etype == "state":
            subtask = str(e.get("subtask") or subtask)
            inv = str(e.get("inv") or inv)
        elif etype == "handoff_trigger" and abs(tick - et) <= 25:
            trigger = str(e.get("reason") or "")
        elif etype == "tool" and e.get("ok") and abs(tick - et) <= 25:
            trigger = str(e.get("cmd") or "tool")
        elif etype == "goal_complete" and abs(tick - et) <= 25:
            trigger = "GOAL_COMPLETE"

    t_sec = tick / max(1.0, fps)
    tag = trigger if trigger else (inv[:26] if inv and inv != "empty" else "—")
    return f"t={t_sec:5.1f}s | tick {tick} | {subtask} | {tag}"


def build_contact_sheet(
    video_path: Path,
    events_path: Path,
    out_path: Path,
    num_frames: int = 12,
    cols: int = 4,
    fps: float = 20.0,
) -> None:
    """Extract key frames from ``video_path`` and render a captioned grid PNG."""
    events = load_events_jsonl(events_path) if events_path.is_file() else []
    max_evt_tick = max([int(e.get("tick", 0)) for e in events] + [100])

    # Probe frame count & pick key ticks
    _, probed_total = _extract_frames_from_video(video_path, [0], fps=fps)
    total_frames = max(probed_total, max_evt_tick + 1)
    key_ticks = _select_key_ticks(events, total_frames=total_frames, num_frames=num_frames)
    frames, _ = _extract_frames_from_video(video_path, key_ticks, fps=fps)

    ordered = [(t, frames[t]) for t in key_ticks if t in frames]
    if not ordered:
        raise RuntimeError(f"Could not extract any frames from {video_path}")

    tile_w, tile_h = 480, 270
    pad = 10
    header_h = 36
    rows = math.ceil(len(ordered) / max(1, cols))
    canvas_w = cols * tile_w + (cols + 1) * pad
    canvas_h = header_h + rows * tile_h + (rows + 1) * pad
    canvas = Image.new("RGB", (canvas_w, canvas_h), (24, 24, 28))
    draw = ImageDraw.Draw(canvas)
    font = ImageFont.load_default()

    draw.text((pad, 10), f"Contact Sheet — {video_path.name} ({len(ordered)} key frames)", fill=(245, 245, 245), font=font)

    for i, (t, arr) in enumerate(ordered):
        r, c = divmod(i, cols)
        x0 = pad + c * (tile_w + pad)
        y0 = header_h + pad + r * (tile_h + pad)
        tile = Image.fromarray(arr).resize((tile_w, tile_h), Image.BILINEAR)
        # Semi-transparent dark caption strip at bottom
        overlay = Image.new("RGBA", (tile_w, tile_h), (0, 0, 0, 0))
        odraw = ImageDraw.Draw(overlay)
        odraw.rectangle([(0, tile_h - 26), (tile_w, tile_h)], fill=(0, 0, 0, 185))
        cap = _caption_for_tick(t, events, fps=fps)
        odraw.text((8, tile_h - 20), cap, fill=(255, 255, 255, 255), font=font)
        tile = Image.alpha_composite(tile.convert("RGBA"), overlay).convert("RGB")
        canvas.paste(tile, (x0, y0))

    out_path.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(out_path, format="PNG")


def _expand_paths(raw_args: list[str]) -> list[Path]:
    out: list[Path] = []
    for item in raw_args:
        matches = sorted(glob.glob(item))
        if matches:
            out.extend(Path(m) for m in matches)
        else:
            p = Path(item)
            if p.exists():
                out.append(p)
    return out


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Analyze & visualize HiSTEVE / ROCKET-3 runs.")
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_cmp = sub.add_parser("compare", help="Compare run summary JSONs -> markdown table + comparison_metrics.png")
    p_cmp.add_argument("runs", nargs="+", help="Run summary JSON paths (globs allowed)")
    p_cmp.add_argument("--out", type=Path, required=True, help="Output directory")
    p_cmp.add_argument("--labels", nargs="*", default=None, help="Optional custom labels matching runs")
    p_cmp.add_argument("--table-only", action="store_true", help="Write markdown table only (skip matplotlib PNG)")
    p_cmp.add_argument("--dpi", type=int, default=180)

    p_tl = sub.add_parser("timeline", help="Plot multi-track timeline PNG from _events.jsonl")
    p_tl.add_argument("--events", type=Path, required=True, help="Path to *_events.jsonl")
    p_tl.add_argument("--summary", type=Path, default=None, help="Optional matching summary .json")
    p_tl.add_argument("--out", type=Path, required=True, help="Output PNG path")
    p_tl.add_argument("--title", type=str, default=None)
    p_tl.add_argument("--dpi", type=int, default=180)

    p_cs = sub.add_parser("contact_sheet", help="Extract captioned key-frame contact sheet PNG from .mp4 + _events.jsonl")
    p_cs.add_argument("--video", type=Path, required=True, help="Path to run .mp4")
    p_cs.add_argument("--events", type=Path, required=True, help="Path to *_events.jsonl")
    p_cs.add_argument("--out", type=Path, required=True, help="Output PNG path")
    p_cs.add_argument("--num-frames", type=int, default=12)
    p_cs.add_argument("--cols", type=int, default=4)
    p_cs.add_argument("--fps", type=float, default=20.0)

    args = parser.parse_args(argv)

    if args.cmd == "compare":
        paths = _expand_paths(args.runs)
        if not paths:
            raise SystemExit("No matching run JSON files found.")
        custom_labels = args.labels if (args.labels and len(args.labels) == len(paths)) else [None] * len(paths)
        rows = [extract_run_metrics(p, lbl) for p, lbl in zip(paths, custom_labels)]
        md = format_comparison_markdown(rows)
        print(md)
        args.out.mkdir(parents=True, exist_ok=True)
        (args.out / "comparison_table.md").write_text(md + "\n", encoding="utf-8")
        if args.table_only:
            print(f"\n[analyze_runs] saved {args.out / 'comparison_table.md'} (table-only)")
        else:
            out_png = args.out / "comparison_metrics.png"
            plot_comparison_metrics(rows, out_png, dpi=args.dpi)
            print(f"\n[analyze_runs] saved {out_png} and {args.out / 'comparison_table.md'}")
        return 0

    if args.cmd == "timeline":
        plot_timeline(args.events, args.out, summary_path=args.summary, title=args.title, dpi=args.dpi)
        print(f"[analyze_runs] saved timeline to {args.out}")
        return 0

    if args.cmd == "contact_sheet":
        build_contact_sheet(
            args.video,
            args.events,
            args.out,
            num_frames=args.num_frames,
            cols=args.cols,
            fps=args.fps,
        )
        print(f"[analyze_runs] saved contact sheet to {args.out}")
        return 0

    return 1


if __name__ == "__main__":
    raise SystemExit(main())
