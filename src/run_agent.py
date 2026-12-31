"""Unified HiSTEVE harness runner supporting ROCKET-3 and STEVE-1 backends.

Core architecture:
- Environment-agnostic ``src/harness/`` manages subtask catalog, structured
  working memory, and policy-coupled + multi-signal ``StateDetector``.
- Swappable ``src/agents/`` provides ``Rocket3Agent`` (default) or ``Steve1Agent``.
- Async System 2 thread (``SpatialSystem2Orchestrator``) runs Gemini 2D pointing
  and visual verification without ever blocking the 20 Hz System 1 motor loop.
- Deterministic ``src/tools.py`` handles crafting and hotbar equipping.
"""

from __future__ import annotations

import argparse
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

from adapters import MineStudioAdapter
from agents.dual_s1_agent import DualS1Agent
from agents.motion_agent import MotionAgent
from agents.rocket3_agent import Rocket3Agent
from agents.steve1_agent import Steve1Agent
from er_brain import ER_ACTION_TO_SUBTASK, ERDecision, GeminiEROrchestrator
from harness.bridge import (
    HarnessBridge,
    StallUnstickReflex,
    check_raw_material_wake,
    check_s3_wake_on_inv,
    should_pause_on_trigger,
    should_skip_duplicate_s3_tools,
    should_wake_s2_on_s3,
)
from harness.detector import DetectorConfig, StateDetector, StepObservation
from harness.geometry import CameraPose, estimate_target_world_xyz, maybe_reproject_target
from harness.interfaces import ActionAgent, EnvAdapter, GoalSpec, PolicyContext
from harness.memory import (
    ChunkExecutionReport,
    LandmarkSnapshot,
    StructuredMemory,
    SubtaskRecord,
    make_landmark_thumb,
)
from harness.subtasks import SUBTASK_CATALOG, build_active_catalog, get_subtask
from local_s2 import LocalTacticalS2, OpenHALocalS2
from system2 import (
    SpatialSystem2Decision,
    SpatialSystem2Orchestrator,
    StrategicStep,
    StrategicSystem3Decision,
    StrategicSystem3Orchestrator,
    resolve_plan_steps,
)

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


def local_s2_worker_loop(
    bridge: HarnessBridge,
    local_s2: LocalTacticalS2 | OpenHALocalS2,
    goal: str,
    poll_interval_sec: float,
) -> None:
    while not bridge.stop_event.is_set():
        bridge.replan_event.wait(timeout=poll_interval_sec)
        bridge.replan_event.clear()
        if bridge.stop_event.is_set():
            break

        (
            tick,
            frame,
            pose,
            inv_summary,
            proprio_text,
            memory_text,
            reason,
            ticks_on_subtask,
            policy_summary,
            gen,
        ) = bridge.read_for_local_s2()
        if frame is None:
            continue

        directive, target_hint = bridge.get_directive()
        eff_directive = directive or goal
        if isinstance(local_s2, OpenHALocalS2):
            hist_frames = bridge.read_recent_frames(count=max(0, local_s2.n_frames - 1), min_age_ticks=5)
            decision, meta = local_s2.decide(
                frame_rgb=frame,
                directive=eff_directive,
                target_hint=target_hint,
                inventory_summary=inv_summary,
                memory_text=memory_text,
                handoff_reason=reason,
                ticks_on_subtask=ticks_on_subtask,
                policy_summary=policy_summary,
                proprioception_text=proprio_text,
                history_frames=hist_frames,
            )
        else:
            decision, meta = local_s2.decide(
                frame_rgb=frame,
                directive=eff_directive,
                target_hint=target_hint,
                inventory_summary=inv_summary,
                memory_text=memory_text,
                handoff_reason=reason,
                ticks_on_subtask=ticks_on_subtask,
                policy_summary=policy_summary,
                proprioception_text=proprio_text,
            )
        bridge.post_decision(tick, decision, frame, pose, meta, reason, gen=gen)
        if decision is not None:
            if meta.get("needs_s3") and reason != "s3_directive_update":
                bridge.try_escalate_s3(tick, cooldown_ticks=200)
            elif (
                isinstance(local_s2, OpenHALocalS2)
                and bridge.consecutive_s2_grounding_misses >= 2
                and reason != "s3_directive_update"
            ):
                if bridge.try_escalate_s3(tick, cooldown_ticks=100, reason="target_not_visible"):
                    with bridge.lock:
                        if bridge.memory.last_chunk_report is not None:
                            bridge.memory.last_chunk_report.end_reason = "target_not_visible"
            if isinstance(local_s2, OpenHALocalS2):
                print(
                    f"[openha-s2 @ tick {tick}] trigger={reason} gen={gen} "
                    f"motion={meta.get('motion')!r} subtask={decision.subtask_id} "
                    f"frames={meta.get('n_frames')} ({meta.get('latency_ms')} ms, "
                    f"tok={meta.get('input_tokens')}/{meta.get('output_tokens')})",
                    flush=True,
                )
            else:
                print(
                    f"[local-s2 @ tick {tick}] trigger={reason} gen={gen} subtask={decision.subtask_id} "
                    f"int={decision.interaction_type} target={decision.target_label!r} "
                    f"pt_yx={decision.target_point_yx} (raw_xy={meta.get('raw_point_xy')}) "
                    f"prev={decision.prev_outcome} needs_s3={meta.get('needs_s3')} "
                    f"({meta.get('latency_ms')} ms, tok={meta.get('input_tokens')}/{meta.get('output_tokens')}) "
                    f"| {decision.observation}",
                    flush=True,
                )
        else:
            print(f"[local-s2 @ tick {tick}] ERROR: {meta}", flush=True)


def s3_worker_loop(
    bridge: HarnessBridge,
    s3: StrategicSystem3Orchestrator,
    goal: str,
    poll_interval_sec: float,
    history_frames: int = 0,
) -> None:
    while not bridge.stop_event.is_set():
        bridge.s3_replan_event.wait(timeout=poll_interval_sec)
        bridge.s3_replan_event.clear()
        if bridge.stop_event.is_set():
            break

        (
            tick,
            frame,
            hist_frames,
            current_directive,
            inv_summary,
            craftable_text,
            proprio_text,
            memory_text,
            reason,
        ) = bridge.read_for_s3(history_count=history_frames)
        if frame is None:
            continue

        tool_exec = bridge.execute_tools_sync if (s3.tool_mode == "native_tools" and s3.enable_tools) else None
        decision, meta = s3.decide(
            frame_rgb=frame,
            goal=goal,
            current_directive=current_directive or goal,
            inventory_summary=inv_summary,
            memory_text=memory_text,
            trigger_reason=reason,
            craftable_text="",
            proprioception_text=proprio_text,
            history_frames=hist_frames if history_frames > 0 else None,
            tool_executor=tool_exec,
        )
        bridge.post_s3_decision(tick, decision, meta, reason)
        if decision is not None:
            resolved_steps = resolve_plan_steps(decision)
            chunk_str = " -> ".join(
                f"{st.mode}:{st.command!r}({st.ticks}t)" for st in resolved_steps
            ) or "(empty)"
            step_hints = [st.target_hint for st in resolved_steps if st.target_hint]
            hint_str = step_hints[0] if step_hints else str(getattr(decision, "target_hint", "") or "")
            watches_str = [(w.item, w.count) for w in (getattr(decision, "wake_on_inv", None) or [])]
            rounds_str = f" rounds={meta.get('native_tool_rounds')}" if meta.get("tool_mode") == "native_tools" else ""
            print(
                f"[s3 @ tick {tick}] trigger={reason} chunk=[{chunk_str}] "
                f"hint={hint_str!r} wake={watches_str} cmds={decision.fallback_commands}{rounds_str} "
                f"done={decision.goal_complete} ({meta.get('latency_ms')} ms, "
                f"tok={meta.get('input_tokens')}/{meta.get('output_tokens')}) | {decision.observation}",
                flush=True,
            )
        elif meta.get("skipped") != "backoff":
            print(f"[s3 @ tick {tick}] ERROR: {meta}", flush=True)


def s2_worker_loop(
    bridge: HarnessBridge,
    s2: SpatialSystem2Orchestrator,
    goal: str,
    poll_interval_sec: float,
    rich_s2: bool = False,
) -> None:
    while not bridge.stop_event.is_set():
        bridge.replan_event.wait(timeout=poll_interval_sec)
        bridge.replan_event.clear()
        if bridge.stop_event.is_set():
            break

        (
            tick,
            frame,
            pose,
            hist_frames,
            inv_summary,
            craftable_text,
            proprio_text,
            memory_text,
            reason,
            ticks_on_subtask,
            policy_summary,
            gen,
        ) = bridge.read_for_s2()
        if frame is None:
            continue

        decision, meta = s2.decide(
            frame_rgb=frame,
            goal=goal,
            inventory_summary=inv_summary,
            memory_text=memory_text,
            handoff_reason=reason,
            ticks_on_subtask=ticks_on_subtask,
            policy_summary=policy_summary,
            history_frames=hist_frames if rich_s2 else None,
            proprioception_text=proprio_text if rich_s2 else "",
            craftable_text=craftable_text,
        )
        bridge.post_decision(tick, decision, frame, pose, meta, reason, gen=gen)
        if decision is not None:
            print(
                f"[s2 @ tick {tick}] trigger={reason} subtask={decision.subtask_id} "
                f"int={decision.interaction_type} target={decision.target_label!r} "
                f"pt={decision.target_point_yx} box={decision.target_bbox_yxyx} "
                f"prev={decision.prev_outcome} fb={decision.fallback_command!r} "
                f"({meta.get('latency_ms')} ms, tok={meta.get('input_tokens')}/{meta.get('output_tokens')}) "
                f"| {decision.observation}",
                flush=True,
            )
        elif meta.get("skipped") != "backoff":
            print(f"[s2 @ tick {tick}] ERROR: {meta}", flush=True)


def er_worker_loop(
    bridge: HarnessBridge,
    er_brain: GeminiEROrchestrator,
    goal: str,
    poll_interval_sec: float,
    history_frames: int = 2,
) -> None:
    while not bridge.stop_event.is_set():
        bridge.replan_event.wait(timeout=poll_interval_sec)
        bridge.replan_event.clear()
        if bridge.stop_event.is_set():
            break

        (
            tick,
            cur_fid,
            frame,
            pose,
            tagged_hist,
            inv_summary,
            proprio_text,
            memory_text,
            reason,
            gen,
        ) = bridge.read_for_er(history_count=history_frames)
        if frame is None:
            continue

        tool_exec = bridge.execute_tools_sync if er_brain.enable_tools else None
        decision, meta = er_brain.decide(
            frame_id=cur_fid,
            frame_rgb=frame,
            pose=pose,
            goal=goal,
            inventory_summary=inv_summary,
            memory_text=memory_text,
            trigger_reason=reason,
            proprioception_text=proprio_text,
            history_frames=tagged_hist if history_frames > 0 else None,
            tool_executor=tool_exec,
        )
        bridge.post_er_decision(tick, decision, cur_fid, frame, pose, meta, reason, gen=gen)
        if decision is not None:
            watches_str = [(w.item, w.count) for w in (decision.wake_on_inv or [])]
            if decision.kind == "ground_target":
                act_str = (
                    f"ground_target(fid={decision.frame_id}, pt={decision.point_yx}, "
                    f"act={decision.action}, lbl={decision.label!r}, t={decision.max_ticks})"
                )
            elif decision.kind == "run_motion":
                act_str = f"run_motion({decision.motion_command!r}, t={decision.max_ticks})"
            else:
                act_str = "finish_goal()"
            print(
                f"[er-rest @ tick {tick}] trigger={reason} gen={gen} {act_str} "
                f"wake={watches_str} rounds={meta.get('native_tool_rounds', 0)} "
                f"({meta.get('latency_ms')} ms, tok={meta.get('input_tokens')}/{meta.get('output_tokens')}, "
                f"cached={meta.get('cached_tokens', 0)}, think={meta.get('thoughts_tokens', 0)}) "
                f"| {decision.observation}",
                flush=True,
            )
        elif meta.get("skipped") != "backoff":
            print(f"[er-rest @ tick {tick}] ERROR: {meta}", flush=True)


def build_agent(
    cfg: dict[str, Any],
    backend_override: str | None,
    ckpt_override: str | None,
    cache_goal_encoding: bool = True,
    reset_mem_override: bool | None = None,
    temperature_override: float | None = None,
    top_p_override: float | None = None,
    deterministic_override: bool | None = None,
) -> tuple[str, ActionAgent]:
    s1_cfg = cfg["system1"]
    sim_cfg = cfg["sim"]
    backend = (backend_override or s1_cfg.get("backend", "rocket3")).lower().strip()
    obs_size = tuple(int(x) for x in sim_cfg.get("obs_size", [224, 224]))
    dtype = str(s1_cfg.get("dtype", "bf16"))
    reset_mem = bool(s1_cfg.get("reset_memory_on_goal", False)) if reset_mem_override is None else reset_mem_override
    temp = float(s1_cfg.get("temperature", 1.0)) if temperature_override is None else temperature_override
    top_p_raw = s1_cfg.get("top_p", None) if top_p_override is None else top_p_override
    top_p = float(top_p_raw) if top_p_raw is not None and float(top_p_raw) > 0.0 else None
    det = bool(s1_cfg.get("deterministic", False)) if deterministic_override is None else deterministic_override

    if backend == "rocket3":
        agent: ActionAgent = Rocket3Agent(
            repo_id=str(s1_cfg.get("repo_id", "CraftJarvis/ROCKET-3-1.5x")),
            filename=str(s1_cfg.get("filename", "rocket3.ckpt")),
            checkpoint_path=ckpt_override,
            device="cuda",
            dtype=dtype,
            deterministic=det,
            reset_memory_on_goal=reset_mem,
            obs_size=(obs_size[0], obs_size[1]),
            use_sam2=bool(s1_cfg.get("use_sam2", False)),
            cache_goal_encoding=cache_goal_encoding,
            temperature=temp,
            top_p=top_p,
        )
        return "rocket3", agent

    if backend == "steve1":
        agent = Steve1Agent(
            checkpoint=ckpt_override or str(s1_cfg.get("steve1_checkpoint", "CraftJarvis/MineStudio_STEVE-1.official")),
            device="cuda",
            dtype=dtype,
            cfg_lambda=float(s1_cfg.get("cfg_lambda", 3.5)),
            reset_memory_on_goal=reset_mem,
            obs_size=(128, 128),
        )
        return "steve1", agent

    if backend == "motion_policy":
        agent = MotionAgent(
            repo_id=str(s1_cfg.get("repo_id", "CraftJarvis/Minecraft-Motion_policy-2509")),
            checkpoint_path=ckpt_override,
            device="cuda",
            dtype=dtype,
            deterministic=det,
            reset_memory_on_goal=reset_mem,
            obs_size=(128, 128),
            temperature=temp,
            top_p=top_p,
        )
        return "motion_policy", agent

    if backend == "dual_s1":
        agent = DualS1Agent(
            rocket_repo_id=str(s1_cfg.get("repo_id", "CraftJarvis/ROCKET-3-1.5x")),
            rocket_filename=str(s1_cfg.get("filename", "rocket3.ckpt")),
            motion_repo_id=str(s1_cfg.get("motion_repo_id", "CraftJarvis/Minecraft-Motion_policy-2509")),
            checkpoint_path=ckpt_override,
            device="cuda",
            dtype=dtype,
            deterministic=det,
            reset_memory_on_goal=reset_mem,
            rocket_obs_size=(obs_size[0], obs_size[1]),
            use_sam2=bool(s1_cfg.get("use_sam2", True)),
            cache_goal_encoding=cache_goal_encoding,
            temperature=temp,
            top_p=top_p,
            explore_motion=str(s1_cfg.get("explore_motion", "move forward,jump")),
        )
        return "dual_s1", agent

    raise ValueError(f"Unsupported backend: {backend}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Portable HiSTEVE Harness + ROCKET-3 / STEVE-1 runner")
    parser.add_argument("--config", type=Path, default=Path("configs/rocket3.toml"))
    parser.add_argument("--backend", type=str, default=None, choices=["rocket3", "steve1", "motion_policy", "dual_s1"])
    parser.add_argument("--checkpoint", type=str, default=None, help="Optional local checkpoint override")
    parser.add_argument(
        "--goal",
        type=str,
        default="Gather wood logs from nearby trees, then craft planks and sticks.",
    )
    parser.add_argument("--ticks", type=int, default=350, help="Total ticks (20 ticks = 1s)")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--biome", type=str, default="forest")
    parser.add_argument("--out-dir", type=Path, default=Path("outputs/rocket3"))
    parser.add_argument("--run-record", type=Path, default=None)
    parser.add_argument("--poll-interval", type=float, default=None)
    parser.add_argument("--no-tools", action="store_true")
    parser.add_argument("--no-action-mask", action="store_true")
    parser.add_argument("--no-goal-cache", action="store_true", help="Disable ROCKET-3 static goal-patch caching (for A/B profiling)")
    parser.add_argument("--no-video", action="store_true", help="Skip H.264 MP4 recording (for pure control-loop profiling)")
    parser.add_argument("--reset-mem-on-goal", action="store_true", default=None, help="Reset S1 recurrent memory & prev_action on every goal switch")
    parser.add_argument("--pause-on-replan", action="store_true", default=None, help="Hold S1 still during handoff-triggered S2 replanning so O_g == O_t")
    parser.add_argument("--no-pause-on-replan", action="store_true", help="Explicitly disable pause_on_replan (e.g. when testing --reproject-3d async)")
    parser.add_argument("--soft-replan-no-pause", action="store_true", default=None, help="RTC-inspired continuous execution: only pause S1 on hard triggers, not soft proactive triggers")
    parser.add_argument("--no-soft-replan-no-pause", action="store_true", help="Disable soft_replan_no_pause")
    parser.add_argument("--temperature", type=float, default=None, help="Override S1 sampling temperature")
    parser.add_argument("--top-p", type=float, default=None, help="Override S1 nucleus top-p sampling (0..1)")
    parser.add_argument("--deterministic", action="store_true", default=None, help="Use argmax deterministic S1 action sampling")
    parser.add_argument("--max-cam-deg", type=float, default=None, help="Clamp per-tick camera pitch/yaw delta in degrees (0 = unclamped)")
    parser.add_argument("--cam-ema-alpha", type=float, default=None, help="Optional camera slew EMA smoothing factor in [0, 1) (0 = disabled)")
    parser.add_argument("--scan-explore", action="store_true", default=None, help="Use smooth deterministic pan-and-step scan for explore_for instead of ROCKET-3")
    parser.add_argument("--crafting-memory", action="store_true", default=None, help="Record tool outcomes in StructuredMemory and show craftable_now to S2")
    parser.add_argument("--ego-primitives", action="store_true", default=None, help="Enable ego-centric escape/reposition ('home') primitives (back_up, turn_left/right, level_pitch, look_down)")
    parser.add_argument("--no-dig-down", action="store_true", help="Exclude dig_down primitive from S2 catalog (for ablation testing)")
    parser.add_argument("--rich-s2", action="store_true", default=None, help="Send 3-frame temporal history + proprioception (pitch/yaw/y/disp) to S2")
    parser.add_argument("--reproject-3d", action="store_true", default=None, help="Re-project S2 2D target point via 3D pinhole ray onto live frame")
    parser.add_argument("--local-s2-url", type=str, default=None, help="Override local llama-server URL for 3-layer tactical S2")
    parser.add_argument("--local-s2-temp", type=float, default=None, help="Override OpenHA local S2 sampling temperature")
    parser.add_argument("--local-s2-history", type=int, default=None, help="Override OpenHA local S2 multi-turn history length")
    parser.add_argument("--s3-history-frames", type=int, default=None, help="Number of rolling past frames sent to S3 (0 = current only)")
    parser.add_argument("--s3-history-interval", type=int, default=None, help="Tick interval between S3 rolling history frames (e.g. 30 or 60)")
    parser.add_argument("--s3-tool-mode", type=str, default=None, choices=["json_batch", "native_tools"], help="S3 inventory tool mode (json_batch vs native_tools)")
    parser.add_argument("--brain-mode", type=str, default="auto", choices=["auto", "er_rest"], help="Override high-level brain mode (e.g. er_rest for Gemini Robotics-ER 2 REST)")
    parser.add_argument(
        "--init-cmd",
        action="append",
        default=[],
        help="Repeatable Minecraft slash command executed right after env.reset() (e.g. '/summon minecraft:sheep ~4 ~1 ~4')",
    )
    parser.add_argument("--allow-gui", action="store_true")
    args = parser.parse_args()

    if not args.allow_gui and os.environ.get("DISPLAY") == ":0":
        raise SystemExit("Refusing to run on DISPLAY=:0 — use scripts/run_headless.sh or --allow-gui.")

    force_ipv4()
    cfg = load_config(args.config)
    sim_cfg = cfg["sim"]
    s2_cfg = cfg["system2"]
    det_cfg_raw = cfg.get("detector", {})

    if not torch.cuda.is_available():
        raise SystemExit("CUDA GPU is required.")

    target_hz = float(sim_cfg.get("target_hz", 20))
    obs_size = tuple(int(x) for x in sim_cfg.get("obs_size", [224, 224]))
    render_size = tuple(int(x) for x in sim_cfg.get("render_size", [640, 360]))
    mask_enabled = not args.no_action_mask

    s1_cfg = cfg["system1"]
    pause_on_replan = (
        False
        if args.no_pause_on_replan
        else (bool(s1_cfg.get("pause_on_replan", False)) if args.pause_on_replan is None else args.pause_on_replan)
    )
    soft_replan_no_pause = (
        False
        if args.no_soft_replan_no_pause
        else (
            bool(s1_cfg.get("soft_replan_no_pause", False))
            if args.soft_replan_no_pause is None
            else args.soft_replan_no_pause
        )
    )
    max_cam_deg = float(s1_cfg.get("max_cam_deg", 0.0)) if args.max_cam_deg is None else args.max_cam_deg
    cam_ema_alpha = float(s1_cfg.get("cam_ema_alpha", 0.0)) if args.cam_ema_alpha is None else args.cam_ema_alpha
    scan_explore = bool(s1_cfg.get("scan_explore", False)) if args.scan_explore is None else args.scan_explore
    crafting_memory = bool(s2_cfg.get("crafting_memory", False)) if args.crafting_memory is None else args.crafting_memory
    ego_primitives = bool(s1_cfg.get("ego_primitives", False)) if args.ego_primitives is None else args.ego_primitives
    auto_unstick_on_stall = bool(s1_cfg.get("auto_unstick_on_stall", True))
    include_use_subtasks = bool(s1_cfg.get("include_use_subtasks", False))
    include_dig_down = False if args.no_dig_down else bool(s1_cfg.get("include_dig_down", True))
    rich_s2 = bool(s2_cfg.get("rich_s2", False)) if args.rich_s2 is None else args.rich_s2
    reproject_3d = bool(s1_cfg.get("reproject_3d", False)) if args.reproject_3d is None else args.reproject_3d

    active_catalog = build_active_catalog(
        ego_primitives=ego_primitives,
        include_use_subtasks=include_use_subtasks,
        include_dig_down=include_dig_down,
    )

    local_s2_cfg = cfg.get("system2_local", {})
    er_rest = (args.brain_mode == "er_rest") or (str(s2_cfg.get("mode", "")).strip().lower() == "er_rest")
    three_layer = (not er_rest) and (bool(local_s2_cfg.get("enabled", False)) or bool(args.local_s2_url))
    local_s2: LocalTacticalS2 | OpenHALocalS2 | None = None
    s3: StrategicSystem3Orchestrator | None = None
    s2: SpatialSystem2Orchestrator | None = None
    er_brain: GeminiEROrchestrator | None = None

    if er_rest:
        er_brain = GeminiEROrchestrator(
            model=str(s2_cfg.get("model", "gemini-robotics-er-2-preview")),
            media_resolution=str(s2_cfg.get("media_resolution", "low")),
            thinking_level=str(s2_cfg.get("thinking_level", "low")),
            frame_max_dim=int(s2_cfg.get("frame_max_dim", 512)),
            history_frame_max_dim=int(s2_cfg.get("history_frame_max_dim", 384)),
            enable_tools=not args.no_tools,
        )
    elif three_layer:
        local_url = args.local_s2_url or str(local_s2_cfg.get("base_url", "http://127.0.0.1:8080"))
        local_mode = str(local_s2_cfg.get("mode", "tactical_json")).strip().lower()
        if local_mode.startswith("openha_"):
            openha_prompt_mode = local_mode.removeprefix("openha_")
            local_s2 = OpenHALocalS2(
                base_url=local_url,
                model=str(local_s2_cfg.get("model", "openha-7b-Q4_K_M")),
                frame_width=int(local_s2_cfg.get("frame_width", 384)),
                frame_height=int(local_s2_cfg.get("frame_height", 216)),
                n_frames=int(local_s2_cfg.get("n_frames", 1)),
                max_tokens=int(local_s2_cfg.get("max_tokens", 24)),
                timeout_sec=float(local_s2_cfg.get("timeout_sec", 10.0)),
                motion_budget_ticks=int(local_s2_cfg.get("motion_budget_ticks", 40)),
                temperature=(
                    float(local_s2_cfg.get("temperature", 0.7))
                    if args.local_s2_temp is None
                    else args.local_s2_temp
                ),
                top_p=float(local_s2_cfg.get("top_p", 0.99)),
                history_turns=(
                    int(local_s2_cfg.get("history_turns", 0))
                    if args.local_s2_history is None
                    else args.local_s2_history
                ),
                prompt_mode=openha_prompt_mode,
                no_approach=bool(local_s2_cfg.get("no_approach", True)),
            )
        else:
            # Exclude turn_left/turn_right from single-frame local S2 to prevent 20-tick turn oscillation;
            # ROCKET-3 smoothly turns toward any off-center point_2d directly.
            local_catalog = {k: v for k, v in active_catalog.items() if k not in ("turn_left", "turn_right")}
            local_s2 = LocalTacticalS2(
                base_url=local_url,
                model=str(local_s2_cfg.get("model", "Qwen3VL-4B-Instruct-Q4_K_M")),
                subtask_catalog=local_catalog,
                frame_max_dim=int(local_s2_cfg.get("frame_max_dim", 384)),
                jpeg_quality=int(local_s2_cfg.get("jpeg_quality", 80)),
                max_tokens=int(local_s2_cfg.get("max_tokens", 64)),
                timeout_sec=float(local_s2_cfg.get("timeout_sec", 10.0)),
            )
        if not local_s2.health_check():
            raise SystemExit(
                f"3-layer mode enabled, but local llama-server is not healthy at {local_url}/health. "
                f"Start it first with scripts/start_local_s2.sh."
            )
        s3_tool_mode = str(args.s3_tool_mode or s2_cfg.get("tool_mode", "json_batch")).strip().lower()
        s3 = StrategicSystem3Orchestrator(
            model=str(s2_cfg["model"]),
            media_resolution=str(s2_cfg.get("media_resolution", "medium")),
            thinking_level=str(s2_cfg.get("thinking_level", "minimal")),
            frame_max_dim=int(s2_cfg.get("frame_max_dim", 512)),
            enable_tools=not args.no_tools,
            tool_mode=s3_tool_mode,
        )
    else:
        s2 = SpatialSystem2Orchestrator(
            model=str(s2_cfg["model"]),
            subtask_catalog=active_catalog,
            media_resolution=str(s2_cfg.get("media_resolution", "medium")),
            thinking_level=str(s2_cfg.get("thinking_level", "minimal")),
            frame_max_dim=int(s2_cfg.get("frame_max_dim", 512)),
            enable_tools=not args.no_tools,
        )

    args.out_dir.mkdir(parents=True, exist_ok=True)
    run_stamp = dt.datetime.now(dt.timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    video_path = args.out_dir / f"run_{run_stamp}.mp4"
    events_path = args.out_dir / f"run_{run_stamp}_events.jsonl"
    masks_dir = args.out_dir / f"run_{run_stamp}_masks"

    def _save_goal_mask_artifacts(
        tick_id: int,
        goal_frame: np.ndarray | None,
        goal_mask: np.ndarray | None,
        pt_yx: tuple[float, float] | None,
    ) -> tuple[str | None, str | None]:
        if args.no_video or goal_mask is None or not np.any(goal_mask):
            return None, None
        from PIL import Image, ImageDraw

        masks_dir.mkdir(parents=True, exist_ok=True)
        mask_rel = f"{masks_dir.name}/mask_t{tick_id:05d}.png"
        mask_u8 = (np.asarray(goal_mask) > 0).astype(np.uint8) * 255
        Image.fromarray(mask_u8, mode="L").save(args.out_dir / mask_rel)

        pip_rel: str | None = None
        if goal_frame is not None:
            pip_w, pip_h = 160, 90
            base = Image.fromarray(goal_frame).resize((pip_w, pip_h), Image.BILINEAR).convert("RGBA")
            m_img = Image.fromarray(mask_u8, mode="L").resize((pip_w, pip_h), Image.NEAREST)
            tint = Image.new("RGBA", (pip_w, pip_h), (0, 235, 255, 115))
            blank = Image.new("RGBA", (pip_w, pip_h), (0, 0, 0, 0))
            mask_rgba = Image.composite(tint, blank, m_img)
            comp = Image.alpha_composite(base, mask_rgba)
            if pt_yx is not None:
                d = ImageDraw.Draw(comp)
                py = int(round(float(pt_yx[0]) / 1000.0 * pip_h))
                px = int(round(float(pt_yx[1]) / 1000.0 * pip_w))
                d.ellipse([(px - 4, py - 4), (px + 4, py + 4)], outline=(255, 255, 0, 255), width=2)
                d.line([(px - 7, py), (px + 7, py)], fill=(255, 255, 0, 255), width=1)
                d.line([(px, py - 7), (px, py + 7)], fill=(255, 255, 0, 255), width=1)
            pip_rel = f"{masks_dir.name}/pip_t{tick_id:05d}.jpg"
            comp.convert("RGB").save(args.out_dir / pip_rel, format="JPEG", quality=85)
        return mask_rel, pip_rel

    torch.cuda.reset_peak_memory_stats()
    backend_name, agent = build_agent(
        cfg,
        args.backend,
        args.checkpoint,
        cache_goal_encoding=not args.no_goal_cache,
        reset_mem_override=args.reset_mem_on_goal,
        temperature_override=args.temperature,
        top_p_override=args.top_p,
        deterministic_override=args.deterministic,
    )

    print(
        f"[run_agent] backend={backend_name} | obs_size={obs_size} | S2={s2_cfg['model']} | "
        f"ticks={args.ticks} | goal={args.goal!r}",
        flush=True,
    )

    env: EnvAdapter = MineStudioAdapter(
        obs_size=obs_size,
        render_size=render_size,
        seed=args.seed,
        biome=args.biome,
    )
    init_step = env.reset()
    init_commands = list(sim_cfg.get("init_commands", []) or []) + list(args.init_cmd or [])
    for cmd in init_commands:
        cmd_clean = str(cmd).strip()
        if cmd_clean and hasattr(env, "execute_cmd"):
            init_step = env.execute_cmd(cmd_clean, settle_ticks=3)
            print(f"[init-cmd] {cmd_clean}", flush=True)
    agent.reset()

    first_frame = init_step.frame_rgb
    # Seed System 1 with an initial forward-horizon waypoint / motion so tick 0..N is never blank
    if backend_name == "motion_policy":
        agent.set_goal(
            GoalSpec(
                skill_id="explore_for",
                instruction="Motion: move forward",
                interaction_type="approach",
                max_ticks=40,
                metadata={"target_label": "move forward", "motion": "move forward"},
            )
        )
    else:
        agent.set_goal(
            GoalSpec(
                skill_id="explore_for",
                instruction="Initial forward exploration toward visible horizon.",
                interaction_type="approach",
                target_point_yx=(460, 500),
                goal_image=first_frame,
                max_ticks=SUBTASK_CATALOG["explore_for"].default_budget_ticks,
                metadata={"target_label": "horizon", "steve1_prompt": SUBTASK_CATALOG["explore_for"].fallback_text_prompt},
            )
        )
    container = None
    stream = None
    if not args.no_video:
        h, w = first_frame.shape[:2]
        container = av.open(str(video_path), mode="w")
        stream = container.add_stream("libx264", rate=int(target_hz))
        stream.width = w
        stream.height = h
        stream.pix_fmt = "yuv420p"

    memory = StructuredMemory(
        max_records=int(s2_cfg.get("max_records", 8)),
        max_landmarks=int(s2_cfg.get("max_landmarks", 6)),
    )
    start_pos = env.position_xyz()
    memory.update_working_state(
        goal=args.goal,
        active_subtask="explore_for",
        active_target="",
        inventory_summary=env.inventory_summary(),
        position_xyz=start_pos,
    )

    detector = StateDetector(
        DetectorConfig(
            vis_low_threshold=float(det_cfg_raw.get("vis_low_threshold", 0.15)),
            vis_low_ticks=int(det_cfg_raw.get("vis_low_ticks", 50)),
            vis_drop_delta=float(det_cfg_raw.get("vis_drop_delta", 0.45)),
            vis_drop_sustain_ticks=int(det_cfg_raw.get("vis_drop_sustain_ticks", 12)),
            val_drop_delta=float(det_cfg_raw.get("val_drop_delta", 0.45)),
            val_drop_sustain_ticks=int(det_cfg_raw.get("val_drop_sustain_ticks", 30)),
            stall_window_ticks=int(det_cfg_raw.get("stall_window_ticks", 40)),
            stall_min_disp_m=float(det_cfg_raw.get("stall_min_disp_m", 0.35)),
            stall_inv_suppress_ticks=int(det_cfg_raw.get("stall_inv_suppress_ticks", 40)),
            hazard_health_drop=float(det_cfg_raw.get("hazard_health_drop", 1.0)),
            hazard_water_ticks=int(det_cfg_raw.get("hazard_water_ticks", 30)),
            cooldown_ticks=int(det_cfg_raw.get("cooldown_ticks", 40)),
            min_ticks_before_failure=int(det_cfg_raw.get("min_ticks_before_failure", 40)),
            min_inv_gain_for_handoff=int(det_cfg_raw.get("min_inv_gain_for_handoff", 1)),
        )
    )
    detector.reset_subtask(
        tick=0,
        subtask_id="explore_for",
        budget_ticks=SUBTASK_CATALOG["explore_for"].default_budget_ticks,
        initial_inventory=env.inventory_counts(),
        has_target_mask=False,
        subtask_spec=SUBTASK_CATALOG["explore_for"],
    )

    s3_history_frames = (
        int(s2_cfg.get("s3_history_frames", 0))
        if args.s3_history_frames is None
        else max(0, int(args.s3_history_frames))
    )
    s3_history_interval = (
        int(s2_cfg.get("s3_history_interval_ticks", 60))
        if args.s3_history_interval is None
        else max(10, int(args.s3_history_interval))
    )
    bridge = HarnessBridge(memory=memory, s3_history_interval_ticks=s3_history_interval)
    bridge.events.append({
        "tick": 0,
        "type": "meta",
        "backend": backend_name,
        "goal": args.goal,
        "s2_model": s2_cfg["model"],
        "obs_size": list(obs_size),
    })

    def _format_proprio(pose: CameraPose | None, disp_m: float) -> str:
        parts: list[str] = []
        if hasattr(env, "held_item"):
            parts.append(f"held={env.held_item()}")
        if pose is not None:
            pitch_desc = "looking up" if pose.pitch < -25 else ("looking down" if pose.pitch > 25 else "level")
            parts.append(f"pitch={pose.pitch:+.0f}deg ({pitch_desc}), yaw={pose.yaw:+.0f}deg, y={pose.y:.1f}")
        parts.append(f"disp_subtask={disp_m:.1f}m")
        if hasattr(env, "hazard_telemetry"):
            hp, in_water, air = env.hazard_telemetry()
            if hp is not None:
                parts.append(f"hp={hp:.1f}/20")
            parts.append(f"water={'yes' if in_water else 'no'}")
            if air is not None and (in_water or air < 300):
                parts.append(f"air={air:.0f}")
        return ", ".join(parts)

    def _format_craftable() -> str:
        if not crafting_memory:
            return ""
        if hasattr(env, "format_available_tools"):
            return env.format_available_tools()
        cmds = env.list_available_tools()
        return ", ".join(cmds) if cmds else "(none)"

    first_pose = env.camera_pose()
    bridge.update_snapshot(
        0,
        first_frame,
        env.inventory_summary(),
        pose=first_pose,
        craftable_text=_format_craftable(),
        proprioception_text=_format_proprio(first_pose, 0.0),
    )

    poll_interval = float(args.poll_interval if args.poll_interval is not None else s2_cfg.get("poll_interval_sec", 5.0))
    s3_worker: threading.Thread | None = None
    if er_rest and er_brain is not None:
        worker = threading.Thread(
            target=er_worker_loop,
            args=(bridge, er_brain, args.goal, poll_interval, s3_history_frames),
            daemon=True,
        )
        worker.start()
        init_gen = bridge.request_replan(0, "init")
    elif three_layer and local_s2 is not None and s3 is not None:
        bridge.set_directive(args.goal, "")
        local_poll = float(local_s2_cfg.get("poll_interval_sec", 10.0))
        worker = threading.Thread(
            target=local_s2_worker_loop,
            args=(bridge, local_s2, args.goal, local_poll),
            daemon=True,
        )
        s3_worker = threading.Thread(
            target=s3_worker_loop,
            args=(bridge, s3, args.goal, poll_interval, s3_history_frames),
            daemon=True,
        )
        worker.start()
        s3_worker.start()
        bridge.request_s3_replan(0, "init")
        init_gen = bridge.request_replan(0, "init")
    else:
        assert s2 is not None
        worker = threading.Thread(
            target=s2_worker_loop,
            args=(bridge, s2, args.goal, poll_interval, rich_s2),
            daemon=True,
        )
        worker.start()
        init_gen = bridge.request_replan(0, "init")

    last_s3_inv_counts = env.inventory_counts()
    last_s3_craftable_cmds: set[str] = set(env.list_available_tools()) if crafting_memory else set()
    last_s3_inv_trigger_tick = -1000
    last_s3_tool_tick = -1000
    raw_wake_last_ticks: dict[str, int] = {}
    stall_reflex = StallUnstickReflex()
    zero_gain_dig_down = 0
    pending_reflex_queue: list[str] = []
    excavation_items = ("dirt", "cobblestone", "stone", "coal", "iron_ore", "raw_iron", "gravel", "sand")
    s3_milestone_items = (
        "oak_log", "birch_log", "spruce_log", "jungle_log", "acacia_log", "dark_oak_log",
        "oak_planks", "birch_planks", "spruce_planks", "stick",
        "crafting_table", "furnace", "cobblestone", "coal", "iron_ore", "raw_iron", "iron_ingot",
        "wooden_pickaxe", "wooden_sword", "wooden_axe", "wooden_shovel",
        "stone_pickaxe", "stone_sword", "stone_axe", "stone_shovel",
        "iron_pickaxe", "iron_sword",
        "mutton", "cooked_mutton", "white_wool", "wool", "beef", "porkchop", "leather",
    )

    active_subtask_id = "explore_for"
    active_target_label = ""
    active_interaction = "none"
    subtask_start_tick = 0
    subtask_start_inv = env.inventory_counts()
    last_handoff_reason = "init"

    tick_dts: list[float] = []
    stage_video_ms: list[float] = []
    stage_s1_ms: list[float] = []
    stage_sim_ms: list[float] = []
    stage_harness_ms: list[float] = []
    cam_pitch_abs: list[float] = []
    cam_yaw_abs: list[float] = []
    cam_whips_ge20 = 0
    paused_ticks = 0
    scan_ticks = 0
    ego_ticks = 0
    reflex_ticks = 0
    reflex_count = 0
    use_ticks = 0
    attack_ticks = 0
    reproject_hits = 0
    reproject_misses = 0
    waiting_for_handoff_replan = should_pause_on_trigger("init", pause_on_replan, soft_replan_no_pause)
    waiting_gen = init_gen if waiting_for_handoff_replan else 0
    replan_wait_start_tick = 0
    s3_plan_queue: list[StrategicStep] = []
    s3_inv_watches: list[tuple[str, int]] = []
    s3_active_step_mode: str = ""
    s3_step_end_tick: int = -1
    er_motion_end_tick: int = -1
    waiting_for_s3_after_motion: bool = False
    s3_motion_wait_start_tick: int = 0
    consecutive_pose_stalls: int = 0
    goal_completed = False
    subtask_switches = 0
    tool_calls = 0
    handoff_counts: dict[str, int] = {}
    vis_samples: list[float] = []
    val_samples: list[float] = []
    pointing_calls = 0
    peak_smi_mb = get_nvidia_smi_mem_mb() or 0
    last_pos = start_pos
    total_path_m = 0.0

    try:
        for tick in range(args.ticks):
            t0 = time.perf_counter()

            frame = env.current_frame()
            t_vid0 = time.perf_counter()
            if stream is not None and container is not None:
                av_frame = av.VideoFrame.from_ndarray(frame, format="rgb24")
                for packet in stream.encode(av_frame):
                    container.mux(packet)
            t_vid1 = time.perf_counter()
            stage_video_ms.append((t_vid1 - t_vid0) * 1e3)

            cur_inv_counts = env.inventory_counts()
            cur_inv_summary = env.inventory_summary()
            cur_pose = env.camera_pose()
            cur_pos = (cur_pose.x, cur_pose.y, cur_pose.z) if cur_pose is not None else env.position_xyz()
            if cur_pos is not None and last_pos is not None:
                step_d = float(np.hypot(cur_pos[0] - last_pos[0], cur_pos[2] - last_pos[2]))
                if step_d < 5.0:  # ignore teleports
                    total_path_m += step_d
            if cur_pos is not None:
                last_pos = cur_pos

            # Service synchronous native-tool RPCs on the main sim thread (shared by M6h 3-layer & M7a er_rest)
            if three_layer or er_rest:
                tool_req = bridge.poll_tool_request()
                if tool_req is not None:
                    req_cmds, req_done, req_box = tool_req
                    req_results: list[dict[str, Any]] = []
                    for cmd in req_cmds:
                        if args.no_tools:
                            ok, msg = False, "tools disabled"
                        else:
                            ok, msg = env.execute_tool(cmd)
                            tool_calls += 1
                        cur_inv_counts = env.inventory_counts()
                        cur_inv_summary = env.inventory_summary()
                        req_results.append({"cmd": cmd, "ok": ok, "msg": msg})
                        with bridge.lock:
                            if crafting_memory:
                                memory.add_tool_result(tick, cmd, ok, msg)
                            memory.plan_state.record_tool_outcome(cmd, ok, msg)
                            memory.plan_state.update_milestones_from_inventory(cur_inv_counts)
                            bridge.events.append({"tick": tick, "type": "tool", "cmd": cmd, "ok": ok, "msg": msg, "native": True})
                        print(f"[native-tool @ tick {tick}] {cmd} -> ok={ok}: {msg}", flush=True)
                    held_now = env.held_item() if hasattr(env, "held_item") else "unknown"
                    req_box.update({"results": req_results, "inventory": cur_inv_summary, "held": held_now})
                    req_done.set()

            # Path A (M7a): Gemini Robotics-ER 2 unified REST brain
            if er_rest:
                if s3_inv_watches:
                    matched_watch = check_s3_wake_on_inv(s3_inv_watches, cur_inv_counts)
                    if matched_watch is not None:
                        s3_inv_watches = []
                        bridge.update_snapshot(
                            tick,
                            frame,
                            cur_inv_summary,
                            pose=cur_pose,
                            craftable_text="",
                            proprioception_text=_format_proprio(cur_pose, detector.current_displacement()),
                        )
                        bridge.request_replan(tick, f"wake_on_inv:{matched_watch}")
                        print(f"[er-watch @ tick {tick}] reached {matched_watch} -> waking ER 2", flush=True)

                if er_motion_end_tick >= 0 and tick >= er_motion_end_tick:
                    er_motion_end_tick = -1
                    with bridge.lock:
                        if memory.last_chunk_report is not None:
                            memory.last_chunk_report.steps_completed = 1
                            memory.last_chunk_report.end_tick = tick
                            memory.last_chunk_report.end_pose = cur_pose
                            memory.last_chunk_report.end_inv = dict(cur_inv_counts)
                            memory.last_chunk_report.end_reason = "motion_chunk_done"
                    waiting_for_s3_after_motion = True
                    s3_motion_wait_start_tick = tick
                    bridge.update_snapshot(
                        tick,
                        frame,
                        cur_inv_summary,
                        pose=cur_pose,
                        craftable_text="",
                        proprioception_text=_format_proprio(cur_pose, detector.current_displacement()),
                    )
                    bridge.request_replan(tick, "motion_chunk_done")
                    print(f"[er-motion @ tick {tick}] motion complete -> holding still & waking ER 2", flush=True)

                er_item = bridge.consume_er_decision()
                if er_item is not None:
                    er_dec, fb_fid, fb_frame, fb_pose, er_gen = er_item
                    if waiting_for_handoff_replan and er_gen < waiting_gen:
                        with bridge.lock:
                            bridge.events.append({
                                "tick": tick,
                                "type": "stale_decision_dropped",
                                "dec_gen": er_gen,
                                "waiting_gen": waiting_gen,
                            })
                        er_item = None
                    elif er_gen >= waiting_gen:
                        waiting_for_handoff_replan = False

                if er_item is not None:
                    er_dec, fb_fid, fb_frame, fb_pose, er_gen = er_item
                    waiting_for_s3_after_motion = False
                    s3_inv_watches = [
                        (w.item, int(w.count))
                        for w in (er_dec.wake_on_inv or [])
                        if getattr(w, "item", "") and int(getattr(w, "count", 0) or 0) > 0
                    ]

                    # Close out previous subtask record
                    inv_delta = {
                        k: cur_inv_counts.get(k, 0) - subtask_start_inv.get(k, 0)
                        for k in set(cur_inv_counts) | set(subtask_start_inv)
                        if cur_inv_counts.get(k, 0) != subtask_start_inv.get(k, 0)
                    }
                    if tick > subtask_start_tick:
                        sub_disp = detector.current_displacement()
                        rec = SubtaskRecord(
                            tick_start=subtask_start_tick,
                            tick_end=tick,
                            subtask_id=active_subtask_id,
                            target_label=active_target_label,
                            interaction_type=active_interaction,
                            outcome="succeeded" if any(v > 0 for v in inv_delta.values()) else "interrupted",
                            handoff_reason=last_handoff_reason,
                            inv_delta=inv_delta,
                            displacement_m=sub_disp,
                        )
                        with bridge.lock:
                            memory.add_record(rec)
                            memory.plan_state.record_subtask_outcome(rec, pos_xyz=cur_pos, target_hint=active_target_label)
                            memory.plan_state.update_milestones_from_inventory(cur_inv_counts)

                    if er_dec.kind == "finish_goal":
                        goal_completed = True
                        with bridge.lock:
                            bridge.events.append({
                                "tick": tick,
                                "type": "goal_complete",
                                "observation": er_dec.observation,
                                "inventory": cur_inv_summary,
                            })
                        print(
                            f"[er-rest @ tick {tick}] GOAL COMPLETE: {er_dec.observation} | inv={cur_inv_summary}",
                            flush=True,
                        )
                        break

                    if er_dec.kind == "run_motion":
                        motion_goal = GoalSpec(
                            skill_id="explore_for",
                            instruction=f"Motion: {er_dec.motion_command}",
                            interaction_type="approach",
                            target_point_yx=None,
                            goal_image=frame,
                            max_ticks=er_dec.max_ticks,
                            metadata={"target_label": er_dec.motion_command, "motion": er_dec.motion_command},
                        )
                        agent.set_goal(motion_goal)
                        subtask_switches += 1
                        active_subtask_id = "explore_for"
                        active_target_label = er_dec.motion_command
                        active_interaction = "approach"
                        subtask_start_tick = tick
                        subtask_start_inv = dict(cur_inv_counts)
                        er_motion_end_tick = tick + er_dec.max_ticks
                        detector.reset_subtask(
                            tick=tick,
                            subtask_id="explore_for",
                            budget_ticks=er_dec.max_ticks + 20,
                            initial_inventory=subtask_start_inv,
                            has_target_mask=False,
                            subtask_spec=get_subtask("explore_for"),
                            target_label=er_dec.motion_command,
                            target_hint="",
                        )
                        with bridge.lock:
                            bridge.subtask_start_tick = tick
                            memory.plan_state.set_phase(f"motion:{er_dec.motion_command}", "")
                            memory.last_chunk_report = ChunkExecutionReport(
                                start_tick=tick,
                                steps_planned=[f"motion:{er_dec.motion_command}({er_dec.max_ticks}t)"],
                                steps_completed=0,
                                end_tick=tick,
                                end_reason="in_progress",
                                start_pose=cur_pose,
                                end_pose=cur_pose,
                                start_inv=dict(cur_inv_counts),
                                end_inv=dict(cur_inv_counts),
                            )
                            bridge.events.append({
                                "tick": tick,
                                "type": "switch",
                                "subtask": "explore_for",
                                "interaction": "motion",
                                "target": er_dec.motion_command,
                                "pt": None,
                                "box": None,
                                "mask_pct": 0.0,
                                "reproj_3d": False,
                                "s1_active": getattr(agent, "active_backend", backend_name),
                            })
                        print(
                            f"[er-switch @ tick {tick}] run_motion={er_dec.motion_command!r} ({er_dec.max_ticks}t)",
                            flush=True,
                        )
                    else:
                        # ground_target -> resolve exact tagged frame_id from ring buffer + guarded 3D re-projection
                        er_motion_end_tick = -1
                        pointing_calls += 1
                        ring_entry = bridge.lookup_frame(er_dec.frame_id)
                        frame_id_fallback = ring_entry is None
                        if ring_entry is not None:
                            src_tick, dec_frame, dec_pose = ring_entry
                        else:
                            src_tick, dec_frame, dec_pose = tick, fb_frame, fb_pose

                        eff_goal_frame = dec_frame
                        eff_pt = tuple(er_dec.point_yx) if er_dec.point_yx else None
                        eff_box = None
                        reproj_used = False
                        reproj_status = "disabled"
                        if reproject_3d:
                            eff_goal_frame, eff_pt, eff_box, reproj_used, reproj_status = maybe_reproject_target(
                                dec_frame=dec_frame,
                                live_frame=frame,
                                eff_pt=eff_pt,
                                eff_box=None,
                                dec_pose=dec_pose,
                                cur_pose=cur_pose,
                                width=int(render_size[0]),
                                height=int(render_size[1]),
                                range_m=4.0,
                            )
                            if reproj_status == "hit":
                                reproject_hits += 1
                            elif reproj_status == "miss":
                                reproject_misses += 1

                        sub_id = ER_ACTION_TO_SUBTASK.get(er_dec.action, "acquire_resource")
                        spec = get_subtask(sub_id)
                        goal_spec = GoalSpec(
                            skill_id=spec.subtask_id,
                            instruction=er_dec.observation or f"{er_dec.action} {er_dec.label}",
                            interaction_type=er_dec.action,
                            target_point_yx=eff_pt,
                            target_bbox_yxyx=eff_box,
                            goal_image=eff_goal_frame,
                            max_ticks=er_dec.max_ticks,
                            metadata={
                                "target_label": er_dec.label,
                                "frame_id": er_dec.frame_id,
                                "src_tick": src_tick,
                            },
                        )
                        agent.set_goal(goal_spec)
                        subtask_switches += 1
                        active_subtask_id = spec.subtask_id
                        active_target_label = er_dec.label
                        active_interaction = er_dec.action
                        subtask_start_tick = tick
                        subtask_start_inv = dict(cur_inv_counts)
                        has_mask = bool(getattr(agent, "has_target_mask", False))
                        detector.reset_subtask(
                            tick=tick,
                            subtask_id=active_subtask_id,
                            budget_ticks=er_dec.max_ticks,
                            initial_inventory=subtask_start_inv,
                            has_target_mask=has_mask,
                            subtask_spec=spec,
                            target_label=active_target_label,
                            target_hint=active_target_label,
                        )
                        mask_pct = round(float(getattr(agent, "last_mask_area_frac", 0.0)) * 100.0, 1)
                        mask_rel, pip_rel = _save_goal_mask_artifacts(
                            tick,
                            eff_goal_frame,
                            getattr(agent, "last_goal_mask", None),
                            eff_pt,
                        )
                        with bridge.lock:
                            bridge.subtask_start_tick = tick
                            memory.plan_state.set_phase(f"{er_dec.action}:{er_dec.label}", er_dec.label)
                            memory.last_chunk_report = ChunkExecutionReport(
                                start_tick=tick,
                                steps_planned=[f"ground:{er_dec.action}:{er_dec.label}({er_dec.max_ticks}t)"],
                                steps_completed=0,
                                end_tick=tick,
                                end_reason="in_progress",
                                start_pose=cur_pose,
                                end_pose=cur_pose,
                                start_inv=dict(cur_inv_counts),
                                end_inv=dict(cur_inv_counts),
                            )
                            memory.update_working_state(
                                active_subtask=active_subtask_id,
                                active_target=active_target_label,
                                inventory_summary=cur_inv_summary,
                                position_xyz=cur_pos,
                            )
                            if er_dec.label and eff_pt is not None:
                                lm_pos = cur_pos
                                if cur_pose is not None:
                                    lm_pos = estimate_target_world_xyz(
                                        cur_pose,
                                        eff_pt,
                                        range_m=4.0,
                                        width=int(render_size[0]),
                                        height=int(render_size[1]),
                                    )
                                memory.add_landmark(
                                    LandmarkSnapshot(
                                        tick=tick,
                                        label=er_dec.label,
                                        position_xyz=lm_pos,
                                        note=(er_dec.observation or "")[:80],
                                        image_thumb=make_landmark_thumb(eff_goal_frame),
                                    )
                                )
                            bridge.events.append({
                                "tick": tick,
                                "type": "switch",
                                "subtask": active_subtask_id,
                                "interaction": active_interaction,
                                "target": active_target_label,
                                "frame_id": er_dec.frame_id,
                                "frame_age_ticks": max(0, tick - src_tick),
                                "frame_id_fallback": frame_id_fallback,
                                "pt": list(eff_pt) if eff_pt else None,
                                "box": None,
                                "mask_pct": mask_pct,
                                "mask_path": mask_rel,
                                "goal_pip_path": pip_rel,
                                "reproj_3d": reproj_used,
                                "reproj_status": reproj_status,
                                "s1_active": getattr(agent, "active_backend", backend_name),
                            })
                        print(
                            f"[er-switch @ tick {tick}] ground_target={active_subtask_id} "
                            f"(s1={getattr(agent, 'active_backend', backend_name)}, fid={er_dec.frame_id}, "
                            f"age={max(0, tick - src_tick)}t, target={active_target_label!r}, pt={eff_pt}, "
                            f"mask={mask_pct}%, reproj={reproj_status})",
                            flush=True,
                        )

            # Consume any new System 3 strategic decision (non-blocking, 3-layer mode only)
            if three_layer:

                # S3-declared inventory wake monitors (replaces hardcoded Minecraft milestone/craftable heuristics)
                if s3_inv_watches:
                    matched_watch = check_s3_wake_on_inv(s3_inv_watches, cur_inv_counts)
                    if matched_watch is not None:
                        s3_inv_watches = []
                        bridge.update_snapshot(
                            tick,
                            frame,
                            cur_inv_summary,
                            pose=cur_pose,
                            craftable_text="",
                            proprioception_text=_format_proprio(cur_pose, detector.current_displacement()),
                        )
                        bridge.request_s3_replan(tick, f"wake_on_inv:{matched_watch}")
                        print(f"[s3-watch @ tick {tick}] reached {matched_watch} -> waking S3", flush=True)

                s3_dec = bridge.consume_s3_decision()
                if s3_dec is not None:
                    waiting_for_s3_after_motion = False
                    s3_inv_watches = [
                        (w.item, int(w.count))
                        for w in (getattr(s3_dec, "wake_on_inv", None) or [])
                        if getattr(w, "item", "") and int(getattr(w, "count", 0) or 0) > 0
                    ]
                    prev_dir, prev_hint = bridge.get_directive()
                    new_steps = resolve_plan_steps(s3_dec)
                    first_ground = next((st for st in new_steps if st.mode == "grounding"), None)
                    primary_dir = (
                        first_ground.command
                        if first_ground is not None
                        else (new_steps[0].command if new_steps else str(getattr(s3_dec, "tactical_directive", "") or ""))
                    )
                    primary_hint = (
                        first_ground.target_hint
                        if first_ground is not None
                        else str(getattr(s3_dec, "target_hint", "") or "")
                    )
                    bridge.set_directive(primary_dir, primary_hint)
                    bridge.reset_s2_grounding_misses()
                    with bridge.lock:
                        memory.plan_state.set_phase(primary_dir, primary_hint)
                        memory.plan_state.update_milestones_from_inventory(cur_inv_counts)
                    any_tool_ok = False
                    any_tool_failed = False
                    if s3_dec.fallback_commands and not args.no_tools:
                        if should_skip_duplicate_s3_tools(tick, last_s3_tool_tick, cooldown_ticks=20):
                            with bridge.lock:
                                bridge.events.append({
                                    "tick": tick,
                                    "type": "s3_duplicate_tools_skipped",
                                    "cmds": list(s3_dec.fallback_commands),
                                    "last_s3_tool_tick": last_s3_tool_tick,
                                })
                            print(
                                f"[s3-tool @ tick {tick}] skipped duplicate batch within 20t of tick {last_s3_tool_tick}",
                                flush=True,
                            )
                        else:
                            for cmd in s3_dec.fallback_commands:
                                ok, msg = env.execute_tool(cmd)
                                tool_calls += 1
                                if ok:
                                    any_tool_ok = True
                                else:
                                    any_tool_failed = True
                                cur_inv_counts = env.inventory_counts()
                                cur_inv_summary = env.inventory_summary()
                                with bridge.lock:
                                    if crafting_memory:
                                        memory.add_tool_result(tick, cmd, ok, msg)
                                    memory.plan_state.record_tool_outcome(cmd, ok, msg)
                                    memory.plan_state.update_milestones_from_inventory(cur_inv_counts)
                                    bridge.events.append({"tick": tick, "type": "tool", "cmd": cmd, "ok": ok, "msg": msg})
                                print(f"[s3-tool @ tick {tick}] {cmd} -> ok={ok}: {msg}", flush=True)
                            last_s3_tool_tick = tick
                            last_s3_inv_counts = dict(cur_inv_counts)
                            last_s3_inv_trigger_tick = tick
                    if any_tool_failed:
                        bridge.update_snapshot(
                            tick,
                            frame,
                            cur_inv_summary,
                            pose=cur_pose,
                            craftable_text="",
                            proprioception_text=_format_proprio(cur_pose, detector.current_displacement()),
                        )
                        bridge.request_s3_replan(tick, "tool_failed")
                        print(f"[s3-tool @ tick {tick}] tool batch had failure -> waking S3 (tool_failed)", flush=True)
                    elif s3_dec.goal_complete:
                        goal_completed = True
                        with bridge.lock:
                            bridge.events.append({
                                "tick": tick,
                                "type": "goal_complete",
                                "observation": s3_dec.observation,
                                "inventory": cur_inv_summary,
                            })
                        print(
                            f"[s3 @ tick {tick}] GOAL COMPLETE: {s3_dec.observation} | inv={cur_inv_summary}",
                            flush=True,
                        )
                        break
                    # Receding-horizon high-level action chunking: replace any unfinished steps
                    # from the previous chunk with the fresh 1-3 step CraftJarvis sequence.
                    with bridge.lock:
                        memory.last_chunk_report = ChunkExecutionReport(
                            start_tick=tick,
                            steps_planned=[f"{st.mode}:{st.command}({st.ticks}t)" for st in new_steps],
                            steps_completed=0,
                            end_tick=tick,
                            end_reason="in_progress",
                            start_pose=cur_pose,
                            end_pose=cur_pose,
                            start_inv=dict(cur_inv_counts),
                            end_inv=dict(cur_inv_counts),
                        )
                    if any_tool_ok and (
                        not new_steps
                        or all("craft" in (st.command or "").lower() for st in new_steps)
                    ):
                        # S3 finished a craft+equip batch without a valid next motor step; wake S3 immediately
                        bridge.update_snapshot(
                            tick,
                            frame,
                            cur_inv_summary,
                            pose=cur_pose,
                            craftable_text=_format_craftable(),
                            proprioception_text=_format_proprio(cur_pose, detector.current_displacement()),
                        )
                        bridge.request_s3_replan(tick, "post_craft_transition")

                    s3_plan_queue = list(new_steps)
                    s3_active_step_mode = ""
                    s3_step_end_tick = -1

                    if s3_plan_queue:
                        step0 = s3_plan_queue.pop(0)
                        if step0.mode == "motion" and backend_name in ("dual_s1", "motion_policy"):
                            motion_goal = GoalSpec(
                                skill_id="explore_for",
                                instruction=f"Motion: {step0.command}",
                                interaction_type="approach",
                                target_point_yx=None,
                                goal_image=frame,
                                max_ticks=step0.ticks,
                                metadata={"target_label": step0.command, "motion": step0.command},
                            )
                            agent.set_goal(motion_goal)
                            subtask_switches += 1
                            active_subtask_id = "explore_for"
                            active_target_label = step0.command
                            active_interaction = "approach"
                            subtask_start_tick = tick
                            subtask_start_inv = dict(cur_inv_counts)
                            s3_active_step_mode = "motion"
                            s3_step_end_tick = tick + step0.ticks
                            detector.reset_subtask(
                                tick=tick,
                                subtask_id="explore_for",
                                budget_ticks=step0.ticks + 20,
                                initial_inventory=subtask_start_inv,
                                has_target_mask=False,
                                subtask_spec=get_subtask("explore_for"),
                                target_label=step0.command,
                                target_hint=primary_hint,
                            )
                            with bridge.lock:
                                bridge.subtask_start_tick = tick
                                bridge.events.append({
                                    "tick": tick,
                                    "type": "switch",
                                    "subtask": "explore_for",
                                    "interaction": "motion",
                                    "target": step0.command,
                                    "pt": None,
                                    "box": None,
                                    "mask_pct": 0.0,
                                    "reproj_3d": False,
                                    "s1_active": getattr(agent, "active_backend", backend_name),
                                    "s3_chunk_remaining": len(s3_plan_queue),
                                })
                            print(
                                f"[s3-chunk @ tick {tick}] start motion={step0.command!r} ({step0.ticks}t) | queued={len(s3_plan_queue)}",
                                flush=True,
                            )
                        else:
                            # Grounding step -> update directive for OpenHA S2 and wake if changed/tool-triggered
                            step_hint = step0.target_hint or primary_hint
                            bridge.set_directive(step0.command, step_hint)
                            s3_active_step_mode = "grounding"
                            s3_step_end_tick = tick + step0.ticks
                            if should_wake_s2_on_s3(
                                prev_dir,
                                prev_hint,
                                step0.command,
                                step_hint,
                                any_tool_ok=any_tool_ok,
                            ) or bool(s3_plan_queue):
                                bridge.update_snapshot(
                                    tick,
                                    frame,
                                    cur_inv_summary,
                                    pose=cur_pose,
                                    craftable_text=_format_craftable(),
                                    proprioception_text=_format_proprio(cur_pose, detector.current_displacement()),
                                )
                                s3_gen = bridge.request_replan(tick, "s3_directive_update")
                                if should_pause_on_trigger("s3_directive_update", pause_on_replan, soft_replan_no_pause):
                                    waiting_for_handoff_replan = True
                                    waiting_gen = s3_gen
                                    replan_wait_start_tick = tick

            # Advance S3 high-level action chunk when the current step's tick budget completes
            if three_layer and s3_step_end_tick >= 0 and tick >= s3_step_end_tick:
                finished_mode = s3_active_step_mode
                s3_active_step_mode = ""
                s3_step_end_tick = -1
                with bridge.lock:
                    if memory.last_chunk_report is not None:
                        memory.last_chunk_report.steps_completed += 1
                        memory.last_chunk_report.end_tick = tick
                        memory.last_chunk_report.end_pose = cur_pose
                        memory.last_chunk_report.end_inv = dict(cur_inv_counts)
                if s3_plan_queue:
                    nxt = s3_plan_queue.pop(0)
                    if nxt.mode == "motion" and backend_name in ("dual_s1", "motion_policy"):
                        motion_goal = GoalSpec(
                            skill_id="explore_for",
                            instruction=f"Motion: {nxt.command}",
                            interaction_type="approach",
                            target_point_yx=None,
                            goal_image=frame,
                            max_ticks=nxt.ticks,
                            metadata={"target_label": nxt.command, "motion": nxt.command},
                        )
                        agent.set_goal(motion_goal)
                        subtask_switches += 1
                        active_subtask_id = "explore_for"
                        active_target_label = nxt.command
                        active_interaction = "approach"
                        subtask_start_tick = tick
                        subtask_start_inv = dict(cur_inv_counts)
                        s3_active_step_mode = "motion"
                        s3_step_end_tick = tick + nxt.ticks
                        detector.reset_subtask(
                            tick=tick,
                            subtask_id="explore_for",
                            budget_ticks=nxt.ticks + 20,
                            initial_inventory=subtask_start_inv,
                            has_target_mask=False,
                            subtask_spec=get_subtask("explore_for"),
                            target_label=nxt.command,
                            target_hint=nxt.target_hint,
                        )
                        with bridge.lock:
                            bridge.subtask_start_tick = tick
                            bridge.events.append({
                                "tick": tick,
                                "type": "switch",
                                "subtask": "explore_for",
                                "interaction": "motion",
                                "target": nxt.command,
                                "pt": None,
                                "box": None,
                                "mask_pct": 0.0,
                                "reproj_3d": False,
                                "s1_active": getattr(agent, "active_backend", backend_name),
                                "s3_chunk_remaining": len(s3_plan_queue),
                            })
                        print(
                            f"[s3-chunk @ tick {tick}] advance -> motion={nxt.command!r} ({nxt.ticks}t) | queued={len(s3_plan_queue)}",
                            flush=True,
                        )
                    else:
                        bridge.set_directive(nxt.command, nxt.target_hint)
                        s3_active_step_mode = "grounding"
                        s3_step_end_tick = tick + nxt.ticks
                        bridge.update_snapshot(
                            tick,
                            frame,
                            cur_inv_summary,
                            pose=cur_pose,
                            craftable_text=_format_craftable(),
                            proprioception_text=_format_proprio(cur_pose, detector.current_displacement()),
                        )
                        bridge.request_replan(tick, "s3_chunk_grounding")
                        print(
                            f"[s3-chunk @ tick {tick}] advance -> grounding={nxt.command!r} hint={nxt.target_hint!r} ({nxt.ticks}t) | queued={len(s3_plan_queue)}",
                            flush=True,
                        )
                elif finished_mode == "motion":
                    # Motion-only chunk finished (no trailing grounding step in plan_steps):
                    # hold still (no-op) and wake S3 to re-observe so Motion_policy never overshoots during S3 latency.
                    with bridge.lock:
                        if memory.last_chunk_report is not None:
                            memory.last_chunk_report.end_reason = "motion_chunk_done"
                    waiting_for_s3_after_motion = True
                    s3_motion_wait_start_tick = tick
                    bridge.update_snapshot(
                        tick,
                        frame,
                        cur_inv_summary,
                        pose=cur_pose,
                        craftable_text=_format_craftable(),
                        proprioception_text=_format_proprio(cur_pose, detector.current_displacement()),
                    )
                    bridge.request_s3_replan(tick, "motion_chunk_done")
                    print(f"[s3-chunk @ tick {tick}] motion-only chunk complete -> holding still & waking S3", flush=True)

            # Consume any new System 2 decision (non-blocking; suppressed during active S3 motion step)
            dec_item = bridge.consume_decision()
            if dec_item is not None and s3_active_step_mode == "motion" and tick < s3_step_end_tick:
                dec_item = None
            if dec_item is not None:
                dec, dec_frame, dec_pose, dec_gen = dec_item
                if waiting_for_handoff_replan and dec_gen < waiting_gen:
                    with bridge.lock:
                        bridge.events.append({
                            "tick": tick,
                            "type": "stale_decision_dropped",
                            "dec_gen": dec_gen,
                            "waiting_gen": waiting_gen,
                        })
                    dec_item = None
                elif dec_gen >= waiting_gen:
                    waiting_for_handoff_replan = False

            if dec_item is not None:
                dec, dec_frame, dec_pose, dec_gen = dec_item
                if dec.target_point_yx is not None or dec.target_bbox_yxyx is not None:
                    pointing_calls += 1

                if dec.fallback_command and not args.no_tools:
                    ok, msg = env.execute_tool(dec.fallback_command)
                    tool_calls += 1
                    cur_inv_counts = env.inventory_counts()
                    cur_inv_summary = env.inventory_summary()
                    with bridge.lock:
                        if crafting_memory:
                            memory.add_tool_result(tick, dec.fallback_command, ok, msg)
                        memory.plan_state.record_tool_outcome(dec.fallback_command, ok, msg)
                        memory.plan_state.update_milestones_from_inventory(cur_inv_counts)
                        bridge.events.append({"tick": tick, "type": "tool", "cmd": dec.fallback_command, "ok": ok, "msg": msg})
                    print(f"[tool @ tick {tick}] {dec.fallback_command} -> ok={ok}: {msg}", flush=True)

                # Close out ONLY the just-finished subtask with S2's visual verification (fixes double-attribution bug)
                inv_delta = {
                    k: cur_inv_counts.get(k, 0) - subtask_start_inv.get(k, 0)
                    for k in set(cur_inv_counts) | set(subtask_start_inv)
                    if cur_inv_counts.get(k, 0) != subtask_start_inv.get(k, 0)
                }
                if tick > subtask_start_tick:
                    sub_disp = detector.current_displacement()
                    if sub_disp > 1.5 or any(v > 0 for v in inv_delta.values()):
                        stall_reflex.reset()
                    rec = SubtaskRecord(
                        tick_start=subtask_start_tick,
                        tick_end=tick,
                        subtask_id=active_subtask_id,
                        target_label=active_target_label,
                        interaction_type=active_interaction,
                        outcome=dec.prev_outcome if dec.prev_outcome != "none" else "interrupted",
                        handoff_reason=last_handoff_reason,
                        inv_delta=inv_delta,
                        displacement_m=sub_disp,
                    )
                    _, cur_hint_for_plan = bridge.get_directive()
                    with bridge.lock:
                        memory.add_record(rec)
                        memory.plan_state.record_subtask_outcome(rec, pos_xyz=cur_pos, target_hint=cur_hint_for_plan)
                        memory.plan_state.update_milestones_from_inventory(cur_inv_counts)

                # Apply new GoalSpec to System 1 agent (optional 2D->3D ray re-projection onto live frame)
                spec = get_subtask(dec.subtask_id)
                eff_goal_frame = dec_frame
                eff_pt = tuple(dec.target_point_yx) if dec.target_point_yx else None
                eff_box = tuple(dec.target_bbox_yxyx) if dec.target_bbox_yxyx else None
                reproj_used = False

                if reproject_3d and not spec.is_ego_primitive:
                    eff_goal_frame, eff_pt, eff_box, reproj_used, reproj_status = maybe_reproject_target(
                        dec_frame=dec_frame,
                        live_frame=frame,
                        eff_pt=eff_pt,
                        eff_box=eff_box,
                        dec_pose=dec_pose,
                        cur_pose=cur_pose,
                        width=int(render_size[0]),
                        height=int(render_size[1]),
                        range_m=4.0,
                    )
                    if reproj_status == "hit":
                        reproject_hits += 1
                    elif reproj_status == "miss":
                        reproject_misses += 1

                if not spec.is_ego_primitive:
                    goal_spec = GoalSpec(
                        skill_id=spec.subtask_id,
                        instruction=dec.observation,
                        interaction_type=dec.interaction_type,
                        target_point_yx=eff_pt,
                        target_bbox_yxyx=eff_box,
                        goal_image=eff_goal_frame,
                        max_ticks=dec.max_ticks,
                        metadata={
                            "target_label": dec.target_label,
                            "motion": dec.observation,
                            "steve1_prompt": spec.fallback_text_prompt,
                        },
                    )
                    agent.set_goal(goal_spec)
                subtask_switches += 1

                active_subtask_id = spec.subtask_id
                active_target_label = dec.target_label
                active_interaction = dec.interaction_type
                subtask_start_tick = tick
                subtask_start_inv = dict(cur_inv_counts)

                has_mask = False if spec.is_ego_primitive else bool(getattr(agent, "has_target_mask", False))
                subtask_budget = spec.default_budget_ticks if spec.is_ego_primitive else (dec.max_ticks or spec.default_budget_ticks)
                _, cur_target_hint = bridge.get_directive()
                detector.reset_subtask(
                    tick=tick,
                    subtask_id=active_subtask_id,
                    budget_ticks=subtask_budget,
                    initial_inventory=subtask_start_inv,
                    has_target_mask=has_mask,
                    subtask_spec=spec,
                    target_label=active_target_label,
                    target_hint=cur_target_hint,
                )
                with bridge.lock:
                    bridge.subtask_start_tick = tick
                    memory.update_working_state(
                        active_subtask=active_subtask_id,
                        active_target=active_target_label,
                        inventory_summary=cur_inv_summary,
                        position_xyz=cur_pos,
                    )
                    if dec.target_label and (dec.target_point_yx or dec.target_bbox_yxyx):
                        lm_pos = cur_pos
                        if cur_pose is not None and eff_pt is not None:
                            lm_pos = estimate_target_world_xyz(
                                cur_pose,
                                eff_pt,
                                range_m=4.0,
                                width=int(render_size[0]),
                                height=int(render_size[1]),
                            )
                        memory.add_landmark(
                            LandmarkSnapshot(
                                tick=tick,
                                label=dec.target_label,
                                position_xyz=lm_pos,
                                note=dec.observation[:80],
                                image_thumb=make_landmark_thumb(eff_goal_frame),
                            )
                        )
                mask_pct = round(float(getattr(agent, "last_mask_area_frac", 0.0)) * 100.0, 1)
                with bridge.lock:
                    bridge.events.append({
                        "tick": tick,
                        "type": "switch",
                        "subtask": active_subtask_id,
                        "interaction": active_interaction,
                        "target": active_target_label,
                        "pt": list(eff_pt) if eff_pt else None,
                        "box": list(eff_box) if eff_box else None,
                        "mask_pct": mask_pct,
                        "reproj_3d": reproj_used,
                        "s1_active": getattr(agent, "active_backend", backend_name),
                    })
                print(
                    f"[switch @ tick {tick}] {active_subtask_id} (s1={getattr(agent, 'active_backend', backend_name)}, int={active_interaction}, target={active_target_label!r}, has_mask={has_mask}, mask_area={mask_pct}%, reproj3d={reproj_used})",
                    flush=True,
                )

            # System 1 forward pass + environment step via EnvAdapter
            t_s1_0 = time.perf_counter()
            active_spec = get_subtask(active_subtask_id)
            profile = "building" if backend_name in ("motion_policy", "dual_s1") else active_spec.action_mask_profile
            hold_for_s3_motion = waiting_for_s3_after_motion and (tick - s3_motion_wait_start_tick) < 90
            if waiting_for_s3_after_motion and not hold_for_s3_motion:
                waiting_for_s3_after_motion = False
            if (waiting_for_handoff_replan and pause_on_replan and (tick - replan_wait_start_tick) < 90) or hold_for_s3_motion:
                policy_ctx = PolicyContext()
                paused_ticks += 1
                t_s1_1 = time.perf_counter()
                t_sim0 = t_s1_1
                step_res = env.step_noop(agent=agent)
                t_sim1 = time.perf_counter()
            elif ego_primitives and active_spec.is_ego_primitive:
                policy_ctx = PolicyContext()
                ego_ticks += 1
                if active_target_label == "unstick":
                    reflex_ticks += 1
                t_s1_1 = time.perf_counter()
                t_sim0 = t_s1_1
                step_res = env.step_ego_primitive(
                    active_subtask_id,
                    mask_profile=profile,
                    mask_enabled=mask_enabled,
                    agent=agent,
                    elapsed_ticks=tick - subtask_start_tick,
                )
                t_sim1 = time.perf_counter()
            elif scan_explore and active_subtask_id == "explore_for":
                policy_ctx = PolicyContext()
                scan_ticks += 1
                t_s1_1 = time.perf_counter()
                t_sim0 = t_s1_1
                step_res = env.step_scan_explore(
                    tick - subtask_start_tick,
                    mask_profile=profile,
                    mask_enabled=mask_enabled,
                    agent=agent,
                )
                t_sim1 = time.perf_counter()
            else:
                action, policy_ctx = agent.act(env.current_obs())
                t_s1_1 = time.perf_counter()
                t_sim0 = t_s1_1
                step_res = env.step_agent_action(
                    action,
                    mask_profile=profile,
                    mask_enabled=mask_enabled,
                    max_cam_deg=max_cam_deg,
                    agent=agent,
                    cam_ema_alpha=cam_ema_alpha,
                )
                t_sim1 = time.perf_counter()

            stage_s1_ms.append((t_s1_1 - t_s1_0) * 1e3)
            stage_sim_ms.append((t_sim1 - t_sim0) * 1e3)
            if policy_ctx.visibility is not None:
                vis_samples.append(policy_ctx.visibility)
            if policy_ctx.value is not None:
                val_samples.append(policy_ctx.value)

            dp, dy = abs(step_res.camera_delta_deg[0]), abs(step_res.camera_delta_deg[1])
            cam_pitch_abs.append(dp)
            cam_yaw_abs.append(dy)
            if max(dp, dy) >= 20.0:
                cam_whips_ge20 += 1

            attack_active = step_res.attack_active
            if attack_active:
                attack_ticks += 1
            if step_res.use_active:
                use_ticks += 1
            terminated = step_res.terminated

            # Update snapshot for background S2 thread & log 4 Hz HUD state
            if tick % 5 == 0:
                with bridge.lock:
                    if memory.last_chunk_report is not None:
                        memory.last_chunk_report.end_tick = tick
                        memory.last_chunk_report.end_pose = cur_pose
                        memory.last_chunk_report.end_inv = dict(cur_inv_counts)
                        if getattr(agent, "active_backend", backend_name) == "rocket":
                            memory.last_chunk_report.record_visibility(policy_ctx.visibility)
                bridge.update_snapshot(
                    tick,
                    frame,
                    cur_inv_summary,
                    policy_ctx,
                    pose=cur_pose,
                    craftable_text=_format_craftable(),
                    proprioception_text=_format_proprio(cur_pose, detector.current_displacement()),
                    policy_summary=detector.format_policy_summary(policy_ctx),
                )
                recent_w = tick_dts[-20:] if tick_dts else [0.05]
                recent_hz = len(recent_w) / max(1e-6, sum(recent_w))
                with bridge.lock:
                    bridge.events.append({
                        "tick": tick,
                        "type": "state",
                        "subtask": active_subtask_id,
                        "interaction": active_interaction,
                        "target": active_target_label,
                        "mask_pct": round(float(getattr(agent, "last_mask_area_frac", 0.0)) * 100.0, 1),
                        "inv": cur_inv_summary,
                        "held": env.held_item() if hasattr(env, "held_item") else None,
                        "pitch": round(cur_pose.pitch, 1) if cur_pose is not None else None,
                        "yaw": round(cur_pose.yaw, 1) if cur_pose is not None else None,
                        "y": round(cur_pose.y, 1) if cur_pose is not None else None,
                        "hz": round(recent_hz, 1),
                        "v": round(policy_ctx.value, 3) if policy_ctx.value is not None else None,
                        "vis": round(policy_ctx.visibility, 3) if policy_ctx.visibility is not None else None,
                        "pred_pt": [round(policy_ctx.target_point[0], 3), round(policy_ctx.target_point[1], 3)]
                        if policy_ctx.target_point is not None
                        else None,
                        "s1_active": getattr(agent, "active_backend", backend_name),
                    })

            # Update StateDetector (skip while paused waiting for S2 or holding still for S3 after motion)
            if not ((waiting_for_handoff_replan and pause_on_replan) or hold_for_s3_motion):
                if hasattr(env, "hazard_telemetry"):
                    hp, in_water, air = env.hazard_telemetry()
                else:
                    hp, in_water, air = None, False, None
                sig = detector.update(
                    StepObservation(
                        tick=tick,
                        position_xyz=cur_pos,
                        inventory_counts=cur_inv_counts,
                        attack_active=attack_active,
                        policy_ctx=policy_ctx,
                        health=hp,
                        in_water=in_water,
                        air=air,
                        pitch_deg=(cur_pose.pitch if cur_pose is not None else None),
                    )
                )
            else:
                sig = None
            if sig is not None and sig.should_handoff:
                last_handoff_reason = sig.reason
                handoff_counts[sig.reason] = handoff_counts.get(sig.reason, 0) + 1
                if sig.reason == "inventory_gain":
                    stall_reflex.reset()
                    zero_gain_dig_down = 0
                    consecutive_pose_stalls = 0
                elif sig.reason == "pose_stall":
                    consecutive_pose_stalls += 1
                else:
                    consecutive_pose_stalls = 0

                # In 3-layer mode, wake S3 directly on hazards or repeated stalls so S3 can adapt
                if three_layer and sig.reason == "hazard":
                    bridge.update_snapshot(
                        tick,
                        frame,
                        cur_inv_summary,
                        policy_ctx,
                        pose=cur_pose,
                        craftable_text=_format_craftable(),
                        proprioception_text=_format_proprio(cur_pose, detector.current_displacement()),
                        policy_summary=detector.format_policy_summary(policy_ctx),
                    )
                    bridge.try_escalate_s3(tick, cooldown_ticks=60, reason="hazard")
                elif three_layer and consecutive_pose_stalls >= 2:
                    bridge.update_snapshot(
                        tick,
                        frame,
                        cur_inv_summary,
                        policy_ctx,
                        pose=cur_pose,
                        craftable_text=_format_craftable(),
                        proprioception_text=_format_proprio(cur_pose, detector.current_displacement()),
                        policy_summary=detector.format_policy_summary(policy_ctx),
                    )
                    bridge.try_escalate_s3(tick, cooldown_ticks=120, reason="repeated_pose_stall")

                # Track consecutive zero-gain dig_down completions to prevent pit-lip air-swing loops
                dig_unstick_triggered = False
                if sig.reason == "budget_expired" and active_subtask_id == "dig_down":
                    dug_anything = any(
                        cur_inv_counts.get(it, 0) > subtask_start_inv.get(it, 0)
                        for it in excavation_items
                    )
                    if dug_anything:
                        zero_gain_dig_down = 0
                    else:
                        zero_gain_dig_down += 1
                        if zero_gain_dig_down >= 2 and ego_primitives:
                            zero_gain_dig_down = 0
                            pending_reflex_queue = ["turn_right"]
                            dig_unstick_triggered = True
                elif active_subtask_id != "dig_down" and active_target_label != "unstick":
                    zero_gain_dig_down = 0

                # Execute queued chained reflex (e.g., turn_right after jump_forward) or fresh unstick reflex
                queued_reflex_sub: str | None = None
                if dig_unstick_triggered:
                    queued_reflex_sub = "jump_forward"
                elif sig.reason == "budget_expired" and pending_reflex_queue and ego_primitives:
                    queued_reflex_sub = pending_reflex_queue.pop(0)
                elif sig.reason == "pose_stall" and auto_unstick_on_stall and ego_primitives:
                    queued_reflex_sub = stall_reflex.next_primitive()

                if queued_reflex_sub is not None:
                    reflex_spec = get_subtask(queued_reflex_sub)
                    reflex_count += 1
                    active_subtask_id = reflex_spec.subtask_id
                    active_target_label = "unstick"
                    active_interaction = "none"
                    subtask_start_tick = tick
                    subtask_start_inv = dict(cur_inv_counts)
                    detector.reset_subtask(
                        tick=tick,
                        subtask_id=active_subtask_id,
                        budget_ticks=reflex_spec.default_budget_ticks,
                        initial_inventory=subtask_start_inv,
                        has_target_mask=False,
                        subtask_spec=reflex_spec,
                    )
                    with bridge.lock:
                        bridge.subtask_start_tick = tick
                        bridge.events.append({
                            "tick": tick,
                            "type": "dig_down_unstick_reflex" if dig_unstick_triggered else "auto_unstick_reflex",
                            "subtask": queued_reflex_sub,
                            "streak": stall_reflex.streak,
                            "details": sig.details,
                        })
                    print(
                        f"[reflex @ tick {tick}] {sig.reason} -> {queued_reflex_sub} (streak={stall_reflex.streak}, details={sig.details})",
                        flush=True,
                    )
                else:
                    bridge.update_snapshot(
                        tick,
                        frame,
                        cur_inv_summary,
                        policy_ctx,
                        pose=cur_pose,
                        craftable_text=_format_craftable(),
                        proprioception_text=_format_proprio(cur_pose, detector.current_displacement()),
                        policy_summary=detector.format_policy_summary(policy_ctx),
                    )
                    handoff_gen = bridge.request_replan(tick, sig.reason, sig.details)
                    if should_pause_on_trigger(sig.reason, pause_on_replan, soft_replan_no_pause):
                        waiting_for_handoff_replan = True
                        waiting_gen = handoff_gen
                        replan_wait_start_tick = tick
                    print(
                        f"[detector @ tick {tick}] HANDOFF reason={sig.reason} score={sig.score:.2f} details={sig.details}",
                        flush=True,
                    )

            tick_dt = time.perf_counter() - t0
            tick_dts.append(tick_dt)
            stage_harness_ms.append(
                max(0.0, tick_dt * 1e3 - stage_video_ms[-1] - stage_s1_ms[-1] - stage_sim_ms[-1])
            )

            if (tick + 1) % 100 == 0:
                cur_smi = get_nvidia_smi_mem_mb() or 0
                peak_smi_mb = max(peak_smi_mb, cur_smi)
                recent_hz = 100.0 / sum(tick_dts[-100:])
                v_disp = f"{policy_ctx.value:.2f}" if policy_ctx.value is not None else "n/a"
                vis_disp = f"{policy_ctx.visibility:.2f}" if policy_ctx.visibility is not None else "n/a"
                print(
                    f"[run_agent] tick {tick+1}/{args.ticks} | recent={recent_hz:.1f} Hz | "
                    f"subtask={active_subtask_id} | v={v_disp} vis={vis_disp} | "
                    f"inv={cur_inv_summary} | vram={cur_smi} MiB",
                    flush=True,
                )

            if terminated:
                break
    finally:
        bridge.stop_event.set()
        bridge.replan_event.set()
        bridge.s3_replan_event.set()
        worker.join(timeout=5.0)
        if s3_worker is not None:
            s3_worker.join(timeout=5.0)
        if stream is not None and container is not None:
            for packet in stream.encode():
                container.mux(packet)
            container.close()
        env.close()

    with events_path.open("w", encoding="utf-8") as f:
        for evt in bridge.events:
            f.write(json.dumps(evt) + "\n")

    steady = tick_dts[5:] if len(tick_dts) > 10 else tick_dts
    mean_tick_ms = float(np.mean(steady) * 1e3)
    p95_tick_ms = float(np.percentile(steady, 95) * 1e3)
    mean_hz = 1000.0 / mean_tick_ms
    peak_torch_mb = round(torch.cuda.max_memory_allocated() / (1024 ** 2), 1)
    peak_smi_mb = max(peak_smi_mb, get_nvidia_smi_mem_mb() or 0)

    end_pos = env.position_xyz()
    net_disp_m = (
        round(float(np.hypot(end_pos[0] - start_pos[0], end_pos[2] - start_pos[2])), 2)
        if (start_pos is not None and end_pos is not None)
        else None
    )

    def _stage_stats(vals: list[float]) -> dict[str, float]:
        arr = vals[5:] if len(vals) > 10 else vals
        m = float(np.mean(arr)) if arr else 0.0
        p95 = float(np.percentile(arr, 95)) if arr else 0.0
        pct = (m / mean_tick_ms * 100.0) if mean_tick_ms > 0 else 0.0
        return {"mean_ms": round(m, 2), "p95_ms": round(p95, 2), "pct_of_tick": round(pct, 1)}

    summary = {
        "run_id": f"{backend_name}_{run_stamp}",
        "timestamp_utc": run_stamp,
        "backend": backend_name,
        "cache_goal_encoding": not args.no_goal_cache,
        "video_enabled": not args.no_video,
        "host": platform.node(),
        "gpu": torch.cuda.get_device_name(0),
        "git_sha": get_git_sha(Path.cwd()),
        "config": str(args.config),
        "goal": args.goal,
        "s2_model": s2_cfg["model"],
        "obs_size": list(obs_size),
        "ticks_completed": len(tick_dts),
        "mean_hz": round(mean_hz, 2),
        "mean_tick_ms": round(mean_tick_ms, 2),
        "p95_tick_ms": round(p95_tick_ms, 2),
        "latency_breakdown_ms": {
            "s1_act": _stage_stats(stage_s1_ms),
            "sim_step": _stage_stats(stage_sim_ms),
            "video_encode": _stage_stats(stage_video_ms),
            "harness_and_misc": _stage_stats(stage_harness_ms),
        },
        "peak_torch_vram_mb": peak_torch_mb,
        "peak_nvidia_smi_vram_mb": peak_smi_mb,
        "subtask_switches": subtask_switches,
        "pointing_calls": pointing_calls,
        "tool_calls": tool_calls,
        "handoff_triggers": handoff_counts,
        "masked_counts": dict(env.masked_counts),
        "action_rates": {
            "attack_ticks": attack_ticks,
            "attack_pct": round(100.0 * attack_ticks / max(1, len(tick_dts)), 2),
            "use_ticks": use_ticks,
            "use_pct": round(100.0 * use_ticks / max(1, len(tick_dts)), 2),
        },
        "aux_heads": {
            "visibility_mean": round(float(np.mean(vis_samples)), 4) if vis_samples else None,
            "visibility_min": round(float(np.min(vis_samples)), 4) if vis_samples else None,
            "visibility_max": round(float(np.max(vis_samples)), 4) if vis_samples else None,
            "value_mean": round(float(np.mean(val_samples)), 4) if val_samples else None,
            "value_min": round(float(np.min(val_samples)), 4) if val_samples else None,
            "value_max": round(float(np.max(val_samples)), 4) if val_samples else None,
        },
        "harness_recipe": {
            "reset_mem_on_goal": bool(getattr(agent, "reset_memory_on_goal", False)),
            "pause_on_replan": pause_on_replan,
            "soft_replan_no_pause": soft_replan_no_pause,
            "temperature": getattr(agent, "temperature", 1.0),
            "top_p": getattr(agent, "top_p", None),
            "deterministic": bool(getattr(agent, "deterministic", False)),
            "max_cam_deg": max_cam_deg,
            "cam_ema_alpha": cam_ema_alpha,
            "poll_interval_sec": poll_interval,
            "scan_explore": scan_explore,
            "crafting_memory": crafting_memory,
            "ego_primitives": ego_primitives,
            "include_dig_down": include_dig_down,
            "auto_unstick_on_stall": auto_unstick_on_stall,
            "rich_s2": rich_s2,
            "reproject_3d": reproject_3d,
            "reproject_hits": reproject_hits,
            "reproject_misses": reproject_misses,
            "paused_ticks": paused_ticks,
            "ego_ticks": ego_ticks,
            "reflex_ticks": reflex_ticks,
            "reflex_count": reflex_count,
            "scan_ticks": scan_ticks,
        },
        "camera_stability": {
            "yaw_abs_mean_deg": round(float(np.mean(cam_yaw_abs)), 2) if cam_yaw_abs else 0.0,
            "yaw_abs_p95_deg": round(float(np.percentile(cam_yaw_abs, 95)), 2) if cam_yaw_abs else 0.0,
            "yaw_abs_max_deg": round(float(np.max(cam_yaw_abs)), 2) if cam_yaw_abs else 0.0,
            "pitch_abs_mean_deg": round(float(np.mean(cam_pitch_abs)), 2) if cam_pitch_abs else 0.0,
            "whips_ge20_deg": cam_whips_ge20,
        },
        "displacement": {
            "net_xz_m": net_disp_m,
            "total_path_m": round(total_path_m, 2),
        },
        "final_inventory": env.inventory_summary(),
        "goal_completed": goal_completed,
        "architecture": "er_rest" if er_rest else ("3layer" if three_layer else "2layer"),
        "s2_stats": (
            er_brain.stats.summary()
            if (er_rest and er_brain is not None)
            else (local_s2.stats.summary() if (three_layer and local_s2 is not None) else s2.stats.summary())
        ),
        "s3_stats": (s3.stats.summary() if (three_layer and s3 is not None) else None),
        "video_path": str(video_path),
        "events_path": str(events_path),
    }

    print("=== RUN SUMMARY ===", flush=True)
    print(json.dumps(summary, indent=2), flush=True)

    if args.run_record is not None:
        args.run_record.parent.mkdir(parents=True, exist_ok=True)
        args.run_record.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
        print(f"[run_agent] wrote run record to {args.run_record}", flush=True)


if __name__ == "__main__":
    main()
