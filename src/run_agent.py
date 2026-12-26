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

from agents.rocket3_agent import Rocket3Agent
from agents.steve1_agent import Steve1Agent
from harness.detector import DetectorConfig, StateDetector, StepObservation
from harness.geometry import CameraPose, reproject_norm_point
from harness.interfaces import ActionAgent, GoalSpec, PolicyContext
from harness.memory import LandmarkSnapshot, StructuredMemory, SubtaskRecord
from harness.subtasks import SUBTASK_CATALOG, get_subtask
from system2 import SpatialSystem2Decision, SpatialSystem2Orchestrator
from tools import execute_fallback_command, inventory_counts, list_craftable_commands, summarize_inventory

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


def extract_player_pos(info: dict[str, Any]) -> tuple[float, float, float] | None:
    pos = info.get("player_pos")
    if not isinstance(pos, dict):
        return None
    try:
        return (float(pos["x"]), float(pos["y"]), float(pos["z"]))
    except (KeyError, TypeError, ValueError):
        return None


def extract_camera_pose(info: dict[str, Any]) -> CameraPose | None:
    pos = info.get("player_pos")
    if not isinstance(pos, dict):
        return None
    try:
        return CameraPose(
            x=float(pos["x"]),
            y=float(pos["y"]),
            z=float(pos["z"]),
            pitch=float(pos.get("pitch", 0.0)),
            yaw=float(pos.get("yaw", 0.0)),
        )
    except (KeyError, TypeError, ValueError):
        return None


def execute_ego_primitive_action(
    sim: Any,
    subtask_id: str,
    cur_pose: CameraPose | None,
) -> dict[str, Any]:
    """Generate one tick of an ego-centric reposition/escape ('home') primitive."""
    env_action = sim.env.action_space.no_op()
    cur_pitch = cur_pose.pitch if cur_pose is not None else 0.0

    def _pitch_step(target_pitch: float, max_step: float = 6.0) -> float:
        err = target_pitch - cur_pitch
        return float(max(-max_step, min(max_step, err * 0.45)))

    if subtask_id == "back_up":
        env_action["back"] = 1
        env_action["camera"] = np.array([_pitch_step(0.0, 5.0), 0.0], dtype=np.float32)
    elif subtask_id == "turn_left":
        env_action["camera"] = np.array([_pitch_step(0.0, 5.0), -4.5], dtype=np.float32)
    elif subtask_id == "turn_right":
        env_action["camera"] = np.array([_pitch_step(0.0, 5.0), 4.5], dtype=np.float32)
    elif subtask_id == "level_pitch":
        env_action["camera"] = np.array([_pitch_step(0.0, 6.0), 0.0], dtype=np.float32)
    elif subtask_id == "look_down":
        env_action["camera"] = np.array([_pitch_step(55.0, 6.0), 0.0], dtype=np.float32)
    return env_action


def apply_minecraft_action_mask(
    env_action: dict[str, Any],
    profile: str,
    masked_counts: dict[str, int],
) -> dict[str, Any]:
    """Translate abstract harness action_mask_profile to MineStudio env_action masks."""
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

    if profile in ("gathering", "navigation", "combat"):
        if int(np.asarray(env_action.get("use", 0)).item()) != 0:
            masked_counts["use"] += 1
        env_action["use"] = 0
    return env_action


class HarnessBridge:
    """Thread-safe bridge between the 20 Hz System 1 loop and async System 2 worker."""

    def __init__(self, memory: StructuredMemory) -> None:
        self.lock = threading.Lock()
        self.replan_event = threading.Event()
        self.stop_event = threading.Event()

        self.memory = memory
        self.current_tick: int = 0
        self.subtask_start_tick: int = 0
        self.latest_frame: np.ndarray | None = None
        self.latest_pose: CameraPose | None = None
        self.frame_history: list[tuple[int, np.ndarray]] = []
        self.latest_inv_summary: str = "empty"
        self.latest_craftable: str = ""
        self.latest_proprioception: str = ""
        self.latest_policy_summary: str = ""
        self.pending_reason: str = "init"

        self.pending_decision: tuple[SpatialSystem2Decision, np.ndarray, CameraPose | None] | None = None
        self.events: list[dict[str, Any]] = []

    def update_snapshot(
        self,
        tick: int,
        frame: np.ndarray,
        inv_summary: str,
        policy_ctx: PolicyContext | None = None,
        pose: CameraPose | None = None,
        craftable_text: str = "",
        proprioception_text: str = "",
    ) -> None:
        with self.lock:
            self.current_tick = tick
            self.latest_frame = frame
            self.latest_pose = pose
            if not self.frame_history or (tick - self.frame_history[-1][0]) >= 25:
                self.frame_history.append((tick, frame.copy()))
                if len(self.frame_history) > 4:
                    self.frame_history.pop(0)
            self.latest_inv_summary = inv_summary
            self.latest_craftable = craftable_text
            self.latest_proprioception = proprioception_text
            if policy_ctx is not None and (policy_ctx.value is not None or policy_ctx.visibility is not None):
                v_str = f"{policy_ctx.value:.3f}" if policy_ctx.value is not None else "n/a"
                vis_str = f"{policy_ctx.visibility:.3f}" if policy_ctx.visibility is not None else "n/a"
                self.latest_policy_summary = f"vpred={v_str}, target_visibility={vis_str}"

    def request_replan(self, tick: int, reason: str, details: dict[str, Any] | None = None) -> None:
        with self.lock:
            self.pending_reason = reason
            self.memory.update_working_state(last_handoff_reason=reason)
            self.events.append({"tick": tick, "type": "handoff_trigger", "reason": reason, **(details or {})})
        self.replan_event.set()

    def read_for_s2(
        self,
    ) -> tuple[int, np.ndarray | None, CameraPose | None, list[np.ndarray], str, str, str, str, str, int, str]:
        with self.lock:
            frame = None if self.latest_frame is None else self.latest_frame.copy()
            pose = self.latest_pose
            # Up to 2 older keyframes (roughly T-3s and T-1.5s) excluding the current tick
            hist = [f.copy() for t, f in self.frame_history if (self.current_tick - t) >= 20][-2:]
            reason = self.pending_reason
            self.pending_reason = "poll"
            return (
                self.current_tick,
                frame,
                pose,
                hist,
                self.latest_inv_summary,
                self.latest_craftable,
                self.latest_proprioception,
                self.memory.format_for_planner(),
                reason,
                max(0, self.current_tick - self.subtask_start_tick),
                self.latest_policy_summary,
            )

    def post_decision(
        self,
        tick: int,
        decision: SpatialSystem2Decision | None,
        source_frame: np.ndarray,
        source_pose: CameraPose | None,
        meta: dict[str, Any],
        reason: str,
    ) -> None:
        with self.lock:
            evt: dict[str, Any] = {"tick": tick, "type": "s2_call", "trigger": reason, **meta}
            if decision is not None:
                evt["decision"] = decision.model_dump()
                self.pending_decision = (decision, source_frame, source_pose)
            self.events.append(evt)

    def consume_decision(self) -> tuple[SpatialSystem2Decision, np.ndarray, CameraPose | None] | None:
        with self.lock:
            item = self.pending_decision
            self.pending_decision = None
            return item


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
        bridge.post_decision(tick, decision, frame, pose, meta, reason)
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

    raise ValueError(f"Unsupported backend: {backend}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Portable HiSTEVE Harness + ROCKET-3 / STEVE-1 runner")
    parser.add_argument("--config", type=Path, default=Path("configs/rocket3.toml"))
    parser.add_argument("--backend", type=str, default=None, choices=["rocket3", "steve1"])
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
    parser.add_argument("--temperature", type=float, default=None, help="Override S1 sampling temperature")
    parser.add_argument("--top-p", type=float, default=None, help="Override S1 nucleus top-p sampling (0..1)")
    parser.add_argument("--deterministic", action="store_true", default=None, help="Use argmax deterministic S1 action sampling")
    parser.add_argument("--max-cam-deg", type=float, default=None, help="Clamp per-tick camera pitch/yaw delta in degrees (0 = unclamped)")
    parser.add_argument("--scan-explore", action="store_true", default=None, help="Use smooth deterministic pan-and-step scan for explore_for instead of ROCKET-3")
    parser.add_argument("--crafting-memory", action="store_true", default=None, help="Record tool outcomes in StructuredMemory and show craftable_now to S2")
    parser.add_argument("--ego-primitives", action="store_true", default=None, help="Enable ego-centric escape/reposition ('home') primitives (back_up, turn_left/right, level_pitch, look_down)")
    parser.add_argument("--rich-s2", action="store_true", default=None, help="Send 3-frame temporal history + proprioception (pitch/yaw/y/disp) to S2")
    parser.add_argument("--reproject-3d", action="store_true", default=None, help="Re-project S2 2D target point via 3D pinhole ray onto live frame")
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
    max_cam_deg = float(s1_cfg.get("max_cam_deg", 0.0)) if args.max_cam_deg is None else args.max_cam_deg
    scan_explore = bool(s1_cfg.get("scan_explore", False)) if args.scan_explore is None else args.scan_explore
    crafting_memory = bool(s2_cfg.get("crafting_memory", False)) if args.crafting_memory is None else args.crafting_memory
    ego_primitives = bool(s1_cfg.get("ego_primitives", False)) if args.ego_primitives is None else args.ego_primitives
    rich_s2 = bool(s2_cfg.get("rich_s2", False)) if args.rich_s2 is None else args.rich_s2
    reproject_3d = bool(s1_cfg.get("reproject_3d", False)) if args.reproject_3d is None else args.reproject_3d

    active_catalog = (
        dict(SUBTASK_CATALOG)
        if ego_primitives
        else {k: v for k, v in SUBTASK_CATALOG.items() if not v.is_ego_primitive}
    )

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

    from minestudio.simulator import MinecraftSim
    from minestudio.simulator.entry import check_engine

    check_engine(skip_confirmation=True)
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

    sim = MinecraftSim(
        action_type="agent",
        obs_size=obs_size,
        render_size=render_size,
        seed=args.seed,
        preferred_spawn_biome=args.biome,
    )
    obs, info = sim.reset()
    agent.reset()

    first_frame = np.ascontiguousarray(info.get("pov", obs["image"]), dtype=np.uint8)
    # Seed System 1 with an initial forward-horizon approach waypoint so tick 0..N is never a blank mask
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
    start_pos = extract_player_pos(info)
    memory.update_working_state(
        goal=args.goal,
        active_subtask="explore_for",
        active_target="",
        inventory_summary=summarize_inventory(info),
        position_xyz=start_pos,
    )

    detector = StateDetector(
        DetectorConfig(
            vis_low_threshold=float(det_cfg_raw.get("vis_low_threshold", 0.15)),
            vis_low_ticks=int(det_cfg_raw.get("vis_low_ticks", 50)),
            vis_drop_delta=float(det_cfg_raw.get("vis_drop_delta", 0.45)),
            vis_drop_sustain_ticks=int(det_cfg_raw.get("vis_drop_sustain_ticks", 12)),
            cooldown_ticks=int(det_cfg_raw.get("cooldown_ticks", 40)),
            min_ticks_before_failure=int(det_cfg_raw.get("min_ticks_before_failure", 40)),
            min_inv_gain_for_handoff=int(det_cfg_raw.get("min_inv_gain_for_handoff", 1)),
        )
    )
    detector.reset_subtask(
        tick=0,
        subtask_id="explore_for",
        budget_ticks=SUBTASK_CATALOG["explore_for"].default_budget_ticks,
        initial_inventory=dict(inventory_counts(info)),
        has_target_mask=False,
    )

    bridge = HarnessBridge(memory=memory)
    bridge.events.append({
        "tick": 0,
        "type": "meta",
        "backend": backend_name,
        "goal": args.goal,
        "s2_model": s2_cfg["model"],
        "obs_size": list(obs_size),
    })
    placed_tables: list[tuple[float, float, float]] = []
    prev_table_count = inventory_counts(info).get("crafting_table", 0)

    def _is_table_nearby(pos: tuple[float, float, float] | None, max_dist_m: float = 6.0) -> bool:
        if pos is None or not placed_tables:
            return False
        return any(
            float(np.hypot(pos[0] - tx, pos[2] - tz)) <= max_dist_m and abs(pos[1] - ty) <= 4.0
            for tx, ty, tz in placed_tables
        )

    def _format_proprio(pose: CameraPose | None, disp_m: float) -> str:
        if pose is None:
            return ""
        pitch_desc = "looking up" if pose.pitch < -25 else ("looking down" if pose.pitch > 25 else "level")
        near = _is_table_nearby((pose.x, pose.y, pose.z))
        return (
            f"pitch={pose.pitch:+.0f}deg ({pitch_desc}), yaw={pose.yaw:+.0f}deg, y={pose.y:.1f}, "
            f"disp_subtask={disp_m:.1f}m, table_nearby={near}"
        )

    def _format_craftable(inf: dict[str, Any], pos: tuple[float, float, float] | None) -> str:
        if not crafting_memory:
            return ""
        cmds = list_craftable_commands(inf, table_nearby=_is_table_nearby(pos))
        return ", ".join(cmds) if cmds else "(none)"

    first_pose = extract_camera_pose(info)
    bridge.update_snapshot(
        0,
        first_frame,
        summarize_inventory(info),
        pose=first_pose,
        craftable_text=_format_craftable(info, start_pos),
        proprioception_text=_format_proprio(first_pose, 0.0),
    )

    poll_interval = float(args.poll_interval if args.poll_interval is not None else s2_cfg.get("poll_interval_sec", 5.0))
    worker = threading.Thread(
        target=s2_worker_loop,
        args=(bridge, s2, args.goal, poll_interval, rich_s2),
        daemon=True,
    )
    worker.start()
    bridge.request_replan(0, "init")

    active_subtask_id = "explore_for"
    active_target_label = ""
    active_interaction = "none"
    subtask_start_tick = 0
    subtask_start_inv = dict(inventory_counts(info))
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
    reproject_hits = 0
    reproject_misses = 0
    waiting_for_handoff_replan = pause_on_replan
    replan_wait_start_tick = 0
    subtask_switches = 0
    tool_calls = 0
    handoff_counts: dict[str, int] = {}
    masked_counts = {"use": 0, "hotbar": 0, "inventory": 0, "drop": 0}
    vis_samples: list[float] = []
    val_samples: list[float] = []
    pointing_calls = 0
    peak_smi_mb = get_nvidia_smi_mem_mb() or 0
    last_pos = start_pos
    total_path_m = 0.0

    try:
        for tick in range(args.ticks):
            t0 = time.perf_counter()

            frame = np.ascontiguousarray(info.get("pov", obs["image"]), dtype=np.uint8)
            t_vid0 = time.perf_counter()
            if stream is not None and container is not None:
                av_frame = av.VideoFrame.from_ndarray(frame, format="rgb24")
                for packet in stream.encode(av_frame):
                    container.mux(packet)
            t_vid1 = time.perf_counter()
            stage_video_ms.append((t_vid1 - t_vid0) * 1e3)

            cur_inv_counts = dict(inventory_counts(info))
            cur_inv_summary = summarize_inventory(info)
            cur_pose = extract_camera_pose(info)
            cur_pos = (cur_pose.x, cur_pose.y, cur_pose.z) if cur_pose is not None else extract_player_pos(info)

            # Detect crafting_table placement in the world (count dropped during gameplay, not via craft command)
            cur_table_count = cur_inv_counts.get("crafting_table", 0)
            if cur_table_count < prev_table_count and cur_pos is not None:
                placed_tables.append(cur_pos)
                with bridge.lock:
                    memory.add_landmark(
                        LandmarkSnapshot(
                            tick=tick,
                            label="placed_crafting_table",
                            position_xyz=cur_pos,
                            note="Crafting table placed in world",
                        )
                    )
                    bridge.events.append({"tick": tick, "type": "table_placed", "pos": [round(v, 2) for v in cur_pos]})
                print(f"[world @ tick {tick}] crafting_table PLACED at {tuple(round(v, 1) for v in cur_pos)}", flush=True)
                bridge.update_snapshot(
                    tick,
                    frame,
                    cur_inv_summary,
                    pose=cur_pose,
                    craftable_text=_format_craftable(info, cur_pos),
                    proprioception_text=_format_proprio(cur_pose, detector.current_displacement()),
                )
                bridge.request_replan(tick, "table_placed", {"pos": [round(v, 2) for v in cur_pos]})
                if pause_on_replan:
                    waiting_for_handoff_replan = True
                    replan_wait_start_tick = tick
            prev_table_count = cur_table_count
            if cur_pos is not None and last_pos is not None:
                step_d = float(np.hypot(cur_pos[0] - last_pos[0], cur_pos[2] - last_pos[2]))
                if step_d < 5.0:  # ignore teleports
                    total_path_m += step_d
            if cur_pos is not None:
                last_pos = cur_pos

            # Consume any new System 2 decision (non-blocking)
            dec_item = bridge.consume_decision()
            if dec_item is not None:
                waiting_for_handoff_replan = False
                dec, dec_frame, dec_pose = dec_item
                if dec.target_point_yx is not None or dec.target_bbox_yxyx is not None:
                    pointing_calls += 1

                with bridge.lock:
                    memory.update_last_record_outcome(dec.prev_outcome)

                if dec.fallback_command and not args.no_tools:
                    ok, msg, obs, info = execute_fallback_command(
                        sim,
                        dec.fallback_command,
                        obs,
                        info,
                        table_nearby=_is_table_nearby(cur_pos),
                    )
                    tool_calls += 1
                    cur_inv_counts = dict(inventory_counts(info))
                    prev_table_count = cur_inv_counts.get("crafting_table", 0)
                    cur_inv_summary = summarize_inventory(info)
                    with bridge.lock:
                        if crafting_memory:
                            memory.add_tool_result(tick, dec.fallback_command, ok, msg)
                        bridge.events.append({"tick": tick, "type": "tool", "cmd": dec.fallback_command, "ok": ok, "msg": msg})
                    print(f"[tool @ tick {tick}] {dec.fallback_command} -> ok={ok}: {msg}", flush=True)

                # Close out previous subtask record
                inv_delta = {
                    k: cur_inv_counts.get(k, 0) - subtask_start_inv.get(k, 0)
                    for k in set(cur_inv_counts) | set(subtask_start_inv)
                    if cur_inv_counts.get(k, 0) != subtask_start_inv.get(k, 0)
                }
                if tick > subtask_start_tick:
                    rec = SubtaskRecord(
                        tick_start=subtask_start_tick,
                        tick_end=tick,
                        subtask_id=active_subtask_id,
                        target_label=active_target_label,
                        interaction_type=active_interaction,
                        outcome=dec.prev_outcome if dec.prev_outcome != "none" else "interrupted",
                        handoff_reason=last_handoff_reason,
                        inv_delta=inv_delta,
                        displacement_m=detector.current_displacement(),
                    )
                    with bridge.lock:
                        memory.add_record(rec)

                # Apply new GoalSpec to System 1 agent (optional 2D->3D ray re-projection onto live frame)
                spec = get_subtask(dec.subtask_id)
                eff_goal_frame = dec_frame
                eff_pt = tuple(dec.target_point_yx) if dec.target_point_yx else None
                eff_box = tuple(dec.target_bbox_yxyx) if dec.target_bbox_yxyx else None
                reproj_used = False

                if (
                    reproject_3d
                    and not spec.is_ego_primitive
                    and eff_pt is not None
                    and dec_pose is not None
                    and cur_pose is not None
                ):
                    new_pt = reproject_norm_point(
                        eff_pt,
                        src_pose=dec_pose,
                        dst_pose=cur_pose,
                        range_m=4.0,
                        width=int(render_size[0]),
                        height=int(render_size[1]),
                    )
                    if new_pt is not None:
                        reproject_hits += 1
                        reproj_used = True
                        eff_goal_frame = frame
                        eff_pt = new_pt
                        # Re-projected point is crisp on the live frame; let SAM-2 segment from the point
                        eff_box = None
                    else:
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
                        metadata={"target_label": dec.target_label, "steve1_prompt": spec.fallback_text_prompt},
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
                detector.reset_subtask(
                    tick=tick,
                    subtask_id=active_subtask_id,
                    budget_ticks=subtask_budget,
                    initial_inventory=subtask_start_inv,
                    has_target_mask=has_mask,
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
                        memory.add_landmark(
                            LandmarkSnapshot(
                                tick=tick,
                                label=dec.target_label,
                                position_xyz=cur_pos,
                                note=dec.observation[:80],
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
                    })
                print(
                    f"[switch @ tick {tick}] {active_subtask_id} (int={active_interaction}, target={active_target_label!r}, has_mask={has_mask}, mask_area={mask_pct}%, reproj3d={reproj_used})",
                    flush=True,
                )

            # System 1 forward pass (or hold-still during handoff replan / ego-primitive / scan)
            t_s1_0 = time.perf_counter()
            active_spec = get_subtask(active_subtask_id)
            if waiting_for_handoff_replan and pause_on_replan and (tick - replan_wait_start_tick) < 90:
                env_action = sim.env.action_space.no_op()
                policy_ctx = PolicyContext()
                paused_ticks += 1
            elif ego_primitives and active_spec.is_ego_primitive:
                env_action = execute_ego_primitive_action(sim, active_subtask_id, cur_pose)
                policy_ctx = PolicyContext()
                ego_ticks += 1
            elif scan_explore and active_subtask_id == "explore_for":
                env_action = sim.env.action_space.no_op()
                # Smooth active-perception scan: gentle yaw pan + forward step (4 deg/tick = 80 deg/s)
                env_action["camera"] = np.array([0.0, 4.0], dtype=np.float32)
                if (tick - subtask_start_tick) % 40 >= 22:
                    env_action["forward"] = 1
                policy_ctx = PolicyContext()
                scan_ticks += 1
            else:
                action, policy_ctx = agent.act(obs)
                env_action = sim.agent_action_to_env_action(action)
                if max_cam_deg > 0.0 and "camera" in env_action:
                    cam = np.asarray(env_action["camera"], dtype=np.float32)
                    env_action["camera"] = np.clip(cam, -max_cam_deg, max_cam_deg)
            t_s1_1 = time.perf_counter()
            stage_s1_ms.append((t_s1_1 - t_s1_0) * 1e3)
            if policy_ctx.visibility is not None:
                vis_samples.append(policy_ctx.visibility)
            if policy_ctx.value is not None:
                val_samples.append(policy_ctx.value)

            if "camera" in env_action:
                cam_arr = np.asarray(env_action["camera"], dtype=np.float32).reshape(-1)
                if cam_arr.size >= 2:
                    dp, dy = abs(float(cam_arr[0])), abs(float(cam_arr[1]))
                    cam_pitch_abs.append(dp)
                    cam_yaw_abs.append(dy)
                    if max(dp, dy) >= 20.0:
                        cam_whips_ge20 += 1

            if mask_enabled:
                profile = get_subtask(active_subtask_id).action_mask_profile
                env_action = apply_minecraft_action_mask(env_action, profile, masked_counts)

            attack_active = int(np.asarray(env_action.get("attack", 0)).item()) != 0
            if hasattr(agent, "record_env_action"):
                agent.record_env_action(env_action)

            t_sim0 = time.perf_counter()
            raw_obs, _reward, done, raw_info = sim.env.step(env_action)
            obs, info = sim._wrap_obs_info(raw_obs, raw_info)
            t_sim1 = time.perf_counter()
            stage_sim_ms.append((t_sim1 - t_sim0) * 1e3)
            terminated = bool(done)

            # Update snapshot for background S2 thread & log 4 Hz HUD state
            if tick % 5 == 0:
                bridge.update_snapshot(
                    tick,
                    frame,
                    cur_inv_summary,
                    policy_ctx,
                    pose=cur_pose,
                    craftable_text=_format_craftable(info, cur_pos),
                    proprioception_text=_format_proprio(cur_pose, detector.current_displacement()),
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
                        "hz": round(recent_hz, 1),
                        "v": round(policy_ctx.value, 3) if policy_ctx.value is not None else None,
                        "vis": round(policy_ctx.visibility, 3) if policy_ctx.visibility is not None else None,
                        "pred_pt": [round(policy_ctx.target_point[0], 3), round(policy_ctx.target_point[1], 3)]
                        if policy_ctx.target_point is not None
                        else None,
                    })

            # Update StateDetector (skip while paused waiting for S2 so hold-still never causes false pose_stall)
            if not (waiting_for_handoff_replan and pause_on_replan):
                sig = detector.update(
                    StepObservation(
                        tick=tick,
                        position_xyz=cur_pos,
                        inventory_counts=cur_inv_counts,
                        attack_active=attack_active,
                        policy_ctx=policy_ctx,
                    )
                )
            else:
                sig = None
            if sig is not None and sig.should_handoff:
                last_handoff_reason = sig.reason
                handoff_counts[sig.reason] = handoff_counts.get(sig.reason, 0) + 1
                bridge.update_snapshot(
                    tick,
                    frame,
                    cur_inv_summary,
                    policy_ctx,
                    pose=cur_pose,
                    craftable_text=_format_craftable(info, cur_pos),
                    proprioception_text=_format_proprio(cur_pose, detector.current_displacement()),
                )
                bridge.request_replan(tick, sig.reason, sig.details)
                if pause_on_replan:
                    waiting_for_handoff_replan = True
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
        worker.join(timeout=5.0)
        if stream is not None and container is not None:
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

    end_pos = extract_player_pos(info)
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
        "placed_tables": [[round(v, 2) for v in p] for p in placed_tables],
        "handoff_triggers": handoff_counts,
        "masked_counts": masked_counts,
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
            "temperature": getattr(agent, "temperature", 1.0),
            "top_p": getattr(agent, "top_p", None),
            "deterministic": bool(getattr(agent, "deterministic", False)),
            "max_cam_deg": max_cam_deg,
            "poll_interval_sec": poll_interval,
            "scan_explore": scan_explore,
            "crafting_memory": crafting_memory,
            "ego_primitives": ego_primitives,
            "rich_s2": rich_s2,
            "reproject_3d": reproject_3d,
            "reproject_hits": reproject_hits,
            "reproject_misses": reproject_misses,
            "paused_ticks": paused_ticks,
            "ego_ticks": ego_ticks,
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
        "final_inventory": summarize_inventory(info),
        "s2_stats": s2.stats.summary(),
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
