"""MineStudio implementation of the environment-agnostic ``EnvAdapter`` protocol.

Encapsulates all Minecraft / MineStudio simulator calls, camera/pose extraction,
action masking, ego-centric reposition primitives, and deterministic crafting/equip
tools so ``run_agent.py`` stays simulator-agnostic.
"""

from __future__ import annotations

from typing import Any

import numpy as np

from harness.geometry import CameraPose
from harness.interfaces import EnvStepResult
from tools import (
    _run_cmd,
    execute_fallback_command,
    format_craftable_summary,
    get_held_item as _mc_get_held_item,
    inventory_counts as _mc_inventory_counts,
    list_craftable_commands,
    summarize_inventory as _mc_summarize_inventory,
)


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
    elapsed_ticks: int = 0,
) -> dict[str, Any]:
    """Generate one tick of an ego-centric reposition/escape ('home') primitive."""
    env_action = sim.env.action_space.no_op()
    cur_pitch = cur_pose.pitch if cur_pose is not None else 0.0

    def _pitch_step(target_pitch: float, max_step: float = 6.0) -> float:
        err = target_pitch - cur_pitch
        return float(max(-max_step, min(max_step, err * 0.45)))

    if subtask_id == "back_up":
        env_action["back"] = 1
        # Briefly hop if still backing up after 0.5s to escape ledges/holes/corners
        if elapsed_ticks >= 10 and ((elapsed_ticks - 10) % 8) < 4:
            env_action["jump"] = 1
        env_action["camera"] = np.array([_pitch_step(0.0, 5.0), 0.0], dtype=np.float32)
    elif subtask_id == "jump_forward":
        env_action["forward"] = 1
        env_action["jump"] = 1
        env_action["camera"] = np.array([_pitch_step(-10.0, 5.0), 0.0], dtype=np.float32)
    elif subtask_id == "dig_down":
        env_action["attack"] = 1
        # Pulse forward briefly on ticks 0..6 and 25..30 so the agent steps cleanly into its shaft
        if elapsed_ticks <= 6 or (25 <= elapsed_ticks <= 30):
            env_action["forward"] = 1
        # Pitch steeply toward +82 deg (nearly straight down at feet — always within 1.5 m reach)
        max_pitch_step = 12.0 if cur_pitch < 78.0 else 3.0
        env_action["camera"] = np.array([_pitch_step(82.0, max_pitch_step), 0.0], dtype=np.float32)
    elif subtask_id == "staircase_out":
        # Carve a 1x2 staircase upward and walk/jump out of a deep mining pit
        if elapsed_ticks < 25:
            env_action["attack"] = 1
            env_action["camera"] = np.array([_pitch_step(-25.0, 10.0), 0.0], dtype=np.float32)
        elif elapsed_ticks < 45:
            env_action["attack"] = 1
            env_action["forward"] = 1
            env_action["camera"] = np.array([_pitch_step(15.0, 10.0), 0.0], dtype=np.float32)
        else:
            env_action["forward"] = 1
            env_action["jump"] = 1
            env_action["camera"] = np.array([_pitch_step(-10.0, 8.0), 0.0], dtype=np.float32)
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
    """Translate abstract harness ``action_mask_profile`` to MineStudio env_action masks."""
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


def _extract_cam_delta(env_action: dict[str, Any]) -> tuple[float, float]:
    if "camera" not in env_action:
        return (0.0, 0.0)
    cam_arr = np.asarray(env_action["camera"], dtype=np.float32).reshape(-1)
    if cam_arr.size < 2:
        return (0.0, 0.0)
    return (float(cam_arr[0]), float(cam_arr[1]))


class MineStudioAdapter:
    """``EnvAdapter`` wrapping ``minestudio.simulator.MinecraftSim``."""

    def __init__(
        self,
        obs_size: tuple[int, int] = (224, 224),
        render_size: tuple[int, int] = (640, 360),
        seed: int = 0,
        biome: str = "forest",
        sim: Any | None = None,
    ) -> None:
        self.obs_size = (int(obs_size[0]), int(obs_size[1]))
        self.render_size = (int(render_size[0]), int(render_size[1]))
        self.seed = int(seed)
        self.biome = str(biome)
        self.masked_counts: dict[str, int] = {"use": 0, "hotbar": 0, "inventory": 0, "drop": 0}

        if sim is not None:
            self.sim = sim
        else:
            from minestudio.simulator import MinecraftSim
            from minestudio.simulator.entry import check_engine

            check_engine(skip_confirmation=True)
            self.sim = MinecraftSim(
                action_type="agent",
                obs_size=self.obs_size,
                render_size=self.render_size,
                seed=self.seed,
                preferred_spawn_biome=self.biome,
            )

        self._obs: dict[str, Any] = {}
        self._info: dict[str, Any] = {}
        self._prev_cam_delta = np.zeros(2, dtype=np.float32)
        self._selected_hotbar_slot: int = 1

    def _frame_from_state(self) -> np.ndarray:
        raw = self._info.get("pov")
        if raw is None:
            raw = self._obs["image"]
        return np.ascontiguousarray(raw, dtype=np.uint8)

    def reset(self) -> EnvStepResult:
        self.masked_counts = {"use": 0, "hotbar": 0, "inventory": 0, "drop": 0}
        self._prev_cam_delta = np.zeros(2, dtype=np.float32)
        self._selected_hotbar_slot = 1
        self._obs, self._info = self.sim.reset()
        return EnvStepResult(obs=self._obs, frame_rgb=self._frame_from_state())

    def _execute_env_action(
        self,
        env_action: dict[str, Any],
        mask_profile: str,
        mask_enabled: bool,
        agent: Any | None,
    ) -> EnvStepResult:
        cam_delta = _extract_cam_delta(env_action)
        if mask_enabled:
            env_action = apply_minecraft_action_mask(env_action, mask_profile, self.masked_counts)
        attack_active = int(np.asarray(env_action.get("attack", 0)).item()) != 0
        use_active = int(np.asarray(env_action.get("use", 0)).item()) != 0
        if agent is not None and hasattr(agent, "record_env_action"):
            agent.record_env_action(env_action)

        raw_obs, _reward, done, raw_info = self.sim.env.step(env_action)
        self._obs, self._info = self.sim._wrap_obs_info(raw_obs, raw_info)
        return EnvStepResult(
            obs=self._obs,
            frame_rgb=self._frame_from_state(),
            terminated=bool(done),
            truncated=False,
            attack_active=attack_active,
            use_active=use_active,
            camera_delta_deg=cam_delta,
        )

    def step_agent_action(
        self,
        agent_action: Any,
        mask_profile: str,
        mask_enabled: bool = True,
        max_cam_deg: float = 0.0,
        agent: Any | None = None,
        cam_ema_alpha: float = 0.0,
    ) -> EnvStepResult:
        env_action = self.sim.agent_action_to_env_action(agent_action)
        if "camera" in env_action:
            cam = np.asarray(env_action["camera"], dtype=np.float32)
            if 0.0 < cam_ema_alpha < 1.0 and cam.size >= 2:
                cam = (1.0 - float(cam_ema_alpha)) * cam + float(cam_ema_alpha) * self._prev_cam_delta
                self._prev_cam_delta = cam[:2].copy()
            else:
                self._prev_cam_delta = cam[:2].copy() if cam.size >= 2 else np.zeros(2, dtype=np.float32)
            if max_cam_deg > 0.0:
                cam = np.clip(cam, -max_cam_deg, max_cam_deg)
            env_action["camera"] = cam
        return self._execute_env_action(env_action, mask_profile, mask_enabled, agent)

    def step_noop(self, agent: Any | None = None) -> EnvStepResult:
        self._prev_cam_delta[:] = 0.0
        env_action = self.sim.env.action_space.no_op()
        return self._execute_env_action(env_action, "navigation", False, agent)

    def step_ego_primitive(
        self,
        subtask_id: str,
        mask_profile: str = "navigation",
        mask_enabled: bool = True,
        agent: Any | None = None,
        elapsed_ticks: int = 0,
    ) -> EnvStepResult:
        self._prev_cam_delta[:] = 0.0
        env_action = execute_ego_primitive_action(
            self.sim, subtask_id, self.camera_pose(), elapsed_ticks=elapsed_ticks
        )
        return self._execute_env_action(env_action, mask_profile, mask_enabled, agent)

    def step_scan_explore(
        self,
        elapsed_ticks: int,
        mask_profile: str = "navigation",
        mask_enabled: bool = True,
        agent: Any | None = None,
    ) -> EnvStepResult:
        env_action = self.sim.env.action_space.no_op()
        # Smooth active-perception scan: gentle yaw pan + forward step (4 deg/tick = 80 deg/s)
        env_action["camera"] = np.array([0.0, 4.0], dtype=np.float32)
        if elapsed_ticks % 40 >= 22:
            env_action["forward"] = 1
        return self._execute_env_action(env_action, mask_profile, mask_enabled, agent)

    def execute_tool(self, command: str) -> tuple[bool, str]:
        ok, msg, self._obs, self._info = execute_fallback_command(self.sim, command, self._obs, self._info)
        if ok:
            low_cmd = (command or "").strip().lower()
            if low_cmd.startswith("hotbar:"):
                try:
                    self._selected_hotbar_slot = max(1, min(9, int(low_cmd.split(":", 1)[1].strip())))
                except ValueError:
                    pass
            elif low_cmd.startswith("equip:"):
                for marker in ("hotbar slot ", "hotbar "):
                    if marker in msg.lower():
                        tail = msg.lower().split(marker, 1)[1].split()[0]
                        try:
                            self._selected_hotbar_slot = max(1, min(9, int(tail)))
                            break
                        except ValueError:
                            pass
        return ok, msg

    def held_item(self) -> str:
        return _mc_get_held_item(self._info, selected_slot=self._selected_hotbar_slot)

    def execute_cmd(self, cmd: str, settle_ticks: int = 3) -> EnvStepResult:
        """Execute a raw Minecraft slash command (e.g. ``--init-cmd`` setup) and settle."""
        self._obs, self._info = _run_cmd(self.sim, cmd, settle_ticks=settle_ticks)
        return EnvStepResult(obs=self._obs, frame_rgb=self._frame_from_state())

    def list_available_tools(self) -> list[str]:
        return list_craftable_commands(self._info)

    def format_available_tools(self) -> str:
        return format_craftable_summary(self._info)

    def current_frame(self) -> np.ndarray:
        return self._frame_from_state()

    def current_obs(self) -> Any:
        return self._obs

    def camera_pose(self) -> CameraPose | None:
        return extract_camera_pose(self._info)

    def position_xyz(self) -> tuple[float, float, float] | None:
        return extract_player_pos(self._info)

    def hazard_telemetry(self) -> tuple[float | None, bool, float | None]:
        """Fail-safe extraction of ``(health, in_water, air)`` from MineStudio info."""
        health: float | None = None
        in_water = False
        air: float | None = None
        life_stats = self._info.get("life_stats")
        if isinstance(life_stats, dict):
            raw_hp = life_stats.get("life", life_stats.get("health"))
            if raw_hp is not None:
                try:
                    health = float(np.asarray(raw_hp).reshape(-1)[0])
                except (TypeError, ValueError, IndexError):
                    health = None
            raw_air = life_stats.get("air", life_stats.get("oxygen"))
            if raw_air is not None:
                try:
                    air = float(np.asarray(raw_air).reshape(-1)[0])
                except (TypeError, ValueError, IndexError):
                    air = None
            if life_stats.get("is_in_water") or life_stats.get("in_water"):
                in_water = True
        else:
            raw_hp = self._info.get("life", self._info.get("health"))
            if raw_hp is not None:
                try:
                    health = float(np.asarray(raw_hp).reshape(-1)[0])
                except (TypeError, ValueError, IndexError):
                    health = None
            if self._info.get("is_in_water") or self._info.get("in_water"):
                in_water = True
        return health, in_water, air

    def inventory_counts(self) -> dict[str, int]:
        return dict(_mc_inventory_counts(self._info))

    def inventory_summary(self) -> str:
        return _mc_summarize_inventory(self._info)

    def close(self) -> None:
        self.sim.close()
