"""Thin STEVE-1 System 1 adapter implementing ``ActionAgent`` for A/B comparison."""

from __future__ import annotations

import socket
from typing import Any

import numpy as np
import torch
import urllib3.util.connection as urllib3_cn

from harness.interfaces import GoalSpec, PolicyContext
from harness.subtasks import get_subtask

from .masking import resize_rgb


def _force_ipv4() -> None:
    urllib3_cn.allowed_gai_family = lambda: socket.AF_INET


def _resolve_amp_dtype(dtype_name: str | None) -> torch.dtype | None:
    if not dtype_name:
        return None
    key = dtype_name.lower().strip()
    if key == "bf16":
        return torch.bfloat16
    if key == "fp16":
        return torch.float16
    if key in ("fp32", "float32", "none"):
        return None
    raise ValueError(f"Unsupported dtype: {dtype_name}")


class Steve1Agent:
    """``ActionAgent`` wrapper around MineStudio's ``SteveOnePolicy``."""

    def __init__(
        self,
        checkpoint: str = "CraftJarvis/MineStudio_STEVE-1.official",
        device: str = "cuda",
        dtype: str = "bf16",
        cfg_lambda: float = 3.5,
        skill_cfg_map: dict[str, float] | None = None,
        reset_memory_on_goal: bool = False,
        obs_size: tuple[int, int] = (128, 128),
    ) -> None:
        _force_ipv4()
        from minestudio.models import SteveOnePolicy

        self.device = torch.device(device)
        self.amp_dtype = _resolve_amp_dtype(dtype) if self.device.type == "cuda" else None
        self.cfg_lambda = float(cfg_lambda)
        self.skill_cfg_map = dict(skill_cfg_map or {})
        self.reset_memory_on_goal = reset_memory_on_goal
        self.obs_size = (int(obs_size[0]), int(obs_size[1]))

        self.model = SteveOnePolicy.from_pretrained(checkpoint).to(self.device).eval()
        self._embed_cache: dict[str, dict[str, Any]] = {}
        self._condition: dict[str, Any] | None = None
        self._memory: Any = None
        self.active_goal: GoalSpec | None = None
        self.has_target_mask: bool = False
        self.reset()

    def _get_condition(self, prompt: str) -> dict[str, Any]:
        if prompt not in self._embed_cache:
            scale = float(self.skill_cfg_map.get(prompt, self.cfg_lambda))
            with torch.inference_mode():
                self._embed_cache[prompt] = self.model.prepare_condition({"cond_scale": scale, "text": prompt})
        return self._embed_cache[prompt]

    def reset(self) -> None:
        self._condition = self._get_condition("chop trees")
        with torch.inference_mode():
            self._memory = self.model.initial_state(self._condition, batch_size=1)
        self.active_goal = None

    def set_goal(self, goal: GoalSpec) -> None:
        self.active_goal = goal
        spec = get_subtask(goal.skill_id)
        prompt = goal.metadata.get("steve1_prompt") or spec.fallback_text_prompt
        self._condition = self._get_condition(prompt)
        if self.reset_memory_on_goal:
            with torch.inference_mode():
                self._memory = self.model.initial_state(self._condition, batch_size=1)

    def record_env_action(self, env_action: dict[str, Any]) -> None:
        return None

    def act(self, obs: Any) -> tuple[dict[str, np.ndarray], PolicyContext]:
        img_np = obs["image"] if isinstance(obs, dict) else obs
        img_rsz = resize_rgb(img_np, self.obs_size)
        img_t = torch.from_numpy(img_rsz).to(self.device, non_blocking=True).unsqueeze(0).unsqueeze(0)

        with torch.inference_mode():
            if self.amp_dtype is not None:
                with torch.amp.autocast("cuda", dtype=self.amp_dtype):
                    latents, self._memory = self.model(self._condition, input={"image": img_t}, state_in=self._memory)
            else:
                latents, self._memory = self.model(self._condition, input={"image": img_t}, state_in=self._memory)
            action_t = self.model.pi_head.sample(latents["pi_logits"], deterministic=False)
            if self.device.type == "cuda":
                torch.cuda.synchronize(self.device)

        action = {k: v[0, 0].detach().cpu().numpy() for k, v in action_t.items()}
        return action, PolicyContext()
