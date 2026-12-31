"""ROCKET-3 System 1 backend implementing the portable ``ActionAgent`` protocol."""

from __future__ import annotations

import socket
from pathlib import Path
from typing import Any

import numpy as np
import torch
import urllib3.util.connection as urllib3_cn

from harness.interfaces import GoalSpec, PolicyContext
from harness.subtasks import resolve_interaction_id

from .masking import generate_goal_mask, resize_mask, resize_rgb, resolve_sam2_max_area_frac
from .rocket3_policy import BINARY_ACTION_KEYS, RocketPolicy, load_rocket3_policy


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


class Rocket3Agent:
    """``ActionAgent`` wrapper around ``CraftJarvis/ROCKET-3-1.5x``."""

    def __init__(
        self,
        repo_id: str = "CraftJarvis/ROCKET-3-1.5x",
        filename: str = "rocket3.ckpt",
        checkpoint_path: str | Path | None = None,
        device: str = "cuda",
        dtype: str = "bf16",
        deterministic: bool = False,
        reset_memory_on_goal: bool = False,
        obs_size: tuple[int, int] = (224, 224),
        use_sam2: bool = False,
        cache_goal_encoding: bool = True,
        temperature: float = 1.0,
        top_p: float | None = None,
    ) -> None:
        self.repo_id = repo_id
        self.filename = filename
        self.device = torch.device(device)
        self.amp_dtype = _resolve_amp_dtype(dtype) if self.device.type == "cuda" else None
        self.deterministic = deterministic
        self.reset_memory_on_goal = reset_memory_on_goal
        self.obs_size = (int(obs_size[0]), int(obs_size[1]))
        self.use_sam2 = use_sam2
        self.cache_goal_encoding = cache_goal_encoding
        self.temperature = float(temperature)
        self.top_p = float(top_p) if top_p is not None else None

        if checkpoint_path is not None and Path(checkpoint_path).is_file():
            resolved_ckpt = str(Path(checkpoint_path).expanduser().resolve())
        else:
            _force_ipv4()
            from huggingface_hub import hf_hub_download

            resolved_ckpt = hf_hub_download(repo_id=repo_id, filename=filename)

        self.checkpoint_path = resolved_ckpt
        self.policy: RocketPolicy = load_rocket3_policy(resolved_ckpt).to(self.device).eval()

        self._state_in: list[torch.Tensor] | None = None
        self._goal_image_t: torch.Tensor | None = None
        self._goal_mask_t: torch.Tensor | None = None
        self._goal_obj_id_t: torch.Tensor | None = None
        self._cached_goal_patches: torch.Tensor | None = None
        self._zero_long = torch.zeros((1, 1), dtype=torch.long, device=self.device)
        self._one_long = torch.ones((1, 1), dtype=torch.long, device=self.device)
        self._env_prev_action: dict[str, torch.Tensor] | None = None
        self._prev_action_dropout_t: torch.Tensor = torch.ones((1, 1), dtype=torch.float32, device=self.device)
        self.active_goal: GoalSpec | None = None
        self.has_target_mask: bool = False
        self.last_mask_area_frac: float = 0.0
        self.last_goal_mask: np.ndarray | None = None
        self.last_goal_image: np.ndarray | None = None
        self.reset()

    def _compute_goal_cache(self) -> None:
        if not self.cache_goal_encoding or self._goal_image_t is None or self._goal_mask_t is None:
            self._cached_goal_patches = None
            return
        cross_view = {
            "cross_view_image": self._goal_image_t,
            "cross_view_obj_mask": self._goal_mask_t,
        }
        with torch.inference_mode():
            if self.amp_dtype is not None:
                with torch.amp.autocast("cuda", dtype=self.amp_dtype):
                    self._cached_goal_patches = self.policy.encode_goal_patches(cross_view)
            else:
                self._cached_goal_patches = self.policy.encode_goal_patches(cross_view)

    def _zero_prev_action(self) -> dict[str, torch.Tensor]:
        action: dict[str, torch.Tensor] = {
            key.replace("_", "."): self._zero_long
            for key in BINARY_ACTION_KEYS
        }
        action["camera"] = torch.zeros((1, 1, 2), dtype=torch.float32, device=self.device)
        return action

    def _set_blank_goal(self) -> None:
        h, w = self.obs_size
        self._goal_image_t = torch.zeros((1, 1, h, w, 3), dtype=torch.uint8, device=self.device)
        self._goal_mask_t = torch.zeros((1, 1, h, w), dtype=torch.uint8, device=self.device)
        self._goal_obj_id_t = torch.tensor([[-1]], dtype=torch.long, device=self.device)
        self.has_target_mask = False
        self.last_mask_area_frac = 0.0
        self.last_goal_mask = None
        self.last_goal_image = None
        self._compute_goal_cache()

    def reset(self) -> None:
        with torch.inference_mode():
            self._state_in = self.policy.initial_state(batch_size=1)
        self._env_prev_action = self._zero_prev_action()
        self._set_blank_goal()
        self.active_goal = None

    def record_env_action(self, env_action: dict[str, Any]) -> None:
        """Update ``env_prev_action`` from the executed MineStudio env action dict."""
        if not self.policy.use_prev_action:
            return
        if self._env_prev_action is None:
            self._env_prev_action = self._zero_prev_action()
        cam = env_action.get("camera", [0.0, 0.0])
        cam_arr = np.asarray(cam, dtype=np.float32).reshape(1, 1, 2)
        self._env_prev_action["camera"] = torch.from_numpy(cam_arr).to(self.device, non_blocking=True)
        for key in BINARY_ACTION_KEYS:
            env_key = key.replace("_", ".")
            val = int(np.asarray(env_action.get(env_key, 0)).item())
            self._env_prev_action[env_key] = self._one_long if val != 0 else self._zero_long

    def set_goal(self, goal: GoalSpec) -> None:
        self.active_goal = goal
        obj_id = resolve_interaction_id(goal.interaction_type, goal.skill_id)
        h, w = self.obs_size

        if obj_id == -1:
            self._set_blank_goal()
        else:
            if goal.goal_image is not None:
                goal_img_np = resize_rgb(goal.goal_image, (h, w))
            else:
                goal_img_np = np.zeros((h, w, 3), dtype=np.uint8)

            if goal.goal_mask is not None:
                goal_mask_np = resize_mask(goal.goal_mask, (h, w))
            else:
                # Pass native aspect-ratio goal_image to generate_goal_mask so SAM-2 runs before 224x224 resize
                mask_src_img = goal.goal_image if goal.goal_image is not None else goal_img_np
                target_label = str((goal.metadata or {}).get("target_label", ""))
                max_area = resolve_sam2_max_area_frac(goal.skill_id, target_label)
                goal_mask_np = generate_goal_mask(
                    mask_src_img,
                    target_point_yx=goal.target_point_yx,
                    target_bbox_yxyx=goal.target_bbox_yxyx,
                    out_size=(h, w),
                    use_sam2=self.use_sam2,
                    max_area_frac=max_area,
                )

            self._goal_image_t = (
                torch.from_numpy(goal_img_np).to(self.device, non_blocking=True).unsqueeze(0).unsqueeze(0)
            )
            self._goal_mask_t = (
                torch.from_numpy(goal_mask_np).to(self.device, non_blocking=True).unsqueeze(0).unsqueeze(0)
            )
            self._goal_obj_id_t = torch.tensor([[obj_id]], dtype=torch.long, device=self.device)
            self.has_target_mask = bool(goal_mask_np.sum() > 0)
            self.last_mask_area_frac = float(goal_mask_np.mean())
            self.last_goal_mask = goal_mask_np.copy()
            self.last_goal_image = goal.goal_image.copy() if goal.goal_image is not None else goal_img_np.copy()
            self._compute_goal_cache()

        if self.reset_memory_on_goal:
            with torch.inference_mode():
                self._state_in = self.policy.initial_state(batch_size=1)
            self._env_prev_action = self._zero_prev_action()

    def act(self, obs: Any) -> tuple[dict[str, np.ndarray], PolicyContext]:
        img_np = obs["image"] if isinstance(obs, dict) else obs
        img_224 = resize_rgb(img_np, self.obs_size)
        img_t = torch.from_numpy(img_224).to(self.device, non_blocking=True).unsqueeze(0).unsqueeze(0)

        model_input: dict[str, Any] = {
            "image": img_t,
            "cross_view": {
                "cross_view_image": self._goal_image_t,
                "cross_view_obj_mask": self._goal_mask_t,
                "cross_view_obj_id": self._goal_obj_id_t,
            },
        }
        if self.policy.use_prev_action:
            if isinstance(obs, dict) and "env_prev_action" in obs:
                self.record_env_action(obs["env_prev_action"])
            model_input["env_prev_action"] = self._env_prev_action
            model_input["prev_action_dropout"] = self._prev_action_dropout_t

        with torch.inference_mode():
            if self.amp_dtype is not None:
                with torch.amp.autocast("cuda", dtype=self.amp_dtype):
                    latents, self._state_in = self.policy(
                        input=model_input,
                        state_in=self._state_in,
                        cached_goal_patches=self._cached_goal_patches,
                    )
            else:
                latents, self._state_in = self.policy(
                    input=model_input,
                    state_in=self._state_in,
                    cached_goal_patches=self._cached_goal_patches,
                )

            logits = latents["pi_logits"]
            if not self.deterministic and (self.temperature != 1.0 or (self.top_p is not None and 0.0 < self.top_p < 1.0)):
                scaled: dict[str, torch.Tensor] = {}
                for k, v in logits.items():
                    lv = v.float() / max(1e-4, self.temperature)
                    if self.top_p is not None and 0.0 < self.top_p < 1.0:
                        sorted_logits, sorted_idx = torch.sort(lv, descending=True, dim=-1)
                        cum_probs = torch.cumsum(torch.softmax(sorted_logits, dim=-1), dim=-1)
                        remove = cum_probs > self.top_p
                        remove[..., 1:] = remove[..., :-1].clone()
                        remove[..., 0] = False
                        sorted_logits = sorted_logits.masked_fill(remove, float("-inf"))
                        lv = torch.full_like(lv, float("-inf")).scatter(-1, sorted_idx, sorted_logits)
                    scaled[k] = lv
                logits = scaled
            action_t = self.policy.pi_head.sample(logits, deterministic=self.deterministic)
            if self.device.type == "cuda":
                torch.cuda.synchronize(self.device)

        action = {k: v[0, 0].detach().cpu().numpy() for k, v in action_t.items()}
        vpred = float(latents["vpred"][0, 0, 0].float().item())
        visibility = float(torch.sigmoid(latents["exist"][0, 0, 0].float()).item())
        point_vals = latents["point"][0, 0].float().tolist()
        bbox_vals = latents["bbox"][0, 0].float().tolist()

        ctx = PolicyContext(
            value=vpred,
            visibility=visibility,
            target_point=(float(point_vals[0]), float(point_vals[1])),
            target_bbox=(
                float(bbox_vals[0]),
                float(bbox_vals[1]),
                float(bbox_vals[2]),
                float(bbox_vals[3]),
            ),
        )
        return action, ctx
