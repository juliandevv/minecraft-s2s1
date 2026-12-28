"""OpenHA ``Motion_policy-2509`` System 1 backend implementing ``ActionAgent``.

Wraps ``CraftJarvis/Minecraft-Motion_policy-2509`` (256-tick Transformer-XL +
ImpalaCNN conditioned on 512-dim MineCLIP motion text embeddings).

Key details matched verbatim to CraftJarvis/OpenHA:
- Input image resized to ``128x128`` RGB ``uint8`` (scaled by ``1/255`` inside
  ``ImgPreprocessing``).
- Motion text normalized via ``Motion:`` prefix stripping, ``", " -> ","``, and
  ``" / " -> "/"`` (matching ``openagents/agents/openha.py``).
- MineCLIP text encoding is cached in ``set_goal()`` (with an in-memory LRU dict)
  so ``act(obs)`` runs only the fast ImpalaCNN + Transformer-XL policy head at
  20–50+ Hz.
"""

from __future__ import annotations

from copy import deepcopy
import os
import re
import socket
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from einops import rearrange, repeat
from huggingface_hub import PyTorchModelHubMixin
from minestudio.models.base_policy import MinePolicy
from minestudio.utils.mineclip_lib.mineclip import MineCLIP
from minestudio.utils.vpt_lib.impala_cnn import ImpalaCNN
from minestudio.utils.vpt_lib.util import FanInInitReLULayer, ResidualRecurrentBlocks

from harness.interfaces import GoalSpec, PolicyContext

from .masking import resize_rgb

_MOTION_PATTERN = re.compile(r"Motion:\s*(.+?)(?=\n|$)", re.IGNORECASE)


def normalize_motion_instruction(raw: str | None) -> str:
    """Extract and normalize an OpenHA ``Motion: ...`` string for MineCLIP.

    Matches ``OpenHA.get_motion_instruction``:
    - Extracts payload after ``Motion:`` if present, otherwise uses raw text.
    - Replaces ``", "`` with ``","`` and ``" / "`` with ``"/"``.
    - Falls back to ``"none"`` if empty.
    """
    text = (raw or "").strip()
    if not text:
        return "none"
    m = _MOTION_PATTERN.search(text)
    motion = m.group(1).strip() if m else text.splitlines()[0].strip()
    if not motion:
        return "none"
    motion = motion.replace(", ", ",")
    motion = motion.replace(" / ", "/")
    return motion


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


def _force_ipv4_socket() -> Any:
    """Temporarily force IPv4 for HuggingFace downloads (avoids WSL2 IPv6 CDN stalls)."""
    orig = socket.getaddrinfo

    def _ipv4_getaddrinfo(host: Any, port: Any, family: int = 0, type: int = 0, proto: int = 0, flags: int = 0) -> Any:
        return orig(host, port, socket.AF_INET, type, proto, flags)

    socket.getaddrinfo = _ipv4_getaddrinfo  # type: ignore[assignment]
    return orig


class _ImgPreprocessing(nn.Module):
    def __init__(self, img_statistics: str | None = None, scale_img: bool = True) -> None:
        super().__init__()
        self.img_mean = None
        if img_statistics is not None:
            stats = dict(**np.load(img_statistics))
            self.img_mean = nn.Parameter(torch.Tensor(stats["mean"]), requires_grad=False)
            self.img_std = nn.Parameter(torch.Tensor(stats["std"]), requires_grad=False)
        else:
            self.ob_scale = 255.0 if scale_img else 1.0

    def forward(self, img: torch.Tensor) -> torch.Tensor:
        if self.img_mean is not None:
            return (img - self.img_mean) / self.img_std
        return img / self.ob_scale


class _ImgObsProcess(nn.Module):
    def __init__(
        self,
        cnn_outsize: int,
        output_size: int,
        dense_init_norm_kwargs: dict[str, Any] | None = None,
        init_norm_kwargs: dict[str, Any] | None = None,
        **kwargs: Any,
    ) -> None:
        super().__init__()
        dense_kw = dense_init_norm_kwargs or {}
        init_kw = init_norm_kwargs or {}
        self.cnn = ImpalaCNN(
            outsize=cnn_outsize,
            init_norm_kwargs=init_kw,
            dense_init_norm_kwargs=dense_kw,
            **kwargs,
        )
        self.linear = FanInInitReLULayer(
            cnn_outsize,
            output_size,
            layer_type="linear",
            **dense_kw,
        )

    def forward(self, img: torch.Tensor) -> torch.Tensor:
        return self.linear(self.cnn(img))


class _MinecraftMotionNet(nn.Module):
    def __init__(
        self,
        recurrence_type: str = "transformer",
        impala_width: int = 4,
        impala_chans: tuple[int, ...] = (16, 32, 32),
        obs_processing_width: int = 256,
        hidsize: int = 1024,
        single_output: bool = False,
        img_shape: list[int] | tuple[int, ...] | None = None,
        scale_input_img: bool = True,
        only_img_input: bool = True,
        init_norm_kwargs: dict[str, Any] | None = None,
        impala_kwargs: dict[str, Any] | None = None,
        input_shape: Any = None,
        active_reward_monitors: dict[str, Any] | None = None,
        img_statistics: str | None = None,
        first_conv_norm: bool = False,
        diff_mlp_embedding: bool = False,
        attention_mask_style: str = "clipped_causal",
        attention_heads: int = 8,
        attention_memory_size: int = 256,
        use_pointwise_layer: bool = True,
        pointwise_ratio: int = 4,
        pointwise_use_activation: bool = False,
        n_recurrence_layers: int = 4,
        recurrence_is_residual: bool = True,
        timesteps: int | None = 10,
        use_pre_lstm_ln: bool = False,
        mineclip_embed_dim: int = 512,
        **unused_kwargs: Any,
    ) -> None:
        super().__init__()
        self.single_output = single_output
        self.hidsize = hidsize
        chans = tuple(int(impala_width * c) for c in impala_chans)

        init_kw = dict(init_norm_kwargs or {})
        dense_kw = deepcopy(init_kw)
        if dense_kw.get("group_norm_groups", None) is not None:
            dense_kw.pop("group_norm_groups", None)
            dense_kw["layer_norm"] = True
        if dense_kw.get("batch_norm", False):
            dense_kw.pop("batch_norm", False)
            dense_kw["layer_norm"] = True

        self.img_preprocess = _ImgPreprocessing(img_statistics=img_statistics, scale_img=scale_input_img)
        self.img_process = _ImgObsProcess(
            cnn_outsize=256,
            output_size=hidsize,
            inshape=img_shape,
            chans=chans,
            nblock=2,
            dense_init_norm_kwargs=dense_kw,
            init_norm_kwargs=init_kw,
            first_conv_norm=first_conv_norm,
            **(impala_kwargs or {}),
        )
        self.pre_lstm_ln = nn.LayerNorm(hidsize) if use_pre_lstm_ln else None
        self.diff_obs_process = None
        self.recurrence_type = recurrence_type
        self.recurrent_layer = ResidualRecurrentBlocks(
            hidsize=hidsize,
            timesteps=timesteps,
            recurrence_type=recurrence_type,
            is_residual=recurrence_is_residual,
            use_pointwise_layer=use_pointwise_layer,
            pointwise_ratio=pointwise_ratio,
            pointwise_use_activation=pointwise_use_activation,
            attention_mask_style=attention_mask_style,
            attention_heads=attention_heads,
            attention_memory_size=attention_memory_size,
            n_block=n_recurrence_layers,
        )
        self.lastlayer = FanInInitReLULayer(hidsize, hidsize, layer_type="linear", **dense_kw)
        self.final_ln = nn.LayerNorm(hidsize)
        self.mineclip_embed_linear = nn.Linear(mineclip_embed_dim, hidsize)

    def forward(
        self,
        ob: dict[str, torch.Tensor],
        state_in: list[torch.Tensor] | None,
        context: dict[str, torch.Tensor],
    ) -> tuple[Any, list[torch.Tensor] | None]:
        b, t = ob["img"].shape[:2]
        first = context["first"].bool()

        x = self.img_preprocess(ob["img"])
        x = self.img_process(x)

        mineclip_embed = ob["mineclip_embed"].reshape(b * t, -1)
        mineclip_embed = self.mineclip_embed_linear(mineclip_embed).reshape(b, t, -1)
        x = x + mineclip_embed

        if self.pre_lstm_ln is not None:
            x = self.pre_lstm_ln(x)

        if self.recurrent_layer is not None:
            x, state_out = self.recurrent_layer(x, first, state_in)
        else:
            state_out = state_in

        x = F.relu(x, inplace=False)
        x = self.lastlayer(x)
        x = self.final_ln(x)
        if self.single_output:
            return x, state_out
        return (x, x), state_out

    def initial_state(self, batchsize: int) -> list[torch.Tensor] | None:
        if self.recurrent_layer is not None:
            return self.recurrent_layer.initial_state(batchsize)
        return None


class MotionPolicy(MinePolicy, PyTorchModelHubMixin):
    """Exact HuggingFace-compatible ``CraftJarvis/Minecraft-Motion_policy-2509`` model."""

    def __init__(
        self,
        policy_kwargs: dict[str, Any],
        mineclip_kwargs: dict[str, Any],
        action_space: Any = None,
        freeze_mineclip: bool = False,
        **kwargs: Any,
    ) -> None:
        super().__init__(hiddim=policy_kwargs["hidsize"], action_space=action_space, **kwargs)
        self.net = _MinecraftMotionNet(**policy_kwargs)
        self.mineclip = MineCLIP(**mineclip_kwargs)
        self.condition_scale = mineclip_kwargs.get("condition_scale", 0.0)
        if freeze_mineclip:
            for param in self.mineclip.parameters():
                param.requires_grad = False

    def encode_motion(self, motion: str | list[list[str]]) -> torch.Tensor:
        if isinstance(motion, str):
            motion_list = [motion]
            b, t = 1, 1
        else:
            b = len(motion)
            t = len(motion[0])
            motion_list = [motion[i][j] for i in range(b) for j in range(t)]
        motion_list = ["" if x is None else x for x in motion_list]
        text_embeds = self.mineclip.encode_text(motion_list)
        return text_embeds.reshape(b, t, -1)

    def forward(
        self,
        input: dict[str, Any],
        state_in: list[torch.Tensor] | None = None,
    ) -> tuple[dict[str, Any], list[torch.Tensor] | None]:
        mineclip_embeds = self.encode_motion(input["motion"])
        return self.forward_with_cached_embed(
            image=input["image"],
            mineclip_embed=mineclip_embeds,
            state_in=state_in,
        )

    def forward_with_cached_embed(
        self,
        image: torch.Tensor,
        mineclip_embed: torch.Tensor,
        state_in: list[torch.Tensor] | None = None,
    ) -> tuple[dict[str, Any], list[torch.Tensor] | None]:
        b, t = image.shape[:2]
        if state_in is None:
            state_in = self.initial_state(b)
        dummy_first = torch.zeros((b, t), dtype=torch.bool, device=image.device)
        if image.shape[-1] != 3:
            image = rearrange(image, "b t c h w -> b t h w c")
        if image.dtype == torch.uint8:
            image = image.float()
        elif image.dtype != torch.float32:
            image = image.float()

        (pi_latent, vf_latent), state_out = self.net(
            ob={"img": image, "mineclip_embed": mineclip_embed},
            context={"first": dummy_first},
            state_in=state_in,
        )
        pi_logits = self.pi_head(pi_latent)
        vpred = self.value_head(vf_latent)
        return {"pi_logits": pi_logits, "vpred": vpred}, state_out

    def initial_state(self, batch_size: int | None = None) -> list[torch.Tensor] | None:
        return self.net.initial_state(batch_size or 1)

    @property
    def device(self) -> torch.device:
        return next(self.parameters()).device


class MotionAgent:
    """``ActionAgent`` wrapper around ``CraftJarvis/Minecraft-Motion_policy-2509``."""

    def __init__(
        self,
        repo_id: str = "CraftJarvis/Minecraft-Motion_policy-2509",
        checkpoint_path: str | Path | None = None,
        device: str = "cuda",
        dtype: str = "bf16",
        deterministic: bool = False,
        reset_memory_on_goal: bool = False,
        reset_memory_on_motion_change: bool = True,
        obs_size: tuple[int, int] = (128, 128),
        temperature: float = 1.0,
        top_p: float | None = None,
    ) -> None:
        self.repo_id = repo_id
        self.device = torch.device(device)
        self.amp_dtype = _resolve_amp_dtype(dtype) if self.device.type == "cuda" else None
        self.deterministic = bool(deterministic)
        self.reset_memory_on_goal = bool(reset_memory_on_goal)
        self.reset_memory_on_motion_change = bool(reset_memory_on_motion_change)
        self.obs_size = (int(obs_size[0]), int(obs_size[1]))
        self.temperature = float(temperature)
        self.top_p = float(top_p) if top_p is not None else None

        os.environ.setdefault("HF_HUB_DISABLE_XET", "1")
        orig_gai = _force_ipv4_socket()
        try:
            source = str(checkpoint_path) if checkpoint_path else repo_id
            self.policy: MotionPolicy = MotionPolicy.from_pretrained(source).to(self.device).eval()
        finally:
            socket.getaddrinfo = orig_gai

        self._state_in: list[torch.Tensor] | None = None
        self._embed_cache: dict[str, torch.Tensor] = {}
        self._cached_embed: torch.Tensor | None = None
        self.active_goal: GoalSpec | None = None
        self.active_motion: str = "none"
        self.has_target_mask: bool = False
        self.last_mask_area_frac: float = 0.0
        self.reset()

    def _encode_motion_cached(self, motion_str: str) -> torch.Tensor:
        cached = self._embed_cache.get(motion_str)
        if cached is not None:
            return cached
        with torch.inference_mode():
            embed = self.policy.encode_motion(motion_str).to(self.device)
        if len(self._embed_cache) > 512:
            self._embed_cache.clear()
        self._embed_cache[motion_str] = embed
        return embed

    def reset(self) -> None:
        with torch.inference_mode():
            self._state_in = self.policy.initial_state(batch_size=1)
        self.active_goal = None
        self.active_motion = "none"
        self._cached_embed = self._encode_motion_cached("none")

    def set_goal(self, goal: GoalSpec) -> None:
        self.active_goal = goal
        raw_motion = (goal.metadata or {}).get("motion") or goal.instruction or "none"
        motion_str = normalize_motion_instruction(str(raw_motion))
        motion_changed = motion_str != self.active_motion
        self.active_motion = motion_str
        self._cached_embed = self._encode_motion_cached(motion_str)
        if self.reset_memory_on_goal or (self.reset_memory_on_motion_change and motion_changed):
            with torch.inference_mode():
                self._state_in = self.policy.initial_state(batch_size=1)

    def act(self, obs: Any) -> tuple[dict[str, np.ndarray], PolicyContext]:
        img_np = obs["image"] if isinstance(obs, dict) else obs
        img_128 = resize_rgb(img_np, self.obs_size)
        img_t = torch.from_numpy(img_128).to(self.device, non_blocking=True).unsqueeze(0).unsqueeze(0)

        if self._cached_embed is None:
            self._cached_embed = self._encode_motion_cached("none")

        with torch.inference_mode():
            if self.amp_dtype is not None:
                with torch.amp.autocast("cuda", dtype=self.amp_dtype):
                    latents, self._state_in = self.policy.forward_with_cached_embed(
                        image=img_t,
                        mineclip_embed=self._cached_embed,
                        state_in=self._state_in,
                    )
            else:
                latents, self._state_in = self.policy.forward_with_cached_embed(
                    image=img_t,
                    mineclip_embed=self._cached_embed,
                    state_in=self._state_in,
                )

            logits = latents["pi_logits"]
            if not self.deterministic and (
                self.temperature != 1.0 or (self.top_p is not None and 0.0 < self.top_p < 1.0)
            ):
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
        return action, PolicyContext(value=vpred)
