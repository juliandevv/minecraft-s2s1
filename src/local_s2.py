"""Local Tactical System 2 (S2) client backed by ``llama-server`` (Qwen3-VL-4B-Instruct).

Designed for the 3-layer S3 (cloud strategic) -> S2 (local tactical) -> S1 (ROCKET-3) split:
- Calls a local OpenAI-compatible ``llama-server`` endpoint over HTTP using stdlib
  ``urllib.request`` (zero extra dependencies inside ``~/venvs/minestudio`` or on ``brick``).
- Uses ``llama.cpp`` zero-overhead ``json_schema`` constrained decoding for guaranteed
  valid JSON and ``subtask_id`` enum compliance.
- Prompts Qwen3-VL in its native ``point_2d: [x, y]`` (0..1000) coordinate convention
  and swaps to ``target_point_yx = [y, x]`` in Python for SAM-2 / ROCKET-3.
"""

from __future__ import annotations

import base64
import io
import json
import time
import urllib.request
from dataclasses import asdict, dataclass, field
from typing import Any

import numpy as np
from PIL import Image


@dataclass
class LocalS2Decision:
    """Drop-in equivalent of ``SpatialSystem2Decision`` with zero external dependencies."""

    observation: str
    prev_outcome: str = "none"
    subtask_id: str = "explore_for"
    interaction_type: str = "none"
    target_label: str = ""
    target_point_yx: list[int] | None = None
    target_bbox_yxyx: list[int] | None = None
    fallback_command: str | None = None
    max_ticks: int = 160

    def model_dump(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class LocalS2Stats:
    calls_total: int = 0
    calls_ok: int = 0
    calls_429: int = 0
    calls_err: int = 0
    input_tokens: int = 0
    output_tokens: int = 0
    latencies_ms: list[float] = field(default_factory=list)
    last_error: str | None = None

    def summary(self) -> dict[str, Any]:
        return {
            "calls_total": self.calls_total,
            "calls_ok": self.calls_ok,
            "calls_429": self.calls_429,
            "calls_err": self.calls_err,
            "input_tokens": self.input_tokens,
            "output_tokens": self.output_tokens,
            "mean_latency_ms": round(float(np.mean(self.latencies_ms)), 1) if self.latencies_ms else None,
            "p95_latency_ms": round(float(np.percentile(self.latencies_ms, 95)), 1) if self.latencies_ms else None,
            "last_error": self.last_error,
        }


def _downscale_jpeg(frame_rgb: np.ndarray, max_dim: int = 512, quality: int = 80) -> bytes:
    img = Image.fromarray(frame_rgb)
    w, h = img.size
    if max(w, h) > max_dim:
        scale = max_dim / float(max(w, h))
        img = img.resize((max(1, int(w * scale)), max(1, int(h * scale))), Image.BILINEAR)
    buf = io.BytesIO()
    img.save(buf, format="JPEG", quality=quality)
    return buf.getvalue()


def parse_qwen_point_xy_to_yx(pt_xy: Any) -> list[int] | None:
    """Convert Qwen3-VL native ``[x, y]`` (0..1000) into harness ``[y, x]`` (0..1000)."""
    if not isinstance(pt_xy, (list, tuple)) or len(pt_xy) != 2:
        return None
    try:
        x = int(round(float(pt_xy[0])))
        y = int(round(float(pt_xy[1])))
    except (TypeError, ValueError):
        return None
    return [max(0, min(1000, y)), max(0, min(1000, x))]


def build_tactical_json_schema(allowed_subtasks: list[str]) -> dict[str, Any]:
    """Build strict JSON schema enforced by ``llama-server`` constrained decoding."""
    return {
        "type": "object",
        "properties": {
            "thought": {"type": "string"},
            "prev_outcome": {
                "type": "string",
                "enum": ["succeeded", "in_progress", "failed", "none"],
            },
            "subtask_id": {
                "type": "string",
                "enum": list(allowed_subtasks),
            },
            "target_label": {"type": "string"},
            "point_2d": {
                "anyOf": [
                    {
                        "type": "array",
                        "items": {"type": "integer"},
                        "minItems": 2,
                        "maxItems": 2,
                    },
                    {"type": "null"},
                ]
            },
            "needs_s3": {"type": "boolean"},
        },
        "required": [
            "thought",
            "prev_outcome",
            "subtask_id",
            "target_label",
            "point_2d",
            "needs_s3",
        ],
        "additionalProperties": False,
    }


class LocalTacticalS2:
    """Fast local tactical S2 (~500 ms) using ``Qwen3-VL-4B-Instruct`` via ``llama-server``."""

    def __init__(
        self,
        base_url: str = "http://127.0.0.1:8080",
        model: str = "Qwen3VL-4B-Instruct-Q4_K_M",
        subtask_catalog: dict[str, Any] | None = None,
        frame_max_dim: int = 512,
        jpeg_quality: int = 80,
        max_tokens: int = 96,
        timeout_sec: float = 10.0,
    ) -> None:
        self.base_url = base_url.rstrip("/")
        self.model = model
        self.subtask_catalog = dict(subtask_catalog or {})
        self.frame_max_dim = int(frame_max_dim)
        self.jpeg_quality = int(jpeg_quality)
        self.max_tokens = int(max_tokens)
        self.timeout_sec = float(timeout_sec)
        self.stats = LocalS2Stats()
        self._fallback_swivel_toggle = False
        self._schema = build_tactical_json_schema(list(self.subtask_catalog.keys()))

    def health_check(self, timeout_sec: float = 2.0) -> bool:
        """Return True if ``llama-server`` responds healthy."""
        try:
            req = urllib.request.Request(f"{self.base_url}/health", method="GET")
            with urllib.request.urlopen(req, timeout=timeout_sec) as resp:
                return resp.status == 200
        except Exception:
            return False

    def _build_prompt(
        self,
        directive: str,
        target_hint: str,
        inventory_summary: str,
        memory_text: str,
        handoff_reason: str,
        ticks_on_subtask: int,
        policy_summary: str,
        proprioception_text: str,
    ) -> str:
        catalog_lines = [
            f'- "{sid}": {spec.description}'
            for sid, spec in self.subtask_catalog.items()
        ]
        catalog_str = "\n".join(catalog_lines)
        hint_line = f"Target hint: {target_hint}\n" if target_hint else ""
        proprio_line = f"Proprioception: {proprioception_text}\n" if proprioception_text else ""
        policy_line = f"S1 telemetry: {policy_summary}\n" if policy_summary else ""
        return (
            f"You are the fast tactical System 2 controller for a Minecraft agent.\n"
            f"Current S3 directive: {directive}\n"
            f"{hint_line}"
            f"Handoff trigger: {handoff_reason} (elapsed={ticks_on_subtask} ticks)\n"
            f"Inventory: {inventory_summary}\n"
            f"{proprio_line}"
            f"{policy_line}"
            f"{memory_text}\n\n"
            f"Allowed subtasks:\n{catalog_str}\n\n"
            f"Rules:\n"
            f"1. Write a concise 1-sentence 'thought' assessing what is visible, whether the target is in range, or if stuck.\n"
            f"2. If already within mining range of the target block/trunk, pick 'acquire_resource' (not 'approach_target').\n"
            f"3. If stuck in leaves/wall, looking steeply up/down, or no target is visible, pick an ego-reposition subtask "
            f"('back_up', 'turn_left', 'turn_right', 'level_pitch', 'look_down') with point_2d=null.\n"
            f"4. For target-directed subtasks, output native 0..1000 point_2d=[x, y] (x=horizontal 0..1000 left->right, "
            f"y=vertical 0..1000 top->bottom) directly on the target in the image.\n"
            f"5. Set needs_s3=true ONLY if the current directive is satisfied, you need crafting/equipping, or you are repeatedly blocked.\n"
            f"Return JSON only."
        )

    def decide(
        self,
        frame_rgb: np.ndarray,
        directive: str,
        target_hint: str = "",
        inventory_summary: str = "empty",
        memory_text: str = "",
        handoff_reason: str = "poll",
        ticks_on_subtask: int = 0,
        policy_summary: str = "",
        proprioception_text: str = "",
    ) -> tuple[LocalS2Decision | None, dict[str, Any]]:
        """Run one local tactical S2 call via ``llama-server``."""
        jpeg_bytes = _downscale_jpeg(frame_rgb, max_dim=self.frame_max_dim, quality=self.jpeg_quality)
        b64 = base64.b64encode(jpeg_bytes).decode("ascii")
        prompt = self._build_prompt(
            directive=directive,
            target_hint=target_hint,
            inventory_summary=inventory_summary,
            memory_text=memory_text,
            handoff_reason=handoff_reason,
            ticks_on_subtask=ticks_on_subtask,
            policy_summary=policy_summary,
            proprioception_text=proprioception_text,
        )

        payload = {
            "model": self.model,
            "temperature": 0.0,
            "max_tokens": self.max_tokens,
            "cache_prompt": False,
            "response_format": {
                "type": "json_schema",
                "json_schema": {
                    "name": "tactical_s2_decision",
                    "strict": True,
                    "schema": self._schema,
                },
            },
            "messages": [
                {
                    "role": "user",
                    "content": [
                        {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{b64}"}},
                        {"type": "text", "text": prompt},
                    ],
                }
            ],
        }

        body = json.dumps(payload).encode("utf-8")
        req = urllib.request.Request(
            f"{self.base_url}/v1/chat/completions",
            data=body,
            headers={"Content-Type": "application/json"},
            method="POST",
        )

        self.stats.calls_total += 1
        t0 = time.perf_counter()
        try:
            with urllib.request.urlopen(req, timeout=self.timeout_sec) as resp:
                raw_resp = json.loads(resp.read().decode("utf-8"))
            dt_ms = (time.perf_counter() - t0) * 1e3
            self.stats.latencies_ms.append(dt_ms)

            usage = raw_resp.get("usage") or {}
            in_tok = int(usage.get("prompt_tokens", 0) or 0)
            out_tok = int(usage.get("completion_tokens", 0) or 0)
            self.stats.input_tokens += in_tok
            self.stats.output_tokens += out_tok

            content = raw_resp["choices"][0]["message"]["content"]
            parsed = json.loads(content)

            subtask_id = str(parsed.get("subtask_id", "explore_for"))
            if subtask_id not in self.subtask_catalog:
                subtask_id = "explore_for"
            spec = self.subtask_catalog[subtask_id]

            # Swap Qwen3-VL native [x, y] -> harness [y, x]
            point_yx = parse_qwen_point_xy_to_yx(parsed.get("point_2d"))
            if spec.requires_target_mask and point_yx is None:
                self._fallback_swivel_toggle = not self._fallback_swivel_toggle
                point_yx = [480, 120] if self._fallback_swivel_toggle else [480, 880]
            elif not spec.requires_target_mask:
                point_yx = None

            prev_outcome = str(parsed.get("prev_outcome", "none"))
            if prev_outcome not in ("succeeded", "in_progress", "failed", "none"):
                prev_outcome = "none"

            decision = LocalS2Decision(
                observation=str(parsed.get("thought", "")).strip() or "tactical update",
                prev_outcome=prev_outcome,
                subtask_id=subtask_id,
                interaction_type=spec.interaction_type,
                target_label=str(parsed.get("target_label", "")).strip(),
                target_point_yx=point_yx,
                target_bbox_yxyx=None,
                fallback_command=None,
                max_ticks=spec.default_budget_ticks,
            )

            self.stats.calls_ok += 1
            return decision, {
                "latency_ms": round(dt_ms, 1),
                "input_tokens": in_tok,
                "output_tokens": out_tok,
                "jpeg_bytes": len(jpeg_bytes),
                "needs_s3": bool(parsed.get("needs_s3", False)),
                "raw_point_xy": parsed.get("point_2d"),
            }
        except Exception as exc:
            dt_ms = (time.perf_counter() - t0) * 1e3
            err_str = f"{type(exc).__name__}: {exc}"
            self.stats.last_error = err_str[:300]
            self.stats.calls_err += 1
            return None, {"error": err_str[:200], "latency_ms": round(dt_ms, 1)}
