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
import re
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


def _parse_or_salvage_json(
    content: str,
    allowed_subtasks: set[str],
) -> tuple[dict[str, Any] | None, bool]:
    """Parse JSON response, or salvage partial fields if output was truncated at ``max_tokens``.

    Returns ``(parsed_dict_or_none, was_salvaged)``.
    """
    text = (content or "").strip()
    if not text:
        return None, False
    try:
        obj = json.loads(text)
        if isinstance(obj, dict):
            return obj, False
    except json.JSONDecodeError:
        pass

    # Salvage already-emitted fields from truncated JSON
    m_sub = re.search(r'"subtask_id"\s*:\s*"([^"]+)"', text)
    if not m_sub:
        return None, False
    subtask_id = m_sub.group(1).strip()
    if allowed_subtasks and subtask_id not in allowed_subtasks:
        return None, False

    m_thought = re.search(r'"thought"\s*:\s*"([^"]*)', text)
    m_prev = re.search(r'"prev_outcome"\s*:\s*"([^"]+)"', text)
    m_label = re.search(r'"target_label"\s*:\s*"([^"]*)', text)
    m_pt = re.search(r'"point_2d"\s*:\s*\[\s*(-?\d+(?:\.\d+)?)\s*,\s*(-?\d+(?:\.\d+)?)\s*\]', text)
    m_s3 = re.search(r'"needs_s3"\s*:\s*(true|false)', text, flags=re.IGNORECASE)

    point_2d: list[int] | None = None
    if m_pt:
        try:
            point_2d = [int(round(float(m_pt.group(1)))), int(round(float(m_pt.group(2))))]
        except ValueError:
            point_2d = None

    salvaged: dict[str, Any] = {
        "thought": (m_thought.group(1).strip() if m_thought else "salvaged truncated reply"),
        "prev_outcome": (m_prev.group(1).strip() if m_prev else "none"),
        "subtask_id": subtask_id,
        "target_label": (m_label.group(1).strip() if m_label else ""),
        "point_2d": point_2d,
        "needs_s3": bool(m_s3 and m_s3.group(1).lower() == "true"),
    }
    return salvaged, True


class LocalTacticalS2:
    """Fast local tactical S2 (~500 ms) using ``Qwen3-VL-4B-Instruct`` via ``llama-server``."""

    def __init__(
        self,
        base_url: str = "http://127.0.0.1:8080",
        model: str = "Qwen3VL-4B-Instruct-Q4_K_M",
        subtask_catalog: dict[str, Any] | None = None,
        frame_max_dim: int = 512,
        jpeg_quality: int = 80,
        max_tokens: int = 144,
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
        self._system_prompt = self._build_system_prompt()

    def _build_system_prompt(self) -> str:
        ids = ", ".join(self.subtask_catalog.keys())
        ego_ids = [sid for sid, spec in self.subtask_catalog.items() if getattr(spec, "is_ego_primitive", False)]
        ego_str = "/".join(ego_ids) if ego_ids else "explore_for"
        return (
            "You are a fast Minecraft tactical S2 controller. Output compact JSON only.\n"
            f"Subtasks: {ids}.\n"
            "Rules:\n"
            "1. thought: <=8 words.\n"
            "2. In mining range of target -> acquire_resource (not approach_target).\n"
            "3. Digging down/mining stone & pitch<+30deg -> look_down (point_2d=null); once pitch>=+30deg -> acquire_resource on ground/stone.\n"
            f"4. Stuck/occluded/no target -> {ego_str} (point_2d=null) or explore_for on open horizon.\n"
            "5. Target subtasks -> native point_2d=[x,y] in 0..1000 (x=left->right, y=top->bottom); point directly at off-center targets.\n"
            "6. needs_s3=true ONLY if directive satisfied, crafting/equip needed, or repeatedly blocked."
        )

    def health_check(self, timeout_sec: float = 2.0) -> bool:
        """Return True if ``llama-server`` responds healthy."""
        try:
            req = urllib.request.Request(f"{self.base_url}/health", method="GET")
            with urllib.request.urlopen(req, timeout=timeout_sec) as resp:
                return resp.status == 200
        except Exception:
            return False

    def _build_user_prompt(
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
        lines = [f"Directive: {directive}"]
        if target_hint:
            lines.append(f"Hint: {target_hint}")
        lines.append(f"Trigger: {handoff_reason} ({ticks_on_subtask}t) | Inv: {inventory_summary}")
        if proprioception_text:
            lines.append(f"Pose: {proprioception_text}")
        if policy_summary:
            lines.append(f"S1: {policy_summary}")
        if memory_text:
            lines.append(memory_text)
        return "\n".join(lines)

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
        user_prompt = self._build_user_prompt(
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
            "cache_prompt": True,
            "response_format": {
                "type": "json_schema",
                "json_schema": {
                    "name": "tactical_s2_decision",
                    "strict": True,
                    "schema": self._schema,
                },
            },
            "messages": [
                {"role": "system", "content": self._system_prompt},
                {
                    "role": "user",
                    "content": [
                        {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{b64}"}},
                        {"type": "text", "text": user_prompt},
                    ],
                },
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
            parsed, salvaged = _parse_or_salvage_json(content, set(self.subtask_catalog.keys()))
            if parsed is None:
                raise json.JSONDecodeError("Unable to parse or salvage local S2 JSON", content or "", 0)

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
                "salvaged": salvaged,
            }
        except Exception as exc:
            dt_ms = (time.perf_counter() - t0) * 1e3
            err_str = f"{type(exc).__name__}: {exc}"
            self.stats.last_error = err_str[:300]
            self.stats.calls_err += 1
            return None, {"error": err_str[:200], "latency_ms": round(dt_ms, 1)}
