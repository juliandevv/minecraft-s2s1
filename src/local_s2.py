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
    """Build ultra-compact 4-key JSON schema (~20-24 tokens) enforced by ``llama-server``.

    Keys:
    - ``s``: ``subtask_id`` (enum of allowed subtasks)
    - ``t``: ``target_label`` (1-2 word target name)
    - ``p``: Qwen native ``[x, y]`` in ``0..1000`` or ``null``
    - ``e``: ``needs_s3`` boolean escalation flag
    """
    return {
        "type": "object",
        "properties": {
            "s": {
                "type": "string",
                "enum": list(allowed_subtasks),
            },
            "t": {"type": "string"},
            "p": {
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
            "e": {"type": "boolean"},
        },
        "required": ["s", "t", "p", "e"],
        "additionalProperties": False,
    }


def _normalize_tactical_dict(obj: dict[str, Any]) -> dict[str, Any]:
    """Normalize either compact (``s/t/p/e``) or legacy (``subtask_id/...``) JSON dicts."""
    subtask_id = obj.get("s") if "s" in obj else obj.get("subtask_id", "explore_for")
    target_label = obj.get("t") if "t" in obj else obj.get("target_label", "")
    point_2d = obj.get("p") if "p" in obj else obj.get("point_2d")
    needs_s3 = obj.get("e") if "e" in obj else obj.get("needs_s3", False)
    thought = obj.get("thought", "")
    prev_outcome = obj.get("prev_outcome", "none")
    return {
        "subtask_id": str(subtask_id or "explore_for").strip(),
        "target_label": str(target_label or "").strip(),
        "point_2d": point_2d,
        "needs_s3": bool(needs_s3),
        "thought": str(thought or "").strip(),
        "prev_outcome": str(prev_outcome or "none").strip(),
    }


def _parse_or_salvage_json(
    content: str,
    allowed_subtasks: set[str],
) -> tuple[dict[str, Any] | None, bool]:
    """Parse compact or legacy JSON response, or salvage partial fields if truncated.

    Returns ``(normalized_dict_or_none, was_salvaged)``.
    """
    text = (content or "").strip()
    if not text:
        return None, False
    try:
        obj = json.loads(text)
        if isinstance(obj, dict):
            return _normalize_tactical_dict(obj), False
    except json.JSONDecodeError:
        pass

    # Salvage already-emitted fields from truncated JSON (supports compact s/t/p/e and legacy keys)
    m_sub = re.search(r'"(?:s|subtask_id)"\s*:\s*"([^"]+)"', text)
    if not m_sub:
        return None, False
    subtask_id = m_sub.group(1).strip()
    if allowed_subtasks and subtask_id not in allowed_subtasks:
        return None, False

    m_thought = re.search(r'"thought"\s*:\s*"([^"]*)', text)
    m_prev = re.search(r'"prev_outcome"\s*:\s*"([^"]+)"', text)
    m_label = re.search(r'"(?:t|target_label)"\s*:\s*"([^"]*)', text)
    m_pt = re.search(r'"(?:p|point_2d)"\s*:\s*\[\s*(-?\d+(?:\.\d+)?)\s*,\s*(-?\d+(?:\.\d+)?)\s*\]', text)
    m_s3 = re.search(r'"(?:e|needs_s3)"\s*:\s*(true|false)', text, flags=re.IGNORECASE)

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
    """Fast local tactical S2 (~300 ms) using ``Qwen3-VL-4B-Instruct`` via ``llama-server``."""

    def __init__(
        self,
        base_url: str = "http://127.0.0.1:8080",
        model: str = "Qwen3VL-4B-Instruct-Q4_K_M",
        subtask_catalog: dict[str, Any] | None = None,
        frame_max_dim: int = 384,
        jpeg_quality: int = 80,
        max_tokens: int = 64,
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
            "Fast Minecraft tactical visual-grounding S2. Output compact JSON only: "
            '{"s":subtask,"t":target_1_2_words,"p":[x,y]|null,"e":bool}.\n'
            f"Subtasks (s): {ids}.\n"
            "Rules:\n"
            "1. acquire_resource (for blocks/logs/stone/ore) and hunt_target (for mobs/sheep/animals) ALREADY walk toward AND mine/attack — use them directly even if the target is several blocks away. Even if the directive says 'Explore' or 'Relocate', if the target (tree trunk, stone, sheep/mob) is clearly visible in the image, IMMEDIATELY choose acquire_resource (or hunt_target) and point at it — ONLY use explore_for when NO target is visible! Reserve approach_target for non-destructive landmark navigation.\n"
            "2. When you have a pickaxe and need stone/cobblestone but only see grass/dirt/trees (no exposed gray stone), use dig_down (p=null) to excavate through dirt until gray stone is exposed or cobblestone is mined! If you are trapped inside a deep mining pit/hole and need to return to the surface (e.g. to hunt mobs or find trees), use staircase_out (p=null) to carve stairs upward and climb out!\n"
            f"3. Stuck/occluded -> {ego_str} (p=null). If pose_stall occurred on a ledge/pit/terrain, use jump_forward to climb out (or back_up if blocked by a solid wall).\n"
            "4. NEVER default p to [500,500]. Point p=[x,y] (0..1000, x=left->right, y=top->bottom) at the EXACT visible target pixel, or set s=\"explore_for\" and p=null if not clearly visible.\n"
            "5. e=false by default. ONLY set e=true if target is completely absent after exploring, stuck after retrying, or a prerequisite tool/item is missing."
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

            target_lbl = str(parsed.get("target_label", "")).strip()
            obs_text = str(parsed.get("thought", "")).strip() or (f"{subtask_id}:{target_lbl}" if target_lbl else subtask_id)
            decision = LocalS2Decision(
                observation=obs_text,
                prev_outcome=prev_outcome,
                subtask_id=subtask_id,
                interaction_type=spec.interaction_type,
                target_label=target_lbl,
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


OPENHA_MOTION_SYSTEM_PROMPT = """You are an AI agent performing tasks in Minecraft based on given instructions and visual observations (screenshots). Your goal is to take the next optimal action to complete the task.

## Action Space
* move <direction> # Move in one or more of the following directions: forward, backward, right, left. You may combine directions (e.g., forward and left).
* sprint # Sprint in the current movement direction.
* sneak # Sneak; modifies movement in GUI and world.
* turn <direction> # Turn the camera view. Supported directions: up, down, right, left, or combinations like left and down.
* cursor move <direction> # Move the GUI cursor. Supported directions: up, down, right, left, or combinations like right and up.
* jump
* drop # Drop one item; Use Ctrl + drop to release the full stack.
* swap # Swap items between hands.
* switch hotbar # Switch to a different hotbar slot.
* open inventory
* close inventory
* close gui
* attack / mine # Use the main hand to attack or break a block.
* place / use # Use or place the held item.
* operate gui # Click or operate an element in the GUI.
* choose

If multiple actions are activated, use `, ` connect.

## Continuously take action until the task is completed.
Motion: motion action 
## User Instruction"""

_OPENHA_MOTION_RE = re.compile(r"Motion:\s*(.+?)(?=\n|$)", re.IGNORECASE)


def _encode_png_exact(frame_rgb: np.ndarray, width: int = 384, height: int = 216) -> bytes:
    img = Image.fromarray(frame_rgb)
    if img.size != (width, height):
        img = img.resize((width, height), Image.BILINEAR)
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return buf.getvalue()


def parse_openha_motion_response(content: str) -> tuple[str, str]:
    """Parse OpenHA ``Motion: ...`` reply into ``(display_motion, normalized_motion)``.

    Matches CraftJarvis/OpenHA normalization: ``", " -> ","`` and ``" / " -> "/"``.
    """
    text = (content or "").strip()
    if not text:
        return "none", "none"
    m = _OPENHA_MOTION_RE.search(text)
    raw = m.group(1).strip() if m else text.splitlines()[0].strip()
    if not raw:
        return "none", "none"
    norm = raw.replace(", ", ",").replace(" / ", "/")
    return raw, norm


def infer_subtask_for_motion(normalized_motion: str) -> tuple[str, str]:
    """Map an OpenHA motion string to ``(subtask_id, interaction_type)`` for harness masking.

    Ensures ``place / use`` motions select the ``building`` action-mask profile so
    ``use`` is never masked by ``MineStudioAdapter``.
    """
    low = (normalized_motion or "").lower()
    if any(tok in low for tok in ("place", "use", "operate")):
        return "place_block", "interact"
    if any(tok in low for tok in ("attack", "mine")):
        return "acquire_resource", "mine"
    return "explore_for", "approach"


class OpenHALocalS2:
    """Async OpenHA-7B (``Q4_K_M`` GGUF via ``llama-server``) tactical S2 adapter.

    Sends the exact OpenHA ``motion.txt`` system prompt + S3 directive + 1–2 recent
    ``384x216`` frames and parses ``Motion: ...`` into ``LocalS2Decision`` for
    ``MotionAgent`` (``Minecraft-Motion_policy-2509``).
    """

    def __init__(
        self,
        base_url: str = "http://127.0.0.1:11000",
        model: str = "openha-7b-Q4_K_M",
        frame_width: int = 384,
        frame_height: int = 216,
        n_frames: int = 1,
        max_tokens: int = 24,
        timeout_sec: float = 10.0,
        motion_budget_ticks: int = 40,
        temperature: float = 0.7,
        top_p: float = 0.99,
        history_turns: int = 0,
        system_prompt: str | None = None,
    ) -> None:
        self.base_url = base_url.rstrip("/")
        self.model = model
        self.frame_width = int(frame_width)
        self.frame_height = int(frame_height)
        self.n_frames = max(1, int(n_frames))
        self.max_tokens = int(max_tokens)
        self.timeout_sec = float(timeout_sec)
        self.motion_budget_ticks = int(motion_budget_ticks)
        self.temperature = float(temperature)
        self.top_p = float(top_p)
        self.history_turns = max(0, int(history_turns))
        self.stats = LocalS2Stats()
        self._system_prompt = (system_prompt or OPENHA_MOTION_SYSTEM_PROMPT).strip()
        self._turn_history: list[tuple[str, str]] = []  # (b64_png, "Motion: ...")
        self._last_instr: str = ""

    def health_check(self, timeout_sec: float = 2.0) -> bool:
        try:
            req = urllib.request.Request(f"{self.base_url}/health", method="GET")
            with urllib.request.urlopen(req, timeout=timeout_sec) as resp:
                return resp.status == 200
        except Exception:
            return False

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
        history_frames: list[np.ndarray] | None = None,
    ) -> tuple[LocalS2Decision | None, dict[str, Any]]:
        """Run one OpenHA-7B motion prediction call via ``llama-server``.

        Supports both single-turn 1–2 frame mode (``history_turns == 0``) and
        official CraftJarvis OpenHA multi-turn history (``history_turns >= 1``:
        ``user(prompt + img_0) -> assistant(Motion: ...) -> user(img_1) -> ...``)
        with configurable ``temperature`` / ``top_p`` (CraftJarvis default:
        ``temperature=0.7, top_p=0.99, maximum_history_length=2``).
        """
        instr = (directive or "Explore and gather resources.").strip()
        if target_hint and target_hint.lower() not in instr.lower():
            instr = f"{instr} (target: {target_hint.strip()})"

        if instr != self._last_instr:
            self._turn_history.clear()
            self._last_instr = instr

        prompt_text = f"{self._system_prompt}\n{instr}"
        cur_png = _encode_png_exact(frame_rgb, width=self.frame_width, height=self.frame_height)
        cur_b64 = base64.b64encode(cur_png).decode("ascii")
        total_img_bytes = len(cur_png)
        messages: list[dict[str, Any]] = []

        if self.history_turns > 0 and self._turn_history:
            hist = self._turn_history[-self.history_turns :]
            for idx, (h_b64, h_resp) in enumerate(hist):
                u_content: list[dict[str, Any]] = []
                if idx == 0:
                    u_content.append({"type": "text", "text": prompt_text})
                u_content.append(
                    {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{h_b64}"}}
                )
                messages.append({"role": "user", "content": u_content})
                messages.append({"role": "assistant", "content": h_resp})
            messages.append(
                {
                    "role": "user",
                    "content": [
                        {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{cur_b64}"}}
                    ],
                }
            )
            n_frames_sent = len(hist) + 1
        else:
            frames: list[np.ndarray] = []
            if self.n_frames >= 2 and history_frames:
                frames.extend(history_frames[-(self.n_frames - 1) :])
            user_content: list[dict[str, Any]] = [{"type": "text", "text": prompt_text}]
            for fr in frames:
                png_bytes = _encode_png_exact(fr, width=self.frame_width, height=self.frame_height)
                total_img_bytes += len(png_bytes)
                b64 = base64.b64encode(png_bytes).decode("ascii")
                user_content.append(
                    {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{b64}"}}
                )
            user_content.append(
                {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{cur_b64}"}}
            )
            messages.append({"role": "user", "content": user_content})
            n_frames_sent = len(frames) + 1

        payload: dict[str, Any] = {
            "model": self.model,
            "temperature": self.temperature,
            "max_tokens": self.max_tokens,
            "cache_prompt": True,
            "messages": messages,
        }
        if self.temperature > 0.0:
            payload["top_p"] = self.top_p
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

            content = (raw_resp["choices"][0]["message"]["content"] or "").strip()
            raw_motion, norm_motion = parse_openha_motion_response(content)
            subtask_id, interaction_type = infer_subtask_for_motion(norm_motion)

            if self.history_turns > 0:
                self._turn_history.append((cur_b64, f"Motion: {raw_motion}"))
                if len(self._turn_history) > self.history_turns:
                    self._turn_history = self._turn_history[-self.history_turns :]

            decision = LocalS2Decision(
                observation=f"Motion: {raw_motion}",
                prev_outcome="in_progress",
                subtask_id=subtask_id,
                interaction_type=interaction_type,
                target_label=norm_motion,
                target_point_yx=None,
                target_bbox_yxyx=None,
                fallback_command=None,
                max_ticks=self.motion_budget_ticks,
            )

            self.stats.calls_ok += 1
            return decision, {
                "latency_ms": round(dt_ms, 1),
                "input_tokens": in_tok,
                "output_tokens": out_tok,
                "image_bytes": total_img_bytes,
                "n_frames": n_frames_sent,
                "motion": norm_motion,
                "raw_output": content,
                "needs_s3": False,
            }
        except Exception as exc:
            dt_ms = (time.perf_counter() - t0) * 1e3
            err_str = f"{type(exc).__name__}: {exc}"
            self.stats.last_error = err_str[:300]
            self.stats.calls_err += 1
            return None, {"error": err_str[:200], "latency_ms": round(dt_ms, 1)}
