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
_OPENHA_GROUNDING_RE = re.compile(r"Grounding:\s*(.+?)(?=\n|$)", re.IGNORECASE)
_OPENHA_POINT_RE = re.compile(r"\(\s*(\d+(?:\.\d+)?)\s*,\s*(\d+(?:\.\d+)?)\s*\)")

OPENHA_GROUNDING_SYSTEM_PROMPT = """You are an AI agent performing tasks in Minecraft based on given instructions, action history, and visual observations (screenshots). Your goal is to take the next optimal action to complete the task. 

# Action
## You have the following actions.
* Kill <|point_start|>(x,y)<|point_end|> # Kill the Minecraft mobs marked by the coordinate (x, y). Note: The target of Action Kill needs to appear in the current observation image.
* Mine <|point_start|>(x,y)<|point_end|> # Destroy the Minecraft blocks marked by the coordinate (x, y). Note: The target of Action Mine needs to appear in the current observation image.
* Approach <|point_start|>(x,y)<|point_end|> # Approach to the target object marked by the coordinate (x, y). Note: The target of Action Approach needs to appear in the current observation image.
* Explore # Explore the environment. Note: The target of Action Explore should not appear in current observation image.
* right click <|point_start|>(x,y)<|point_end|> # Use the right click button to interact with the object marked by the coordinate (x, y).
* move_camera <|point_start|>(x,y)<|point_end|> # Move the cursor in the GUI to the location of the object identified by the coordinate (x, y).
* no-op # Wait and do not interact with the world.

If multiple actions are activated, use `, ` connect.

## Continuously take action until the task is completed.
Grounding: grounding actions 
## User Instruction"""

OPENHA_GROUNDING_COA_SYSTEM_PROMPT = """You are an AI agent performing tasks in Minecraft based on given instructions, history, and visual observations (screenshots). Your goal is to take the next optimal action to complete the task.
## Action Space
Your action space is hierarchical, including grounding-level and raw-action. You need to output a hierarchical action chain until the final raw-action is output. The action spaces at each level are as follows:

### grounding actions

* Kill <|object_ref_start|>mob<|object_ref_end|><|point_start|>(x,y)<|point_end|> # Kill the Minecraft mobs.
* Mine <|object_ref_start|>block<|object_ref_end|><|point_start|>(x,y)<|point_end|> # Destroy the Minecraft blocks.
* Approach <|object_ref_start|>object<|object_ref_end|><|point_start|>(x,y)<|point_end|> # approach to the target object.
* right click <|point_start|>(x,y)<|point_end|> # use the right lick button to interact with the object.
* move to <|point_start|>(x,y)<|point_end|> # Move the cursor in the GUI to the location of the object.
* no-op 

### raw actions

* move('dx', 'dy') # Move the mouse position; dx and dy represent horizontal and vertical movement, respectively.
* click('left' or 'right') # left click or right click the mouse
    - left_click # Attack; 
    - right_click # Place the item currently held or use the block the player is looking at. 
* press(keys) # press the keyboard buttons
    - 'w' # forward W key Move forward.
    - 's' # Move backward.
    - 'a' # Strafe left.
    - 'd' # Strafe right.
    - 'e' # Open or close inventory and the 2x2 crafting grid.
    - 'space' # Jump.
    - 'q' # Drop a single item from the stack of items the player is currently holding. 
    - '1'-'9' # Switch active item to the one in a given hotbar cell.
    - 'left.control' # Move fast in the current direction of motion.
    - 'left.shift' # Move carefully in current direction of motion. 
* no_op # wait and do not interact with the world
If multiple actions are activated, use and connect.

## Continuously take action until the task is completed. 
Wrap your hierarchical action:
Grounding: grounding actions 
Action: raw actions
## User Instruction"""

OPENHA_MIX_SYSTEM_PROMPT = """You are an AI agent performing tasks in Minecraft based on given instructions, history, and visual observations (screenshots). Your goal is to take the next optimal action to complete the task.
## Action Space
You can choose different output action formats. For example, you may use a hierarchical format, which includes both a grounding-level action and a raw action; or a motion-level format along with a raw action. You can also choose to output only the raw action directly.
The action spaces for each level are as follows:
### grounding actions
* Kill <|object_ref_start|>mob<|object_ref_end|><|point_start|>(x,y)<|point_end|> # Kill the Minecraft mobs.
* Mine <|object_ref_start|>block<|object_ref_end|><|point_start|>(x,y)<|point_end|> # Destroy the Minecraft blocks.
* Approach <|object_ref_start|>object<|object_ref_end|><|point_start|>(x,y)<|point_end|> # approach to the target object.
* right click <|point_start|>(x,y)<|point_end|> # use the right lick button to interact with the object.
* move to <|point_start|>(x,y)<|point_end|> # Move the cursor in the GUI to the location of the object.
* no-op 
###motion action 
* move <direction> 
* sprint 
* sneak 
* turn <direction> 
* cursor move <direction> 
* jump 
* drop 
* swap 
* switch hotbar 
* open inventory 
* close inventory 
* close gui 
* attack / mine 
* place / use 
* operate gui 
* choose
### raw actions
* move('dx', 'dy') # Move the mouse position; dx and dy represent horizontal and vertical movement, respectively.
* click('left' or 'right')) # left click or right click the mouse
    - left_click # Attack; In GUI, pick up the stack of items or place the stack of items in a GUI cell; when used as a double click (attack - no attack - attack sequence), collect all items of the same kind present in inventory as a single stack.
    - right_click # Place the item currently held or use the block the player is looking at. In GUI, pick up the stack of items or place a single item from a stack held by mouse.
* press(keys) # press the keyboard buttons
    - 'w' # forward W key Move forward.
    - 's' # Move backward.
    - 'a' # Strafe left.
    - 'd' # Strafe right.
    - 'e' # Open or close inventory and the 2x2 crafting grid.
    - 'space' # Jump.
    - 'q' # Drop a single item from the stack of items the player is currently holding. If the player presses ctrl-Q then it drops the entire stack. In the GUI, the same thing happens except to the item the mouse is hovering over.
       - '1'-'9' # Switch active item to the one in a given hotbar cell.
    - 'left.control' # Move fast in the current direction of motion.
    - 'left.shift' # Move carefully in current direction of motion. In the GUI it acts as a modifier key: when used with attack it moves item from/to the inventory to/from the hotbar, and when used with craft it crafts the maximum number of items possible instead of just 1.
* no_op # wait and do not interact with the world
If multiple actions are activated, use and connect.
## Continuously take action until the task is completed. 
Wrap your hierarchical action inside Skill: skill actions 
Grounding: grounding actions 
Motion: motion actions 
Action: raw actions
## User Instruction"""

OPENHA_PROMPT_BY_MODE = {
    "motion": OPENHA_MOTION_SYSTEM_PROMPT,
    "grounding": OPENHA_GROUNDING_SYSTEM_PROMPT,
    "grounding_coa": OPENHA_GROUNDING_COA_SYSTEM_PROMPT,
    "mix": OPENHA_MIX_SYSTEM_PROMPT,
}


def parse_openha_grounding_response(
    content: str,
    *,
    no_approach: bool = True,
    default_interaction: str = "mine",
) -> tuple[str, list[int] | None]:
    """Parse OpenHA ``Grounding: ... (x,y)`` into ``(interaction_type, point_yx)``."""
    g_type, point_yx, _obj = parse_openha_grounding_with_label(
        content,
        no_approach=no_approach,
        default_interaction=default_interaction,
    )
    return g_type, point_yx


def parse_openha_grounding_with_label(
    content: str,
    *,
    no_approach: bool = True,
    default_interaction: str = "mine",
) -> tuple[str, list[int] | None, str]:
    """Parse OpenHA ``Grounding: <verb> <object_label>(x,y)`` into ``(interaction_type, point_yx, object_label)``.

    Applies CraftJarvis ``grounding_no_approach`` when ``no_approach=True`` so
    ``Approach`` remaps to ``default_interaction`` (``mine`` or ``hunt``).
    """
    gm = _OPENHA_GROUNDING_RE.search(content or "")
    if not gm:
        return "none", None, ""
    body = gm.group(1).strip()
    low = body.lower()
    verb_len = 0
    if low.startswith("mine"):
        g_type, verb_len = "mine", 4
    elif low.startswith("kill"):
        g_type, verb_len = "hunt", 4
    elif low.startswith("hunt"):
        g_type, verb_len = "hunt", 4
    elif low.startswith("approach"):
        g_type, verb_len = (default_interaction if no_approach else "approach"), 8
    elif low.startswith("right click"):
        g_type, verb_len = "interact", 11
    elif low.startswith("use"):
        g_type, verb_len = "interact", 3
    elif low.startswith("interact"):
        g_type, verb_len = "interact", 8
    elif low.startswith("explore"):
        g_type, verb_len = "explore", 7
    else:
        g_type, verb_len = "none", 0

    pts = _OPENHA_POINT_RE.findall(body)
    point_yx: list[int] | None = None
    if pts:
        x = int(round(sum(float(p[0]) for p in pts) / len(pts)))
        y = int(round(sum(float(p[1]) for p in pts) / len(pts)))
        point_yx = [max(0, min(1000, y)), max(0, min(1000, x))]

    rest = body[verb_len:].strip()
    obj_label = re.sub(r"\(\s*\d+(?:\.\d+)?\s*,\s*\d+(?:\.\d+)?\s*\)", "", rest).strip()
    obj_label = re.sub(r"<\|[^|]+\|>", "", obj_label).strip().lower()
    return g_type, point_yx, obj_label


_TARGET_FAMILIES: dict[str, tuple[str, ...]] = {
    "wood": ("log", "wood", "tree", "trunk", "oak", "birch", "spruce", "jungle", "acacia"),
    "stone": ("stone", "cobble", "rock", "granite", "diorite", "andesite", "coal", "iron", "ore"),
    "dirt": ("dirt", "grass", "soil", "ground", "gravel", "sand"),
    "mob": ("sheep", "cow", "pig", "chicken", "mob", "animal", "zombie", "skeleton"),
}


def canonicalize_openha_grounding_instruction(directive: str, target_hint: str = "") -> str:
    """Keep OpenHA grounding prompts short and in-distribution with CraftJarvis training data.

    S3 may emit multi-clause strategic directives (e.g. 'Turn around and explore away from
    the exhausted zone to find oak logs'). When OpenHA runs in grounding mode (after any
    Motion_policy search/dig phase), mapping verbose directives to clean CraftJarvis-style
    imperatives prevents grounding degradation.
    """
    raw = (directive or "").strip()
    hint = (target_hint or "").strip().lower()
    low = f"{raw.lower()} {hint}"
    needs_canon = (
        len(raw) > 55
        or any(w in raw.lower() for w in ("exhausted", "relocate", "turn around", "explore", "craft", "equip", "dig through"))
    )
    if not needs_canon and raw:
        return raw
    if any(k in hint for k in ("log", "wood", "tree", "trunk", "oak", "birch", "spruce")):
        return "Mine the oak log from the tree."
    if any(k in hint for k in ("stone", "cobble", "iron", "coal", "ore")):
        return "Mine the stone block."
    if any(k in hint for k in ("sheep", "cow", "pig", "mob")):
        return f"Kill the {hint}." if hint in ("sheep", "cow", "pig") else "Kill the sheep."
    if any(k in low for k in ("stone", "cobble")):
        return "Mine the stone block."
    if any(k in low for k in ("log", "wood", "tree", "oak", "birch")):
        return "Mine the oak log from the tree."
    if "sheep" in low:
        return "Kill the sheep."
    return raw or "Mine the oak log from the tree."


def grounding_matches_target_hint(object_label: str, target_hint: str) -> bool:
    """Return False if OpenHA grounded an obviously wrong object class (e.g. cobblestone when S3 wants oak_log)."""
    obj = (object_label or "").strip().lower()
    hint = (target_hint or "").strip().lower()
    if not obj or not hint:
        return True
    # Reject GUI/crafting hallucinations when trying to mine world blocks
    if any(k in obj for k in ("crafting", "slot", "gui", "inventory")):
        return False

    hint_fam = None
    for fam, kws in _TARGET_FAMILIES.items():
        if any(k in hint for k in kws):
            hint_fam = fam
            break
    if hint_fam is None:
        return True

    obj_fam = None
    for fam, kws in _TARGET_FAMILIES.items():
        if any(k in obj for k in kws):
            obj_fam = fam
            break
    if obj_fam is None:
        return True

    return obj_fam == hint_fam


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
        prompt_mode: str = "motion",
        no_approach: bool = True,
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
        self.prompt_mode = str(prompt_mode or "motion").strip().lower()
        self.no_approach = bool(no_approach)
        self.stats = LocalS2Stats()
        default_sp = OPENHA_PROMPT_BY_MODE.get(self.prompt_mode, OPENHA_MOTION_SYSTEM_PROMPT)
        self._system_prompt = (system_prompt or default_sp).strip()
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
        if self.prompt_mode in ("grounding", "grounding_coa", "mix"):
            instr = canonicalize_openha_grounding_instruction(directive, target_hint)
        else:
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
            low_instr = instr.lower()
            default_int = (
                "hunt"
                if any(w in low_instr for w in ("kill", "hunt", "sheep", "cow", "pig", "mob", "zombie"))
                else "mine"
            )
            g_type, point_yx, obj_label = parse_openha_grounding_with_label(
                content,
                no_approach=self.no_approach,
                default_interaction=default_int,
            )

            class_ok = grounding_matches_target_hint(obj_label, target_hint)
            if (
                self.prompt_mode in ("grounding", "grounding_coa", "mix")
                and g_type in ("mine", "hunt", "approach", "interact")
                and point_yx is not None
                and class_ok
            ):
                subtask_id = (
                    "acquire_resource"
                    if g_type == "mine"
                    else ("hunt_target" if g_type == "hunt" else ("place_block" if g_type == "interact" else "approach_target"))
                )
                interaction_type = g_type
                obs_text = f"Grounding: {g_type} {obj_label or target_hint} {point_yx}".strip()
                target_lbl = obj_label or target_hint or g_type
            elif self.prompt_mode in ("grounding", "grounding_coa", "mix") and not class_ok:
                # Wrong-class grounding (e.g. cobblestone when wanting oak_log) -> hand off to Motion_policy search
                self._search_toggle = not getattr(self, "_search_toggle", False)
                search_m = "turn right" if self._search_toggle else "move forward,jump"
                subtask_id, interaction_type = "explore_for", "approach"
                point_yx = None
                norm_motion = search_m
                obs_text = f"Motion: {search_m}"
                target_lbl = f"search:{target_hint}" if target_hint else search_m
            else:
                subtask_id, interaction_type = infer_subtask_for_motion(norm_motion)
                point_yx = None
                obs_text = f"Motion: {raw_motion}"
                target_lbl = norm_motion

            if self.history_turns > 0:
                self._turn_history.append((cur_b64, content))
                if len(self._turn_history) > self.history_turns:
                    self._turn_history = self._turn_history[-self.history_turns :]

            decision = LocalS2Decision(
                observation=obs_text,
                prev_outcome="in_progress",
                subtask_id=subtask_id,
                interaction_type=interaction_type,
                target_label=target_lbl,
                target_point_yx=point_yx,
                target_bbox_yxyx=None,
                fallback_command=None,
                max_ticks=self.motion_budget_ticks,
            )

            is_grounding_mode = self.prompt_mode in ("grounding", "grounding_coa", "mix")
            grounding_rejected = bool(is_grounding_mode and not class_ok)
            grounding_explored = bool(is_grounding_mode and class_ok and point_yx is None)

            self.stats.calls_ok += 1
            return decision, {
                "latency_ms": round(dt_ms, 1),
                "input_tokens": in_tok,
                "output_tokens": out_tok,
                "image_bytes": total_img_bytes,
                "n_frames": n_frames_sent,
                "motion": norm_motion,
                "grounding_type": g_type,
                "grounded_label": obj_label,
                "grounding_rejected": grounding_rejected,
                "grounding_explored": grounding_explored,
                "point_yx": point_yx,
                "raw_output": content,
                "needs_s3": False,
            }
        except Exception as exc:
            dt_ms = (time.perf_counter() - t0) * 1e3
            err_str = f"{type(exc).__name__}: {exc}"
            self.stats.last_error = err_str[:300]
            self.stats.calls_err += 1
            return None, {"error": err_str[:200], "latency_ms": round(dt_ms, 1)}
