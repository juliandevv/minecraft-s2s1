"""Gemini Robotics-ER 2 unified embodied brain (Path A: REST).

Replaces the 3-layer Cloud S3 + Local OpenHA-7B S2 split with a single
``gemini-robotics-er-2-preview`` model driving Dual-S1 (``ROCKET-3 + SAM-2``
and ``Motion_policy-2509``) via native function calling:

- ``execute_inventory_tools(commands)``: synchronous craft/smelt/equip RPC
  returning per-command results + updated inventory and held item in-turn.
- ``ground_target(frame_id, point_yx, action, label, ...)``: 2D spatial
  pointing on a tagged frame from the ring buffer -> ``ROCKET-3 + SAM-2``.
- ``run_motion(command, ticks, ...)``: open-loop egocentric motor command ->
  ``Motion_policy-2509``.
- ``finish_goal(observation)``: declares verified goal completion.

Static Body Spec v3 lives in ``system_instruction`` (byte-identical across
turns for implicit prompt caching); old frames are dropped every call and
only a compact 2-4 frame tagged rolling window is sent in ``contents``.
"""

from __future__ import annotations

import os
import time
from dataclasses import dataclass, field
from typing import Any, Literal

import numpy as np
from pydantic import BaseModel, Field

try:
    from dotenv import load_dotenv
except ModuleNotFoundError:  # pragma: no cover - CPU-only dev machine without python-dotenv
    load_dotenv = None  # type: ignore[assignment]

from tools import ALLOWED_FALLBACK_HELP


ER_ACTION_TO_SUBTASK: dict[str, str] = {
    "mine": "acquire_resource",
    "hunt": "hunt_target",
    "approach": "approach_target",
    "interact": "interact_target",
}


class ERInventoryWatch(BaseModel):
    """Inventory threshold watch that wakes ER 2 immediately once reached."""

    item: str = Field(description="Exact item ID (e.g. 'cobblestone') or tag ('#logs', '#planks').")
    count: int = Field(ge=1, le=64, description="Minimum total count to trigger an immediate wake.")


def _sanitize_point_yx(pt: Any) -> list[int] | None:
    if not pt or len(pt) != 2:
        return None
    y, x = int(pt[0]), int(pt[1])
    return [max(0, min(1000, y)), max(0, min(1000, x))]


def _normalize_motion_command(cmd: str) -> str:
    seen: set[str] = set()
    cleaned: list[str] = []
    for raw_tok in (cmd or "").split(","):
        tok = " ".join(raw_tok.strip().split()).replace(" / ", "/")
        if not tok:
            continue
        key = tok.lower()
        if key not in seen:
            seen.add(key)
            cleaned.append(tok)
    return ",".join(cleaned)


def _downscale_jpeg(frame_rgb: np.ndarray, max_dim: int = 512, quality: int = 80) -> bytes:
    import io
    from PIL import Image

    img = Image.fromarray(frame_rgb)
    w, h = img.size
    if max(w, h) > max_dim:
        scale = max_dim / float(max(w, h))
        img = img.resize((max(1, int(w * scale)), max(1, int(h * scale))), Image.BILINEAR)
    buf = io.BytesIO()
    img.save(buf, format="JPEG", quality=quality)
    return buf.getvalue()


class ERDecision(BaseModel):
    """Normalized terminal decision emitted by Gemini Robotics-ER 2."""

    kind: Literal["ground_target", "run_motion", "finish_goal"]
    observation: str = Field(default="", description="Brief 1-sentence status of progress and environment state.")
    # ground_target fields
    frame_id: str = Field(default="", description="Exact tagged frame ID (e.g. 'f180') that point_yx refers to.")
    point_yx: list[int] | None = Field(default=None, description="Normalized [y, x] in 0..1000 on frame_id.")
    action: Literal["mine", "hunt", "approach", "interact"] = Field(default="mine")
    label: str = Field(default="", description="Short visual target class (e.g. 'oak_log', 'stone', 'sheep').")
    # run_motion fields
    motion_command: str = Field(default="", description="Normalized comma-separated Motion_policy tokens.")
    # shared scheduling / wake fields
    max_ticks: int = Field(default=120, ge=8, le=200)
    wake_on_inv: list[ERInventoryWatch] = Field(default_factory=list)
    goal_complete: bool = Field(default=False)


@dataclass
class ERStats:
    """Telemetry for Gemini Robotics-ER 2 calls including prompt-cache & thinking tokens."""

    calls_total: int = 0
    calls_ok: int = 0
    calls_429: int = 0
    calls_err: int = 0
    input_tokens: int = 0
    cached_tokens: int = 0
    output_tokens: int = 0
    thoughts_tokens: int = 0
    latencies_ms: list[float] = field(default_factory=list)
    last_error: str | None = None

    def summary(self) -> dict[str, Any]:
        cache_hit_pct = (
            round(100.0 * self.cached_tokens / self.input_tokens, 1)
            if self.input_tokens > 0
            else 0.0
        )
        return {
            "calls_total": self.calls_total,
            "calls_ok": self.calls_ok,
            "calls_429": self.calls_429,
            "calls_err": self.calls_err,
            "input_tokens": self.input_tokens,
            "cached_tokens": self.cached_tokens,
            "cache_hit_pct": cache_hit_pct,
            "output_tokens": self.output_tokens,
            "thoughts_tokens": self.thoughts_tokens,
            "mean_latency_ms": round(float(np.mean(self.latencies_ms)), 1) if self.latencies_ms else None,
            "p95_latency_ms": round(float(np.percentile(self.latencies_ms, 95)), 1) if self.latencies_ms else None,
            "last_error": self.last_error,
        }


def build_er_system_instruction(enable_tools: bool = True) -> str:
    """Static Body Spec v3 placed in ``system_instruction`` for implicit prompt caching."""
    tool_spec = (
        "- **`execute_inventory_tools(commands)` (synchronous, in-turn)**:\n"
        "  * Executes 1-8 deterministic crafting/smelting/equipping commands immediately on the body and "
        "returns per-command OK/FAIL plus the updated inventory and `held` item in the same turn.\n"
        "  * Allowed commands: " + ALLOWED_FALLBACK_HELP + "\n"
        "  * Recipes: `craft:planks` (1 log -> 4 planks), `craft:sticks` (2 planks -> 4 sticks), "
        "`craft:crafting_table` (4 planks), `craft:wooden_pickaxe` (3 planks + 2 sticks, needs table), "
        "`craft:stone_pickaxe` (3 cobblestone + 2 sticks, needs table), `craft:stone_sword` (2 cobblestone + "
        "1 stick, needs table), `craft:furnace` (8 cobblestone, needs table), `craft:torch` (1 coal + 1 stick).\n"
        "  * Crafting does NOT auto-equip — include `equip:<item>` in the batch when you want to hold it.\n"
        if enable_tools
        else "- Inventory crafting/equipping tools are disabled in this run.\n"
    )
    return (
        "You are an embodied robotics brain controlling a Minecraft survival agent over a fast 20 Hz Dual-S1 motor stack.\n"
        "You own long-horizon planning, visual 2D pointing, crafting/equipping, milestone wake thresholds, and goal completion.\n\n"
        "## Body Spec v3 (Timing, Coordinates & Dual-S1 Actuators)\n"
        "- **Async timing & wakes**: Your calls take ~1.5-3.0 s (30-60 ticks; 20 ticks = 1 s). Each turn gives you a compact "
        "rolling window of tagged frames (`f<tick>`) ending with the CURRENT frame, plus proprioception and last-chunk deltas. "
        "The body wakes you on: `init`, `motion_chunk_done`, `visibility_lost`, `pose_stall`, `budget_expired`, `hazard`, "
        "`inventory_gain`, periodic polls, and your own `wake_on_inv` thresholds.\n"
        "- **Pose & hand**: `pitch=0deg` is level horizon, `+90deg` is straight down, `-90deg` is straight up; "
        "`yaw` increases turning right and decreases turning left; `y` is altitude in blocks; `held` is the item "
        "currently in your active hand (`empty_hand` if empty).\n"
        "- **Spatial pointing (`ground_target`) -> Local S1 (`ROCKET-3 + SAM-2`)**:\n"
        "  * Provide `frame_id` (exact tag of the image you are pointing on, prefer the CURRENT frame), "
        "`point_yx=[y, x]` in normalized `0..1000` (`[0, 0]` = top-left, `[1000, 1000]` = bottom-right), "
        "`action` (`mine`, `hunt`, `approach`, `interact`), `label` (short target class like `oak_log`, `stone`, `sheep`), "
        "and `max_ticks` (typically `80-160`).\n"
        "  * SAM-2 segments the exact object under `point_yx` on `frame_id` (warped onto the live frame via 3D pinhole "
        "re-projection when safe), and ROCKET-3 runs closed-loop 20 Hz visuomotor control to reach and interact with it.\n"
        "  * ONLY call `ground_target` when the target object is actually visible in the tagged frame and `point_yx` lands "
        "squarely on the object (never point at sky, empty ground, or leaves when you want a log or stone).\n"
        "- **Egocentric motion (`run_motion`) -> Local S1 (`Motion_policy-2509`)**:\n"
        "  * Open-loop egocentric motor policy taking comma-separated tokens: `move forward`, `move backward`, "
        "`move left`, `move right`, `sprint`, `sneak`, `jump`, `turn up`, `turn down`, `turn left`, `turn right`, "
        "`attack/mine`, `place/use`.\n"
        "  * Never repeat a token inside one command — `ticks` controls duration/magnitude. Camera turns slew at "
        "**~4-6 deg/tick (~80-120 deg/s)**, so `10-20` ticks changes pitch/yaw by ~50-100 deg.\n"
        "  * When `run_motion` finishes its `ticks` budget, the body **holds still (no-op)** and immediately wakes you "
        "(`motion_chunk_done`) so you can inspect the new view and point accurately.\n"
        "  * Open-loop: does not track targets or check obstacles while running. Mining harder blocks requires equipping "
        "the appropriate tool first.\n"
        f"{tool_spec}"
        "- **`finish_goal(observation)`**:\n"
        "  * Call ONLY when EVERY required item in the objective is verified present in Ground-truth inventory "
        "(never call optimistically before confirming crafts succeeded).\n\n"
        "## General Survival Principles\n"
        "1. **Tech tree & focus**: Plan exact material budgets before crafting intermediates, batch craft+equip chains "
        "in dependency order, never duplicate single-instance tools/stations already owned, and set `wake_on_inv` "
        "(e.g. `#logs >= 3`, `cobblestone >= 13`) to wake immediately on gathering milestones.\n"
        "2. **Spatial & bodily reasoning**: Use the tagged rolling frames, Proprioception (`held`, `pitch/yaw/y`, "
        "`hp/water/air`), and Last Chunk Outcome (`dPitch/dYaw/dY/dXZ`, `dInv`, `mean_vis`) to judge what happened and "
        "adapt. If no valid target is visible, use `run_motion` to turn/explore/dig/reposition, then `ground_target` "
        "once the target is clearly in view.\n"
        "3. **One clean motor action per turn**: You may call `execute_inventory_tools` first to craft/equip and inspect "
        "the updated inventory, then conclude the turn by calling exactly one of `ground_target`, `run_motion`, or `finish_goal`."
    )


class GeminiEROrchestrator:
    """Async REST client for ``gemini-robotics-er-2-preview`` with native tools."""

    def __init__(
        self,
        model: str = "gemini-robotics-er-2-preview",
        media_resolution: str = "low",
        thinking_level: str = "low",
        frame_max_dim: int = 512,
        history_frame_max_dim: int = 384,
        enable_tools: bool = True,
        env_file: str | None = ".env",
        client: Any | None = None,
    ) -> None:
        if client is not None:
            self.client = client
        else:
            if env_file and os.path.exists(env_file) and load_dotenv is not None:
                load_dotenv(env_file)
            api_key = os.environ.get("GEMINI_API_KEY")
            if not api_key:
                raise RuntimeError("GEMINI_API_KEY not found in environment or .env")
            from google import genai

            self.client = genai.Client(api_key=api_key)

        self.model = model
        self.media_resolution = media_resolution.upper()
        self.thinking_level = thinking_level.upper()
        self.frame_max_dim = int(frame_max_dim)
        self.history_frame_max_dim = int(history_frame_max_dim)
        self.enable_tools = bool(enable_tools)
        self.system_instruction = build_er_system_instruction(enable_tools=self.enable_tools)
        self.stats = ERStats()
        self.backoff_until = 0.0
        self._consecutive_429 = 0

    def _build_config(self) -> Any:
        from google.genai import types

        res_map = {
            "LOW": "MEDIA_RESOLUTION_LOW",
            "MEDIUM": "MEDIA_RESOLUTION_MEDIUM",
            "HIGH": "MEDIA_RESOLUTION_HIGH",
        }
        watch_schema = {
            "type": "object",
            "properties": {
                "item": {"type": "string", "description": "Exact item ID or tag ('#logs', '#planks')."},
                "count": {"type": "integer", "description": "Minimum inventory count to trigger an immediate wake."},
            },
            "required": ["item", "count"],
        }

        decls: list[Any] = []
        if self.enable_tools:
            decls.append(
                types.FunctionDeclaration(
                    name="execute_inventory_tools",
                    description=(
                        "Execute 1-8 deterministic crafting/smelting/equipping commands synchronously on the body "
                        "and return per-command OK/FAIL plus the updated inventory and held item."
                    ),
                    parameters_json_schema={
                        "type": "object",
                        "properties": {
                            "commands": {
                                "type": "array",
                                "items": {"type": "string"},
                                "description": f"Ordered commands from: {ALLOWED_FALLBACK_HELP}",
                            }
                        },
                        "required": ["commands"],
                    },
                )
            )

        decls.append(
            types.FunctionDeclaration(
                name="ground_target",
                description=(
                    "Point at a clearly visible target in one of the tagged frames to run closed-loop "
                    "ROCKET-3 + SAM-2 visuomotor control."
                ),
                parameters_json_schema={
                    "type": "object",
                    "properties": {
                        "frame_id": {
                            "type": "string",
                            "description": "Exact tagged frame ID (e.g. 'f180') that point_yx refers to.",
                        },
                        "point_yx": {
                            "type": "array",
                            "items": {"type": "integer"},
                            "description": "Normalized [y, x] coordinate in 0..1000 squarely on the target.",
                        },
                        "action": {
                            "type": "string",
                            "enum": ["mine", "hunt", "approach", "interact"],
                            "description": "ROCKET-3 interaction mode.",
                        },
                        "label": {
                            "type": "string",
                            "description": "Short target class label (e.g. 'oak_log', 'stone', 'sheep').",
                        },
                        "max_ticks": {
                            "type": "integer",
                            "description": "Subtask tick budget (20 ticks = 1s; typical 80-160).",
                        },
                        "wake_on_inv": {"type": "array", "items": watch_schema},
                        "observation": {"type": "string", "description": "Brief 1-sentence strategic observation."},
                    },
                    "required": ["frame_id", "point_yx", "action", "label", "observation"],
                },
            )
        )

        decls.append(
            types.FunctionDeclaration(
                name="run_motion",
                description=(
                    "Execute an open-loop egocentric Motion_policy command (for turning, exploring, climbing, "
                    "digging down, or placing a held block). Holds still and wakes you when ticks finish."
                ),
                parameters_json_schema={
                    "type": "object",
                    "properties": {
                        "command": {
                            "type": "string",
                            "description": (
                                "Comma-separated Motion_policy tokens (e.g. 'turn right', 'move forward,jump', "
                                "'turn down,attack/mine'). Never repeat a token."
                            ),
                        },
                        "ticks": {
                            "type": "integer",
                            "description": "Duration in ticks (8-160; camera turns slew ~4-6 deg/tick).",
                        },
                        "wake_on_inv": {"type": "array", "items": watch_schema},
                        "observation": {"type": "string", "description": "Brief 1-sentence strategic observation."},
                    },
                    "required": ["command", "ticks", "observation"],
                },
            )
        )

        decls.append(
            types.FunctionDeclaration(
                name="finish_goal",
                description="Declare the overall objective complete ONLY after verifying every required item in inventory.",
                parameters_json_schema={
                    "type": "object",
                    "properties": {
                        "observation": {"type": "string", "description": "Verification summary of completed items."}
                    },
                    "required": ["observation"],
                },
            )
        )

        kwargs: dict[str, Any] = {
            "system_instruction": self.system_instruction,
            "tools": [types.Tool(function_declarations=decls)],
            "tool_config": types.ToolConfig(
                function_calling_config=types.FunctionCallingConfig(mode="ANY")
            ),
            "temperature": 0.2,
        }
        res_name = res_map.get(self.media_resolution)
        if res_name and hasattr(types, "MediaResolution"):
            kwargs["media_resolution"] = getattr(types.MediaResolution, res_name, res_name)
        if hasattr(types, "ThinkingConfig"):
            try:
                kwargs["thinking_config"] = types.ThinkingConfig(thinking_level=self.thinking_level)
            except Exception:
                kwargs["thinking_config"] = types.ThinkingConfig(thinking_budget=0)
        return types.GenerateContentConfig(**kwargs)

    @staticmethod
    def _parse_watches(raw: Any) -> list[ERInventoryWatch]:
        watches: list[ERInventoryWatch] = []
        for item in (raw or [])[:3]:
            if isinstance(item, dict) and item.get("item") and int(item.get("count", 0) or 0) > 0:
                try:
                    watches.append(ERInventoryWatch(item=str(item["item"]), count=max(1, min(64, int(item["count"])))))
                except Exception:
                    continue
        return watches

    @staticmethod
    def _build_state_prompt(
        goal: str,
        trigger_reason: str,
        inventory_summary: str,
        proprioception_text: str,
        memory_text: str,
        current_frame_id: str,
    ) -> str:
        proprio_line = f"Proprioception: {proprioception_text}\n" if proprioception_text else ""
        return (
            f"## Current State (CURRENT frame={current_frame_id})\n"
            f"Overall objective: {goal}\n"
            f"Trigger: {trigger_reason}\n"
            f"Ground-truth inventory: {inventory_summary}\n"
            f"{proprio_line}"
            f"{memory_text}\n\n"
            f"Call `execute_inventory_tools` if you need to craft/equip now, or conclude with "
            f"`ground_target`, `run_motion`, or `finish_goal`."
        )

    def decide(
        self,
        frame_id: str,
        frame_rgb: np.ndarray,
        pose: Any | None,
        goal: str,
        inventory_summary: str,
        memory_text: str,
        trigger_reason: str = "init",
        proprioception_text: str = "",
        history_frames: list[tuple[str, int, np.ndarray, Any | None]] | None = None,
        tool_executor: Any | None = None,
    ) -> tuple[ERDecision | None, dict[str, Any]]:
        """Run one REST decision turn (with optional in-turn inventory tool rounds)."""
        now = time.monotonic()
        if now < self.backoff_until:
            return None, {"skipped": "backoff", "remaining_sec": round(self.backoff_until - now, 1)}

        from google.genai import types

        parts: list[Any] = []
        if history_frames:
            for h_fid, age_ticks, hf, hpose in history_frames:
                h_bytes = _downscale_jpeg(hf, max_dim=self.history_frame_max_dim, quality=72)
                pose_note = (
                    f", pitch={hpose.pitch:+.0f}deg, yaw={hpose.yaw:+.0f}deg, y={hpose.y:.1f}"
                    if hpose is not None
                    else ""
                )
                parts.append(types.Part.from_text(text=f"Frame {h_fid} (T-{age_ticks / 20.0:.1f}s{pose_note}):"))
                parts.append(types.Part.from_bytes(data=h_bytes, mime_type="image/jpeg"))

        jpeg_bytes = _downscale_jpeg(frame_rgb, max_dim=self.frame_max_dim, quality=80)
        cur_pose_note = (
            f", pitch={pose.pitch:+.0f}deg, yaw={pose.yaw:+.0f}deg, y={pose.y:.1f}"
            if pose is not None
            else ""
        )
        parts.append(types.Part.from_text(text=f"Frame {frame_id} (T-0.0s, CURRENT{cur_pose_note}):"))
        parts.append(types.Part.from_bytes(data=jpeg_bytes, mime_type="image/jpeg"))

        state_prompt = self._build_state_prompt(
            goal=goal,
            trigger_reason=trigger_reason,
            inventory_summary=inventory_summary,
            proprioception_text=proprioception_text,
            memory_text=memory_text,
            current_frame_id=frame_id,
        )
        parts.append(types.Part.from_text(text=state_prompt))

        cfg = self._build_config()
        chat_contents: list[Any] = [types.Content(role="user", parts=parts)]

        self.stats.calls_total += 1
        t0 = time.perf_counter()
        total_in = 0
        total_cached = 0
        total_out = 0
        total_thoughts = 0
        tool_rounds = 0
        decision: ERDecision | None = None

        try:
            for _round in range(4):
                resp = self.client.models.generate_content(
                    model=self.model,
                    contents=chat_contents,
                    config=cfg,
                )
                usage = getattr(resp, "usage_metadata", None)
                total_in += int(getattr(usage, "prompt_token_count", 0) or 0)
                total_cached += int(getattr(usage, "cached_content_token_count", 0) or 0)
                total_out += int(getattr(usage, "candidates_token_count", 0) or 0)
                total_thoughts += int(getattr(usage, "thoughts_token_count", 0) or 0)

                fcs = list(getattr(resp, "function_calls", None) or [])
                if not fcs:
                    break

                if resp.candidates and resp.candidates[0].content is not None:
                    chat_contents.append(resp.candidates[0].content)

                # Execute any inventory tool calls first so failures prevent speculative finish_goal
                fn_resp_parts: list[Any] = []
                any_inv_tool_failed = False
                terminal_fc: Any | None = None

                for fc in fcs:
                    fc_args = dict(fc.args or {})
                    if fc.name == "execute_inventory_tools":
                        tool_rounds += 1
                        cmds = [str(x).strip() for x in (fc_args.get("commands") or []) if str(x).strip()][:8]
                        if tool_executor is not None and self.enable_tools:
                            tool_res = tool_executor(cmds)
                        else:
                            tool_res = {
                                "results": [{"cmd": c, "ok": False, "msg": "tools disabled"} for c in cmds],
                                "inventory": inventory_summary,
                                "held": "unknown",
                            }
                        if any(not r.get("ok", False) for r in (tool_res.get("results") or [])):
                            any_inv_tool_failed = True
                        fn_resp_parts.append(
                            types.Part.from_function_response(
                                name="execute_inventory_tools",
                                response=tool_res,
                            )
                        )
                    elif fc.name in ("ground_target", "run_motion", "finish_goal"):
                        if terminal_fc is None:
                            terminal_fc = fc
                    else:
                        fn_resp_parts.append(
                            types.Part.from_function_response(
                                name=fc.name,
                                response={"error": f"Unknown tool {fc.name}"},
                            )
                        )

                if terminal_fc is not None and not (any_inv_tool_failed and terminal_fc.name == "finish_goal"):
                    decision = self._parse_terminal_fc(terminal_fc, default_frame_id=frame_id)
                    break

                if fn_resp_parts:
                    chat_contents.append(types.Content(role="user", parts=fn_resp_parts))
                else:
                    break

            dt_ms = (time.perf_counter() - t0) * 1e3
            self.stats.latencies_ms.append(dt_ms)
            self.stats.input_tokens += total_in
            self.stats.cached_tokens += total_cached
            self.stats.output_tokens += total_out
            self.stats.thoughts_tokens += total_thoughts

            if decision is None:
                raise RuntimeError("ER REST turn ended without ground_target/run_motion/finish_goal")

            self.stats.calls_ok += 1
            self._consecutive_429 = 0
            return decision, {
                "latency_ms": round(dt_ms, 1),
                "input_tokens": total_in,
                "cached_tokens": total_cached,
                "output_tokens": total_out,
                "thoughts_tokens": total_thoughts,
                "jpeg_bytes": len(jpeg_bytes),
                "n_frames": 1 + len(history_frames or []),
                "native_tool_rounds": tool_rounds,
            }
        except Exception as exc:
            dt_ms = (time.perf_counter() - t0) * 1e3
            err_str = f"{type(exc).__name__}: {exc}"
            self.stats.last_error = err_str[:300]
            if "429" in err_str or "RESOURCE_EXHAUSTED" in err_str or "Quota" in err_str:
                self.stats.calls_429 += 1
                self._consecutive_429 += 1
                backoff = min(30.0, 6.0 * (2 ** (self._consecutive_429 - 1)))
                self.backoff_until = time.monotonic() + backoff
                return None, {
                    "error": "429_rate_limit",
                    "backoff_sec": backoff,
                    "latency_ms": round(dt_ms, 1),
                    "detail": err_str[:200],
                }
            self.stats.calls_err += 1
            return None, {"error": err_str[:200], "latency_ms": round(dt_ms, 1)}

    def _parse_terminal_fc(self, fc: Any, default_frame_id: str) -> ERDecision:
        args = dict(fc.args or {})
        obs = str(args.get("observation") or "").strip()
        watches = self._parse_watches(args.get("wake_on_inv"))

        if fc.name == "finish_goal":
            return ERDecision(
                kind="finish_goal",
                observation=obs or "Objective verified complete.",
                goal_complete=True,
            )

        if fc.name == "run_motion":
            cmd = _normalize_motion_command(str(args.get("command") or "")) or "move forward"
            ticks = max(8, min(160, int(args.get("ticks") or 30)))
            return ERDecision(
                kind="run_motion",
                observation=obs,
                motion_command=cmd,
                max_ticks=ticks,
                wake_on_inv=watches,
                goal_complete=False,
            )

        # ground_target
        pt = _sanitize_point_yx(args.get("point_yx"))
        raw_action = str(args.get("action") or "mine").strip().lower()
        action: Literal["mine", "hunt", "approach", "interact"] = (
            raw_action if raw_action in ("mine", "hunt", "approach", "interact") else "mine"
        )  # type: ignore[assignment]
        fid = str(args.get("frame_id") or default_frame_id).strip() or default_frame_id
        label = str(args.get("label") or "").strip()
        ticks = max(30, min(200, int(args.get("max_ticks") or 120)))
        if pt is None:
            # Degenerate missing point -> fall back to safe forward motion instead of blank mask
            return ERDecision(
                kind="run_motion",
                observation=obs or "Missing point_yx; exploring forward.",
                motion_command="move forward,jump",
                max_ticks=30,
                wake_on_inv=watches,
                goal_complete=False,
            )
        return ERDecision(
            kind="ground_target",
            observation=obs,
            frame_id=fid,
            point_yx=pt,
            action=action,
            label=label,
            max_ticks=ticks,
            wake_on_inv=watches,
            goal_complete=False,
        )
