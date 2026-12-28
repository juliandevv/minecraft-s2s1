"""System 2 cloud VLM orchestrator using google-genai (Gemini Flash-Lite).

Designed to run in a background thread completely decoupled from the 20 Hz
System 1 motor loop. Handles strict Pydantic JSON output, image downscaling,
token/latency telemetry, and graceful free-tier 429 rate-limit backoff.
"""

from __future__ import annotations

import io
import os
import time
from dataclasses import dataclass, field
from typing import Any, Literal

import numpy as np
from dotenv import load_dotenv
from PIL import Image
from pydantic import BaseModel, Field

from tools import ALLOWED_FALLBACK_HELP


class System2Decision(BaseModel):
    observation: str = Field(description="Brief 1-sentence description of what is visible and current progress.")
    status: Literal["in_progress", "done", "stalled"] = Field(description="Current objective status.")
    skill_prompt: str = Field(description="Exact skill string chosen from the allowed skill menu.")
    max_ticks: int = Field(default=200, ge=40, le=400, description="Suggested duration in ticks (20 ticks = 1 s).")
    fallback_command: str | None = Field(
        default=None,
        description="Optional deterministic tool command (e.g. 'craft:planks', 'equip:wooden_pickaxe') or null.",
    )


@dataclass
class System2Stats:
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


def downscale_jpeg(frame_rgb: np.ndarray, max_dim: int = 512, quality: int = 80) -> bytes:
    img = Image.fromarray(frame_rgb)
    w, h = img.size
    if max(w, h) > max_dim:
        scale = max_dim / float(max(w, h))
        img = img.resize((max(1, int(w * scale)), max(1, int(h * scale))), Image.BILINEAR)
    buf = io.BytesIO()
    img.save(buf, format="JPEG", quality=quality)
    return buf.getvalue()


class System2Orchestrator:
    def __init__(
        self,
        model: str,
        allowed_skills: list[str],
        media_resolution: str = "medium",
        thinking_level: str = "minimal",
        frame_max_dim: int = 512,
        enable_tools: bool = True,
        env_file: str | None = ".env",
    ) -> None:
        if env_file and os.path.exists(env_file):
            load_dotenv(env_file)
        api_key = os.environ.get("GEMINI_API_KEY")
        if not api_key:
            raise RuntimeError("GEMINI_API_KEY not found in environment or .env")

        from google import genai

        self.client = genai.Client(api_key=api_key)
        self.model = model
        self.allowed_skills = list(allowed_skills)
        self.media_resolution = media_resolution.upper()
        self.thinking_level = thinking_level.upper()
        self.frame_max_dim = frame_max_dim
        self.enable_tools = enable_tools
        self.stats = System2Stats()
        self.backoff_until = 0.0
        self._consecutive_429 = 0
        self._fallback_swivel_toggle = False

    def _build_config(self) -> Any:
        from google.genai import types

        res_map = {
            "LOW": "MEDIA_RESOLUTION_LOW",
            "MEDIUM": "MEDIA_RESOLUTION_MEDIUM",
            "HIGH": "MEDIA_RESOLUTION_HIGH",
        }
        kwargs: dict[str, Any] = {
            "response_mime_type": "application/json",
            "response_schema": System2Decision,
            "temperature": 0.2,
        }
        res_name = res_map.get(self.media_resolution)
        if res_name and hasattr(types, "MediaResolution"):
            kwargs["media_resolution"] = getattr(types.MediaResolution, res_name, res_name)

        if hasattr(types, "ThinkingConfig"):
            if "2.5" in self.model:
                kwargs["thinking_config"] = types.ThinkingConfig(thinking_budget=0)
            else:
                try:
                    kwargs["thinking_config"] = types.ThinkingConfig(thinking_level=self.thinking_level)
                except Exception:
                    kwargs["thinking_config"] = types.ThinkingConfig(thinking_budget=0)

        return types.GenerateContentConfig(**kwargs)

    def _build_prompt(
        self,
        goal: str,
        inventory_summary: str,
        current_skill: str,
        history: list[str],
        stalled: bool,
        ticks_on_skill: int = 0,
        ticks_since_inv_change: int = 0,
    ) -> str:
        skills_str = ", ".join(f'"{s}"' for s in self.allowed_skills)
        hist_str = "\n".join(f"- {h}" for h in history) if history else "- (none yet)"
        stall_note = (
            "WARNING: The 3-second visual stall watchdog fired! The agent appears stuck or spinning. "
            "Pick a DIFFERENT movement/recovery skill (e.g. 'look around', 'explore', 'walk forward').\n"
            if stalled
            else ""
        )
        progress_note = (
            f"NOTE: Inventory has NOT changed for {ticks_since_inv_change} ticks while running '{current_skill}' "
            f"(active for {ticks_on_skill} ticks). If the agent is stuck or not picking up drops, "
            f"briefly switch to 'climb up' (or 'swim' if in water) to reposition to fresh terrain, then resume gathering.\n"
            if min(ticks_on_skill, ticks_since_inv_change) >= 200
            else ""
        )
        tool_section = (
            f"Optional fallback_command (use ONLY when crafting or equipping is needed, otherwise null):\n"
            f"{ALLOWED_FALLBACK_HELP}\n"
            if self.enable_tools
            else "Always set fallback_command to null (no custom tools are enabled in this test).\n"
        )
        return (
            f"You are the System 2 high-level planner for a Minecraft survival agent.\n"
            f"Overall objective: {goal}\n"
            f"Current System 1 skill: \"{current_skill}\" (active for {ticks_on_skill} ticks, ~{ticks_on_skill/20:.0f}s)\n"
            f"Ground-truth inventory: {inventory_summary} (unchanged for {ticks_since_inv_change} ticks)\n"
            f"Recent history:\n{hist_str}\n"
            f"{stall_note}{progress_note}\n"
            f"Choose the next sub-goal strictly from this allowed skill menu:\n"
            f"[{skills_str}]\n\n"
            f"{tool_section}"
            f"Return valid JSON matching the schema."
        )

    def decide(
        self,
        frame_rgb: np.ndarray,
        goal: str,
        inventory_summary: str,
        current_skill: str,
        history: list[str],
        stalled: bool = False,
        ticks_on_skill: int = 0,
        ticks_since_inv_change: int = 0,
    ) -> tuple[System2Decision | None, dict[str, Any]]:
        """Call the VLM once. Returns (decision_or_none, meta_dict)."""
        now = time.monotonic()
        if now < self.backoff_until:
            return None, {"skipped": "backoff", "remaining_sec": round(self.backoff_until - now, 1)}

        from google.genai import types

        jpeg_bytes = downscale_jpeg(frame_rgb, max_dim=self.frame_max_dim)
        prompt = self._build_prompt(
            goal,
            inventory_summary,
            current_skill,
            history,
            stalled,
            ticks_on_skill=ticks_on_skill,
            ticks_since_inv_change=ticks_since_inv_change,
        )
        cfg = self._build_config()

        self.stats.calls_total += 1
        t0 = time.perf_counter()
        try:
            resp = self.client.models.generate_content(
                model=self.model,
                contents=[
                    types.Part.from_bytes(data=jpeg_bytes, mime_type="image/jpeg"),
                    prompt,
                ],
                config=cfg,
            )
            dt_ms = (time.perf_counter() - t0) * 1e3
            self.stats.latencies_ms.append(dt_ms)

            usage = getattr(resp, "usage_metadata", None)
            in_tok = int(getattr(usage, "prompt_token_count", 0) or 0)
            out_tok = int(getattr(usage, "candidates_token_count", 0) or 0)
            self.stats.input_tokens += in_tok
            self.stats.output_tokens += out_tok

            decision = resp.parsed if getattr(resp, "parsed", None) is not None else System2Decision.model_validate_json(resp.text)

            # Enforce constrained skill menu
            if decision.skill_prompt not in self.allowed_skills:
                decision.skill_prompt = current_skill if current_skill in self.allowed_skills else self.allowed_skills[0]

            self.stats.calls_ok += 1
            self._consecutive_429 = 0
            return decision, {
                "latency_ms": round(dt_ms, 1),
                "input_tokens": in_tok,
                "output_tokens": out_tok,
                "jpeg_bytes": len(jpeg_bytes),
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
                return None, {"error": "429_rate_limit", "backoff_sec": backoff, "latency_ms": round(dt_ms, 1), "detail": err_str[:200]}
            self.stats.calls_err += 1
            return None, {"error": err_str[:200], "latency_ms": round(dt_ms, 1)}


class SpatialSystem2Decision(BaseModel):
    """HiSTEVE-style spatial System 2 decision with visual verification and 2D pointing."""

    observation: str = Field(
        description="Brief 1-sentence description of what is visible in the frame and current progress."
    )
    prev_outcome: Literal["succeeded", "in_progress", "failed", "none"] = Field(
        default="none",
        description="Visual verification of the previous subtask ('none' on the first step).",
    )
    subtask_id: str = Field(
        description="Subtask ID strictly from the allowed subtask catalog."
    )
    interaction_type: Literal["none", "approach", "mine", "hunt", "interact"] = Field(
        default="none",
        description="ROCKET-3 interaction mode matching the chosen subtask.",
    )
    target_label: str = Field(
        default="",
        description="Short name of the visual target (e.g. 'oak_log', 'sheep', 'crafting_table') or '' if exploring.",
    )
    target_point_yx: list[int] | None = Field(
        default=None,
        description="Optional normalized [y, x] point in 0..1000 on the visible target, or null if not visible.",
    )
    target_bbox_yxyx: list[int] | None = Field(
        default=None,
        description="Optional normalized [ymin, xmin, ymax, xmax] bounding box in 0..1000 around the visible target, or null.",
    )
    fallback_command: str | None = Field(
        default=None,
        description="Optional deterministic tool command (e.g. 'craft:planks', 'equip:wooden_pickaxe') or null.",
    )
    max_ticks: int = Field(
        default=160,
        ge=40,
        le=400,
        description="Subtask tick budget (20 ticks = 1 s).",
    )


def _sanitize_point_yx(pt: list[int] | None) -> list[int] | None:
    if not pt or len(pt) != 2:
        return None
    y, x = int(pt[0]), int(pt[1])
    return [max(0, min(1000, y)), max(0, min(1000, x))]


def _sanitize_bbox_yxyx(box: list[int] | None) -> list[int] | None:
    if not box or len(box) != 4:
        return None
    y0, x0, y1, x1 = (max(0, min(1000, int(v))) for v in box)
    if y1 <= y0 or x1 <= x0:
        return None
    return [y0, x0, y1, x1]


class SpatialSystem2Orchestrator:
    """Async VLM planner producing HiSTEVE subtask + 2D spatial pointing decisions."""

    def __init__(
        self,
        model: str,
        subtask_catalog: dict[str, Any],
        media_resolution: str = "medium",
        thinking_level: str = "minimal",
        frame_max_dim: int = 512,
        enable_tools: bool = True,
        env_file: str | None = ".env",
    ) -> None:
        if env_file and os.path.exists(env_file):
            load_dotenv(env_file)
        api_key = os.environ.get("GEMINI_API_KEY")
        if not api_key:
            raise RuntimeError("GEMINI_API_KEY not found in environment or .env")

        from google import genai

        self.client = genai.Client(api_key=api_key)
        self.model = model
        self.subtask_catalog = dict(subtask_catalog)
        self.media_resolution = media_resolution.upper()
        self.thinking_level = thinking_level.upper()
        self.frame_max_dim = frame_max_dim
        self.enable_tools = enable_tools
        self.stats = System2Stats()
        self.backoff_until = 0.0
        self._consecutive_429 = 0
        self._fallback_swivel_toggle = False

    def _build_config(self) -> Any:
        from google.genai import types

        res_map = {
            "LOW": "MEDIA_RESOLUTION_LOW",
            "MEDIUM": "MEDIA_RESOLUTION_MEDIUM",
            "HIGH": "MEDIA_RESOLUTION_HIGH",
        }
        kwargs: dict[str, Any] = {
            "response_mime_type": "application/json",
            "response_schema": SpatialSystem2Decision,
            "temperature": 0.2,
        }
        res_name = res_map.get(self.media_resolution)
        if res_name and hasattr(types, "MediaResolution"):
            kwargs["media_resolution"] = getattr(types.MediaResolution, res_name, res_name)

        if hasattr(types, "ThinkingConfig"):
            if "2.5" in self.model:
                kwargs["thinking_config"] = types.ThinkingConfig(thinking_budget=0)
            else:
                try:
                    kwargs["thinking_config"] = types.ThinkingConfig(thinking_level=self.thinking_level)
                except Exception:
                    kwargs["thinking_config"] = types.ThinkingConfig(thinking_budget=0)

        return types.GenerateContentConfig(**kwargs)

    def _build_prompt(
        self,
        goal: str,
        inventory_summary: str,
        memory_text: str,
        handoff_reason: str,
        ticks_on_subtask: int = 0,
        policy_summary: str = "",
        proprioception_text: str = "",
        craftable_text: str = "",
        has_history_frames: bool = False,
    ) -> str:
        catalog_lines = [
            f'- "{sid}" (interaction_type="{spec.interaction_type}", default_ticks={spec.default_budget_ticks}, '
            f'done_when="{spec.completion_criterion}"): {spec.description}'
            for sid, spec in self.subtask_catalog.items()
        ]
        catalog_str = "\n".join(catalog_lines)
        tool_section = (
            f"Optional fallback_command (use ONLY when crafting or equipping is needed, otherwise null):\n"
            f"{ALLOWED_FALLBACK_HELP}\n"
            if self.enable_tools
            else "Always set fallback_command to null.\n"
        )
        policy_line = f"System 1 telemetry: {policy_summary}\n" if policy_summary else ""
        proprio_line = f"Proprioception: {proprioception_text}\n" if proprioception_text else ""
        craft_line = f"Craftable right now from inventory: {craftable_text}\n" if craftable_text else ""
        ego_hint = (
            "If stuck in leaves/wall, looking steeply up/down, or no target is visible, use an ego-reposition subtask "
            "('back_up', 'jump_forward', 'dig_down', 'staircase_out', 'turn_left', 'turn_right', 'level_pitch', or 'look_down') with null target_point_yx. "
            "When you have a pickaxe and need stone/cobblestone but only see grass/dirt/trees (no exposed gray stone), use 'dig_down' to excavate through dirt until gray stone is exposed or cobblestone is mined! "
            "If trapped inside a deep mining pit/hole and you need to return to the surface (e.g. to hunt mobs or find trees), use 'staircase_out' to carve stairs upward and climb out! "
            "If pose_stall occurred on a ledge/terrain, use 'jump_forward' to climb out (or 'back_up' if blocked by a solid wall).\n"
            if any(getattr(s, "is_ego_primitive", False) for s in self.subtask_catalog.values())
            else ""
        )
        frame_note = (
            "Images above show recent history (T-3s, T-1.5s) followed by the CURRENT frame (last image). "
            "Always point target_point_yx on the LAST (CURRENT) image.\n"
            if has_history_frames
            else ""
        )
        return (
            f"You are the System 2 spatial planner for a Minecraft survival agent.\n"
            f"{frame_note}"
            f"Overall objective: {goal}\n"
            f"Handoff trigger: {handoff_reason} (current subtask elapsed={ticks_on_subtask} ticks)\n"
            f"Ground-truth inventory: {inventory_summary}\n"
            f"{craft_line}"
            f"{proprio_line}"
            f"{policy_line}"
            f"{memory_text}\n\n"
            f"Allowed subtask catalog:\n{catalog_str}\n\n"
            f"Instructions:\n"
            f"1. Visually verify whether the previous subtask succeeded, is in_progress, failed, or none.\n"
            f"2. Check ground-truth inventory & craftable recipes against ALL parts of the objective. As soon as a needed "
            f"recipe appears in 'Craftable right now' (e.g. craft:planks, craft:sticks, craft:crafting_table, "
            f"craft:wooden_pickaxe, craft:stone_pickaxe), emit that fallback_command immediately — never repeat a failed craft! "
            f"Always equip:wooden_pickaxe BEFORE mining stone.\n"
            f"3. Choose the next subtask_id from the catalog and matching interaction_type.\n"
            f"4. For target-directed subtasks (acquire_resource, approach_target, hunt_target, interact_target, explore_for), "
            f"ALWAYS provide normalized 0..1000 target_point_yx=[y, x] (and optional tight target_bbox_yxyx) on the CURRENT frame.\n"
            f"{ego_hint}"
            f"{tool_section}"
            f"Return valid JSON matching the schema."
        )

    def decide(
        self,
        frame_rgb: np.ndarray,
        goal: str,
        inventory_summary: str,
        memory_text: str,
        handoff_reason: str = "poll",
        ticks_on_subtask: int = 0,
        policy_summary: str = "",
        history_frames: list[np.ndarray] | None = None,
        proprioception_text: str = "",
        craftable_text: str = "",
    ) -> tuple[SpatialSystem2Decision | None, dict[str, Any]]:
        """Call the VLM once. Returns (SpatialSystem2Decision | None, meta_dict)."""
        now = time.monotonic()
        if now < self.backoff_until:
            return None, {"skipped": "backoff", "remaining_sec": round(self.backoff_until - now, 1)}

        from google.genai import types

        jpeg_bytes = downscale_jpeg(frame_rgb, max_dim=self.frame_max_dim)
        contents: list[Any] = []
        has_hist = bool(history_frames)
        if history_frames:
            for idx, hf in enumerate(history_frames):
                h_bytes = downscale_jpeg(hf, max_dim=256, quality=70)
                contents.append(f"History frame {idx + 1} (older):")
                contents.append(types.Part.from_bytes(data=h_bytes, mime_type="image/jpeg"))
            contents.append("CURRENT frame (point target_point_yx on THIS image):")
        contents.append(types.Part.from_bytes(data=jpeg_bytes, mime_type="image/jpeg"))

        prompt = self._build_prompt(
            goal=goal,
            inventory_summary=inventory_summary,
            memory_text=memory_text,
            handoff_reason=handoff_reason,
            ticks_on_subtask=ticks_on_subtask,
            policy_summary=policy_summary,
            proprioception_text=proprioception_text,
            craftable_text=craftable_text,
            has_history_frames=has_hist,
        )
        contents.append(prompt)
        cfg = self._build_config()

        self.stats.calls_total += 1
        t0 = time.perf_counter()
        try:
            resp = self.client.models.generate_content(
                model=self.model,
                contents=contents,
                config=cfg,
            )
            dt_ms = (time.perf_counter() - t0) * 1e3
            self.stats.latencies_ms.append(dt_ms)

            usage = getattr(resp, "usage_metadata", None)
            in_tok = int(getattr(usage, "prompt_token_count", 0) or 0)
            out_tok = int(getattr(usage, "candidates_token_count", 0) or 0)
            self.stats.input_tokens += in_tok
            self.stats.output_tokens += out_tok

            decision = (
                resp.parsed
                if getattr(resp, "parsed", None) is not None
                else SpatialSystem2Decision.model_validate_json(resp.text)
            )

            # Enforce catalog membership & sanitize spatial coordinates
            if decision.subtask_id not in self.subtask_catalog:
                decision.subtask_id = "explore_for"
            spec = self.subtask_catalog[decision.subtask_id]
            decision.interaction_type = spec.interaction_type
            decision.target_point_yx = _sanitize_point_yx(decision.target_point_yx)
            decision.target_bbox_yxyx = _sanitize_bbox_yxyx(decision.target_bbox_yxyx)
            if spec.requires_target_mask and decision.target_point_yx is None and decision.target_bbox_yxyx is None:
                # Never send a blank mask to ROCKET-3: alternate left/right swivel-to edge waypoint
                self._fallback_swivel_toggle = not self._fallback_swivel_toggle
                decision.target_point_yx = [480, 120] if self._fallback_swivel_toggle else [480, 880]
            elif not spec.requires_target_mask:
                decision.target_point_yx = None
                decision.target_bbox_yxyx = None

            self.stats.calls_ok += 1
            self._consecutive_429 = 0
            return decision, {
                "latency_ms": round(dt_ms, 1),
                "input_tokens": in_tok,
                "output_tokens": out_tok,
                "jpeg_bytes": len(jpeg_bytes),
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


class StrategicStep(BaseModel):
    """One step in an S3 receding-horizon high-level action chunk (CraftJarvis vocabulary)."""

    mode: Literal["grounding", "motion"] = Field(
        description=(
            "'grounding' to visually lock onto a visible target via OpenHA -> ROCKET-3; "
            "'motion' to execute an open-loop egocentric Motion_policy command."
        )
    )
    command: str = Field(
        description=(
            "CraftJarvis vocabulary command. For mode='grounding', a concise imperative "
            "(e.g. 'Mine the oak log from the tree.', 'Mine the stone block.', 'Kill the sheep.'). "
            "For mode='motion', comma-separated Motion_policy actions "
            "(e.g. 'turn right', 'turn up', 'move forward,jump', 'turn down,attack/mine')."
        )
    )
    target_hint: str = Field(
        default="",
        description="Short visual target class for mode='grounding' (e.g. 'oak_log', 'stone', 'sheep'), or '' for motion.",
    )
    ticks: int = Field(
        default=80,
        ge=8,
        le=200,
        description="Step duration in ticks (20 ticks = 1 s). Camera turns slew ~4-6 deg/tick (use 10-20t for pitch/yaw framing); grounding steps 80-160t.",
    )


class InventoryWatch(BaseModel):
    """S3-declared inventory threshold that wakes S3 as soon as reached."""

    item: str = Field(
        description="Exact item ID (e.g. 'cobblestone', 'oak_log') or tag ('#logs', '#planks')."
    )
    count: int = Field(
        ge=1,
        le=64,
        description="Minimum total count in inventory that triggers an immediate S3 wake.",
    )


class StrategicSystem3Decision(BaseModel):
    """Cloud System 3 strategic planner decision for the 3-layer S3 -> S2 -> S1 split."""

    observation: str = Field(
        description="Brief 1-sentence strategic status of overall objective progression and body/environment state."
    )
    plan_steps: list[StrategicStep] = Field(
        default_factory=list,
        description=(
            "Ordered receding-horizon chunk of 1-3 CraftJarvis steps executed sequentially "
            "(superseded when a fresh S3 update arrives)."
        ),
    )
    wake_on_inv: list[InventoryWatch] = Field(
        default_factory=list,
        description=(
            "Optional 0-3 inventory thresholds to wake S3 immediately once reached "
            "(e.g. [{'item': '#logs', 'count': 3}] or [{'item': 'cobblestone', 'count': 8}]). "
            "Use this to own your own milestone wakes instead of waiting for periodic polls."
        ),
    )
    fallback_commands: list[str] = Field(
        default_factory=list,
        description=(
            "Optional ordered list (0-8) of deterministic crafting/equip commands executed synchronously "
            "BEFORE plan_steps[0] (used in json_batch mode; leave empty in native_tools mode)."
        ),
    )
    goal_complete: bool = Field(
        default=False,
        description=(
            "True ONLY when EVERY required item in the objective is verified present in Ground-truth inventory "
            "(never set optimistically before confirming crafts succeeded)."
        ),
    )


def _normalize_motion_command(cmd: str) -> str:
    """Normalize and deduplicate CraftJarvis Motion_policy tokens while preserving order.

    ``Motion_policy`` controls magnitude via ``ticks``, so repeated tokens like
    ``'turn left,turn left'`` degrade conditioning; collapse them to ``'turn left'``.
    """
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


def resolve_plan_steps(decision: StrategicSystem3Decision) -> list[StrategicStep]:
    """Normalize an S3 decision into an ordered 1-3 step CraftJarvis action chunk.

    Uses ``decision.plan_steps`` when present; otherwise converts legacy
    ``s2_mode`` / ``motion_command`` / ``tactical_directive`` fields seamlessly.
    """
    steps: list[StrategicStep] = []
    raw_steps = getattr(decision, "plan_steps", None) or []
    for st in raw_steps[:3]:
        mode = "motion" if st.mode == "motion" else "grounding"
        cmd = _normalize_motion_command(st.command) if mode == "motion" else (st.command or "").strip()
        if not cmd:
            continue
        ticks = max(8, min(200, int(st.ticks or (40 if mode == "motion" else 100))))
        fallback_hint = str(getattr(decision, "target_hint", "") or "")
        hint = (st.target_hint or ("" if mode == "motion" else fallback_hint)).strip()
        steps.append(StrategicStep(mode=mode, command=cmd, target_hint=hint, ticks=ticks))

    if steps:
        return steps

    # Legacy fallback conversion
    s3_mode = str(getattr(decision, "s2_mode", "grounding") or "grounding").strip().lower()
    m_cmd = _normalize_motion_command(str(getattr(decision, "motion_command", "") or ""))
    m_ticks = max(15, min(200, int(getattr(decision, "motion_ticks", 60) or 60)))
    g_cmd = str(getattr(decision, "tactical_directive", "") or "").strip()
    g_hint = str(getattr(decision, "target_hint", "") or "").strip()

    if s3_mode in ("motion", "motion_then_ground") and m_cmd:
        steps.append(StrategicStep(mode="motion", command=m_cmd, target_hint="", ticks=m_ticks))
        if s3_mode == "motion_then_ground" and g_cmd:
            steps.append(StrategicStep(mode="grounding", command=g_cmd, target_hint=g_hint, ticks=120))
    elif g_cmd:
        steps.append(StrategicStep(mode="grounding", command=g_cmd, target_hint=g_hint, ticks=120))
    return steps


class StrategicSystem3Orchestrator:
    """Async cloud VLM (Gemini) owning long-horizon tech-tree planning & batched crafting."""

    def __init__(
        self,
        model: str,
        media_resolution: str = "medium",
        thinking_level: str = "minimal",
        frame_max_dim: int = 512,
        enable_tools: bool = True,
        tool_mode: str = "json_batch",
        env_file: str | None = ".env",
    ) -> None:
        if env_file and os.path.exists(env_file):
            load_dotenv(env_file)
        api_key = os.environ.get("GEMINI_API_KEY")
        if not api_key:
            raise RuntimeError("GEMINI_API_KEY not found in environment or .env")

        from google import genai

        self.client = genai.Client(api_key=api_key)
        self.model = model
        self.media_resolution = media_resolution.upper()
        self.thinking_level = thinking_level.upper()
        self.frame_max_dim = frame_max_dim
        self.enable_tools = enable_tools
        self.tool_mode = str(tool_mode or "json_batch").strip().lower()
        self.stats = System2Stats()
        self.backoff_until = 0.0
        self._consecutive_429 = 0

    def _build_config(self) -> Any:
        from google.genai import types

        res_map = {
            "LOW": "MEDIA_RESOLUTION_LOW",
            "MEDIUM": "MEDIA_RESOLUTION_MEDIUM",
            "HIGH": "MEDIA_RESOLUTION_HIGH",
        }
        kwargs: dict[str, Any] = {
            "response_mime_type": "application/json",
            "response_schema": StrategicSystem3Decision,
            "temperature": 0.2,
        }
        res_name = res_map.get(self.media_resolution)
        if res_name and hasattr(types, "MediaResolution"):
            kwargs["media_resolution"] = getattr(types.MediaResolution, res_name, res_name)

        if hasattr(types, "ThinkingConfig"):
            if "2.5" in self.model:
                kwargs["thinking_config"] = types.ThinkingConfig(thinking_budget=0)
            else:
                try:
                    kwargs["thinking_config"] = types.ThinkingConfig(thinking_level=self.thinking_level)
                except Exception:
                    kwargs["thinking_config"] = types.ThinkingConfig(thinking_budget=0)

        return types.GenerateContentConfig(**kwargs)

    def _build_native_tools_config(self) -> Any:
        from google.genai import types

        res_map = {
            "LOW": "MEDIA_RESOLUTION_LOW",
            "MEDIUM": "MEDIA_RESOLUTION_MEDIUM",
            "HIGH": "MEDIA_RESOLUTION_HIGH",
        }
        step_schema = {
            "type": "object",
            "properties": {
                "mode": {"type": "string", "enum": ["grounding", "motion"]},
                "command": {"type": "string"},
                "target_hint": {"type": "string"},
                "ticks": {"type": "integer"},
            },
            "required": ["mode", "command", "ticks"],
        }
        watch_schema = {
            "type": "object",
            "properties": {
                "item": {"type": "string"},
                "count": {"type": "integer"},
            },
            "required": ["item", "count"],
        }
        fn_tools = types.FunctionDeclaration(
            name="execute_inventory_tools",
            description=(
                "Execute 1-8 deterministic crafting/smelting/equipping commands immediately on the body "
                "and return per-command success/error plus the updated inventory and held item."
            ),
            parameters_json_schema={
                "type": "object",
                "properties": {
                    "commands": {
                        "type": "array",
                        "items": {"type": "string"},
                        "description": f"Ordered list of commands from: {ALLOWED_FALLBACK_HELP}",
                    }
                },
                "required": ["commands"],
            },
        )
        fn_submit = types.FunctionDeclaration(
            name="submit_decision",
            description="Submit the final strategic decision (plan_steps, wake_on_inv, goal_complete) for this turn.",
            parameters_json_schema={
                "type": "object",
                "properties": {
                    "observation": {"type": "string"},
                    "plan_steps": {"type": "array", "items": step_schema},
                    "wake_on_inv": {"type": "array", "items": watch_schema},
                    "goal_complete": {"type": "boolean"},
                },
                "required": ["observation", "plan_steps", "goal_complete"],
            },
        )
        kwargs: dict[str, Any] = {
            "tools": [types.Tool(function_declarations=[fn_tools, fn_submit])],
            "tool_config": types.ToolConfig(
                function_calling_config=types.FunctionCallingConfig(mode="ANY")
            ),
            "temperature": 0.2,
        }
        res_name = res_map.get(self.media_resolution)
        if res_name and hasattr(types, "MediaResolution"):
            kwargs["media_resolution"] = getattr(types.MediaResolution, res_name, res_name)
        if hasattr(types, "ThinkingConfig"):
            if "2.5" in self.model:
                kwargs["thinking_config"] = types.ThinkingConfig(thinking_budget=0)
            else:
                try:
                    kwargs["thinking_config"] = types.ThinkingConfig(thinking_level=self.thinking_level)
                except Exception:
                    kwargs["thinking_config"] = types.ThinkingConfig(thinking_budget=0)
        return types.GenerateContentConfig(**kwargs)

    def _build_prompt(
        self,
        goal: str,
        current_directive: str,
        inventory_summary: str,
        craftable_text: str,
        memory_text: str,
        trigger_reason: str,
        proprioception_text: str = "",
        has_history_frames: bool = False,
    ) -> str:
        is_native = self.tool_mode == "native_tools" and self.enable_tools
        if not self.enable_tools:
            tool_interface_line = "(a) no inventory tools are enabled (leave `fallback_commands=[]`), and\n"
            tool_section = "Always return fallback_commands=[].\n"
            tool_spec_line = ""
        elif is_native:
            tool_interface_line = (
                "(a) `execute_inventory_tools(commands)`: call this tool to run crafting/smelting/equipping "
                "immediately and inspect the exact results + updated inventory before submitting your plan, and\n"
            )
            tool_section = f"Allowed commands for `execute_inventory_tools`: {ALLOWED_FALLBACK_HELP}\n"
            tool_spec_line = (
                "- **Inventory tools (`execute_inventory_tools`)**:\n"
                "  * Call `execute_inventory_tools(commands)` whenever you want to craft, smelt, or equip. You will "
                "immediately see per-command OK/FAIL and the updated inventory + `held` item, so you can fix any "
                "missing intermediate (e.g. sticks) and verify completion before calling `submit_decision`.\n"
                "  * Recipes: `craft:planks` (1 log -> 4 planks), `craft:sticks` (2 planks -> 4 sticks), "
                "`craft:crafting_table` (4 planks), `craft:wooden_pickaxe` (3 planks + 2 sticks, needs table), "
                "`craft:stone_pickaxe` (3 cobblestone + 2 sticks, needs table), `craft:stone_sword` (2 cobblestone + "
                "1 stick, needs table), `craft:furnace` (8 cobblestone, needs table), `craft:torch` (1 coal + 1 stick). "
                "Crafting does NOT auto-equip — include `equip:<item>` in the batch when you want to hold it.\n"
            )
        else:
            tool_interface_line = (
                "(a) `fallback_commands`: 0-8 synchronous crafting/equipping commands executed IMMEDIATELY before "
                "`plan_steps[0]` (if any command fails, the body wakes you with `tool_failed` and will NOT exit on `goal_complete`), and\n"
            )
            tool_section = f"Allowed commands for `fallback_commands`: {ALLOWED_FALLBACK_HELP}\n"
            tool_spec_line = (
                "- **Inventory tools (`fallback_commands`)**:\n"
                "  * Execute synchronously before `plan_steps[0]`. Recipes: `craft:planks` (1 log -> 4 planks), "
                "`craft:sticks` (2 planks -> 4 sticks), `craft:crafting_table` (4 planks), `craft:wooden_pickaxe` "
                "(3 planks + 2 sticks, needs table), `craft:stone_pickaxe` (3 cobblestone + 2 sticks, needs table), "
                "`craft:stone_sword` (2 cobblestone + 1 stick, needs table), `craft:furnace` (8 cobblestone, needs table), "
                "`craft:torch` (1 coal + 1 stick). Crafting does NOT auto-equip — include `equip:<item>` in the same batch.\n"
            )

        craft_line = f"Craftable right now from inventory: {craftable_text}\n" if craftable_text else ""
        proprio_line = f"Proprioception: {proprioception_text}\n" if proprioception_text else ""
        history_line = (
            "Visual window: the images above are a rolling sequence of recent frames (oldest -> newest) "
            "ending with the CURRENT frame; use them to judge actual movement, camera turns, and whether your last chunk succeeded.\n"
            if has_history_frames
            else ""
        )
        output_closing = (
            "Call `execute_inventory_tools` if you need to craft/equip now, or call `submit_decision` with your final plan."
            if is_native
            else "Return valid JSON matching the schema."
        )
        return (
            f"You are System 3, the high-level strategic player for a Minecraft survival agent.\n"
            f"{history_line}"
            f"You own long-horizon planning, crafting/equipping, milestone wake thresholds, and goal completion. "
            f"You control your body by emitting:\n"
            f"{tool_interface_line}"
            f"(b) `plan_steps`: an ordered receding-horizon chunk of 1-3 CraftJarvis steps for your lower layers, and\n"
            f"(c) `wake_on_inv`: optional inventory thresholds (e.g. `#logs >= 3`, `cobblestone >= 13`) to wake you immediately when reached.\n\n"
            f"## Body Spec (Timing, Coordinates & Lower Layers)\n"
            f"- **Async timing & wakes**: Your calls take ~2.5-4 s (50-80 ticks; 20 ticks = 1 s). A fresh S3 reply replaces "
            f"remaining steps from the previous chunk. If a `motion`-only chunk finishes before your next reply arrives, "
            f"the body **holds still (no-op)** and wakes you (`motion_chunk_done`). The body ONLY wakes you on: periodic "
            f"polls, `motion_chunk_done`, `hazard`, `repeated_pose_stall`, `target_not_visible`, `tool_failed`, and your "
            f"own `wake_on_inv` thresholds — so set `wake_on_inv` whenever you want an immediate wake on a gathering milestone.\n"
            f"- **Pose & hand**: `pitch=0deg` is level horizon, `+90deg` is straight down, `-90deg` is straight up; "
            f"`yaw` increases turning right and decreases turning left; `y` is altitude in blocks; `held` is the item "
            f"currently in your active hand (`empty_hand` if empty).\n"
            f"- **`mode='grounding'` -> Local S2 (OpenHA-7B) + S1 (ROCKET-3)**:\n"
            f"  * OpenHA sees ONLY the single current 384x216 frame and a short CraftJarvis imperative "
            f"(`Mine the <block>.`, `Kill the <mob>.`, `Approach the <object>.`) plus `target_hint` — extra prose or "
            f"spatial instructions are ignored.\n"
            f"  * OpenHA strictly matches `target_hint`'s class (`oak_log`, `stone`, `dirt`, `sheep`, etc.) and ONLY "
            f"locks onto targets CURRENTLY VISIBLE in the frame. If the requested class is not visible, OpenHA rejects "
            f"wrong-class blocks and wakes you (`target_not_visible`).\n"
            f"  * Once locked, ROCKET-3 runs closed-loop visuomotor control (~100t budget) and re-grounds automatically "
            f"on visibility loss, stall, or inventory gain.\n"
            f"- **`mode='motion'` -> Local S1 (`Motion_policy-2509`)**:\n"
            f"  * Open-loop egocentric motor policy taking comma-separated tokens: `move forward`, `move backward`, "
            f"`move left`, `move right`, `sprint`, `sneak`, `jump`, `turn up`, `turn down`, `turn left`, `turn right`, "
            f"`attack/mine`, `place/use`.\n"
            f"  * Never repeat a token inside one command — `ticks` controls duration/magnitude. Camera turns slew at "
            f"**~4-6 deg/tick (~80-120 deg/s)**, so `10-20` ticks changes pitch/yaw by ~50-100 deg.\n"
            f"  * Open-loop: does not visually track targets or check obstacles while running. `place/use` places "
            f"whatever block is currently in `held` (equip a placeable block first); mining harder blocks requires "
            f"equipping the appropriate tool first.\n"
            f"{tool_spec_line}\n"
            f"## General Survival Principles\n"
            f"1. **Tech tree & focus**: Plan exact material budgets before crafting intermediates, batch craft+equip "
            f"chains in dependency order, never duplicate single-instance tools/stations already owned, and stay focused "
            f"on the next unmet goal stage.\n"
            f"2. **Spatial & bodily reasoning**: Use the visual history frames, Proprioception (`held`, `pitch/yaw/y`, "
            f"`hp/water/air`), and the Last Chunk Report (`dPitch/dYaw/dY/dXZ`, `dInv`, S2 grounding feedback) to judge "
            f"what actually happened and adapt your next chunk. Remember standard Minecraft physics (1-block jump limit, "
            f"tool tiers, hazards).\n"
            f"3. **Clean chunks**: Chain 1-3 complementary steps in `plan_steps` (e.g. orient/reposition with `motion`, "
            f"then interact with `grounding`). Never put crafting/equipping in `plan_steps`.\n"
            f"4. **Completion**: Set `goal_complete=true` ONLY when EVERY required item in the objective is verified "
            f"present in Ground-truth inventory (never set optimistically before confirming crafts succeeded).\n\n"
            f"## Current State\n"
            f"Overall objective: {goal}\n"
            f"Trigger: {trigger_reason}\n"
            f"Previous S3 directive: {current_directive}\n"
            f"Ground-truth inventory: {inventory_summary}\n"
            f"{craft_line}"
            f"{proprio_line}"
            f"{memory_text}\n\n"
            f"{tool_section}"
            f"{output_closing}"
        )

    def decide(
        self,
        frame_rgb: np.ndarray,
        goal: str,
        current_directive: str,
        inventory_summary: str,
        memory_text: str,
        trigger_reason: str = "init",
        craftable_text: str = "",
        proprioception_text: str = "",
        history_frames: list[tuple[int, np.ndarray, Any]] | None = None,
        tool_executor: Any | None = None,
    ) -> tuple[StrategicSystem3Decision | None, dict[str, Any]]:
        now = time.monotonic()
        if now < self.backoff_until:
            return None, {"skipped": "backoff", "remaining_sec": round(self.backoff_until - now, 1)}

        from google.genai import types

        jpeg_bytes = downscale_jpeg(frame_rgb, max_dim=self.frame_max_dim)
        contents: list[Any] = []
        has_hist = bool(history_frames)
        if history_frames:
            for age_ticks, hf, hpose in history_frames:
                h_bytes = downscale_jpeg(hf, max_dim=256, quality=70)
                pose_note = (
                    f", pitch={hpose.pitch:+.0f}deg, yaw={hpose.yaw:+.0f}deg, y={hpose.y:.1f}"
                    if hpose is not None
                    else ""
                )
                contents.append(f"History frame (T-{age_ticks / 20.0:.1f}s{pose_note}):")
                contents.append(types.Part.from_bytes(data=h_bytes, mime_type="image/jpeg"))
            contents.append("CURRENT frame (T-0.0s):")
        contents.append(types.Part.from_bytes(data=jpeg_bytes, mime_type="image/jpeg"))

        prompt = self._build_prompt(
            goal=goal,
            current_directive=current_directive,
            inventory_summary=inventory_summary,
            craftable_text=craftable_text,
            memory_text=memory_text,
            trigger_reason=trigger_reason,
            proprioception_text=proprioception_text,
            has_history_frames=has_hist,
        )
        contents.append(prompt)

        use_native_tools = self.tool_mode == "native_tools" and self.enable_tools and tool_executor is not None
        cfg = self._build_native_tools_config() if use_native_tools else self._build_config()

        self.stats.calls_total += 1
        t0 = time.perf_counter()
        try:
            if use_native_tools:
                # Multi-turn native function calling: execute_inventory_tools -> inspect -> submit_decision
                chat_contents: list[Any] = [types.Content(role="user", parts=[
                    c if isinstance(c, types.Part) else types.Part.from_text(text=str(c))
                    for c in contents
                ])]
                total_in = 0
                total_out = 0
                tool_rounds = 0
                decision: StrategicSystem3Decision | None = None
                for _round in range(4):
                    resp = self.client.models.generate_content(
                        model=self.model,
                        contents=chat_contents,
                        config=cfg,
                    )
                    usage = getattr(resp, "usage_metadata", None)
                    total_in += int(getattr(usage, "prompt_token_count", 0) or 0)
                    total_out += int(getattr(usage, "candidates_token_count", 0) or 0)

                    fcs = list(getattr(resp, "function_calls", None) or [])
                    if not fcs:
                        break
                    # Append model's function-call turn verbatim (preserves thought_signature)
                    if resp.candidates and resp.candidates[0].content is not None:
                        chat_contents.append(resp.candidates[0].content)

                    fn_resp_parts: list[Any] = []
                    for fc in fcs:
                        fc_args = dict(fc.args or {})
                        if fc.name == "submit_decision":
                            fc_args.setdefault("fallback_commands", [])
                            decision = StrategicSystem3Decision.model_validate(fc_args)
                            break
                        if fc.name == "execute_inventory_tools":
                            tool_rounds += 1
                            cmds = [str(x).strip() for x in (fc_args.get("commands") or []) if str(x).strip()][:8]
                            tool_res = tool_executor(cmds)
                            fn_resp_parts.append(
                                types.Part.from_function_response(
                                    name="execute_inventory_tools",
                                    response=tool_res,
                                )
                            )
                        else:
                            fn_resp_parts.append(
                                types.Part.from_function_response(
                                    name=fc.name,
                                    response={"error": f"Unknown tool {fc.name}"},
                                )
                            )
                    if decision is not None:
                        break
                    if fn_resp_parts:
                        chat_contents.append(types.Content(role="user", parts=fn_resp_parts))

                dt_ms = (time.perf_counter() - t0) * 1e3
                self.stats.latencies_ms.append(dt_ms)
                self.stats.input_tokens += total_in
                self.stats.output_tokens += total_out
                if decision is None:
                    raise RuntimeError("Native tools S3 loop ended without submit_decision")
                decision.fallback_commands = []
                self.stats.calls_ok += 1
                self._consecutive_429 = 0
                return decision, {
                    "latency_ms": round(dt_ms, 1),
                    "input_tokens": total_in,
                    "output_tokens": total_out,
                    "jpeg_bytes": len(jpeg_bytes),
                    "tool_mode": "native_tools",
                    "native_tool_rounds": tool_rounds,
                }

            resp = self.client.models.generate_content(
                model=self.model,
                contents=contents,
                config=cfg,
            )
            dt_ms = (time.perf_counter() - t0) * 1e3
            self.stats.latencies_ms.append(dt_ms)

            usage = getattr(resp, "usage_metadata", None)
            in_tok = int(getattr(usage, "prompt_token_count", 0) or 0)
            out_tok = int(getattr(usage, "candidates_token_count", 0) or 0)
            self.stats.input_tokens += in_tok
            self.stats.output_tokens += out_tok

            decision = (
                resp.parsed
                if getattr(resp, "parsed", None) is not None
                else StrategicSystem3Decision.model_validate_json(resp.text)
            )
            decision.fallback_commands = [
                c.strip() for c in (decision.fallback_commands or []) if isinstance(c, str) and c.strip()
            ][:8]

            self.stats.calls_ok += 1
            self._consecutive_429 = 0
            return decision, {
                "latency_ms": round(dt_ms, 1),
                "input_tokens": in_tok,
                "output_tokens": out_tok,
                "jpeg_bytes": len(jpeg_bytes),
                "tool_mode": "json_batch",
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
