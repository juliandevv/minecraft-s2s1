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


class StrategicSystem3Decision(BaseModel):
    """Cloud System 3 strategic planner decision for the 3-layer S3 -> S2 -> S1 split."""

    observation: str = Field(
        description="Brief 1-sentence strategic status of overall objective progression."
    )
    tactical_directive: str = Field(
        description=(
            "Concrete, actionable 1-sentence immediate directive for local tactical S2 "
            "(e.g. 'Gather 3-4 wood logs from nearby trees.' or 'Look down, dig through dirt to stone, and mine 3 cobblestone.')."
        )
    )
    target_hint: str = Field(
        default="",
        description="Short visual target name for local S2 (e.g. 'oak_log', 'stone', 'dirt', 'sheep').",
    )
    s2_mode: Literal["grounding", "motion", "motion_then_ground"] = Field(
        default="grounding",
        description=(
            "Execution mode for local S2 / Dual-S1: "
            "'grounding' when target is clearly visible now (OpenHA grounding -> ROCKET-3); "
            "'motion' for pure egocentric motion via Motion_policy; "
            "'motion_then_ground' to FIRST run motion_command for motion_ticks via Motion_policy "
            "(e.g. turn around to find trees, or pitch straight down and dig through dirt to expose stone) "
            "and THEN switch to OpenHA grounding -> ROCKET-3 for tactical_directive."
        ),
    )
    motion_command: str = Field(
        default="",
        description=(
            "Motion_policy command for 'motion' or 'motion_then_ground' "
            "(e.g. 'turn down,attack/mine', 'turn right', 'turn left', 'move forward,jump', 'turn up,move forward,jump')."
        ),
    )
    motion_ticks: int = Field(
        default=60,
        ge=20,
        le=240,
        description="Duration in ticks (20 ticks = 1s) for the Motion_policy phase before handing off to grounding (use 180-200 for digging down through forest dirt to stone).",
    )
    fallback_commands: list[str] = Field(
        default_factory=list,
        description=(
            "Optional ordered list (0-8) of deterministic crafting/equip commands to execute NOW in one batch "
            "(e.g. ['craft:planks', 'craft:planks', 'craft:planks', 'craft:crafting_table', 'craft:sticks', 'craft:wooden_pickaxe', 'equip:wooden_pickaxe'])."
        ),
    )
    goal_complete: bool = Field(
        default=False,
        description="True only when all parts of the overall objective are verified complete in inventory.",
    )


class StrategicSystem3Orchestrator:
    """Async cloud VLM (Gemini) owning long-horizon tech-tree planning & batched crafting."""

    def __init__(
        self,
        model: str,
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
        self.media_resolution = media_resolution.upper()
        self.thinking_level = thinking_level.upper()
        self.frame_max_dim = frame_max_dim
        self.enable_tools = enable_tools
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

    def _build_prompt(
        self,
        goal: str,
        current_directive: str,
        inventory_summary: str,
        craftable_text: str,
        memory_text: str,
        trigger_reason: str,
        proprioception_text: str = "",
    ) -> str:
        tool_section = (
            f"Allowed deterministic commands for fallback_commands (can chain multiple in order, e.g. craft planks -> sticks -> table -> pickaxe -> equip):\n"
            f"{ALLOWED_FALLBACK_HELP}\n"
            if self.enable_tools
            else "Always return fallback_commands=[].\n"
        )
        craft_line = f"Craftable right now from inventory: {craftable_text}\n" if craftable_text else ""
        proprio_line = f"Proprioception: {proprioception_text}\n" if proprioception_text else ""
        return (
            f"You are the System 3 strategic planner for a Minecraft survival agent.\n"
            f"A fast local System 2 VLM handles 2D pointing, mining, navigation, and unstuck moves.\n"
            f"Your job is ONLY: (a) decide the next concrete 1-sentence tactical_directive for local S2, "
            f"and (b) emit deterministic crafting/equipping fallback_commands whenever materials are ready.\n\n"
            f"Overall objective: {goal}\n"
            f"Trigger: {trigger_reason}\n"
            f"Previous S3 directive: {current_directive}\n"
            f"Ground-truth inventory: {inventory_summary}\n"
            f"{craft_line}"
            f"{proprio_line}"
            f"{memory_text}\n\n"
            f"Rules:\n"
            f"1. Check inventory & craftable recipes against ALL steps of the objective. Do NOT craft planks/table/sticks until you have >=3 total wood logs (2 logs = 8 planks, which is 1 plank short of wooden_pickaxe!). As soon as >=3 logs are in inventory, "
            f"batch the ENTIRE craft+equip chain in ONE fallback_commands list (up to 8 commands) in dependency order: "
            f"e.g. with >=3 logs emit ['craft:planks','craft:planks','craft:planks','craft:crafting_table','craft:sticks','craft:wooden_pickaxe','equip:wooden_pickaxe']; "
            f"with >=3 cobblestone (and no stone_pickaxe yet) emit ['craft:stone_pickaxe','equip:stone_pickaxe']; with >=8 cobblestone (and no furnace yet) emit ['craft:furnace']. "
            f"Never craft a duplicate tool/table/furnace already in inventory. Always equip wooden_pickaxe before mining stone.\n"
            f"2. Never repeat a command that already failed in Recent tool calls unless inventory changed.\n"
            f"3. Respect PlanState failed attempts, DEPS failure explanations, and exhausted zones: if a zone is exhausted, instruct local S2 to relocate >=15m away before retrying that target.\n"
            f"4. Set tactical_directive to a concise, natural CraftJarvis-style instruction for the NEXT physical target action AFTER any fallback_commands complete "
            f"(e.g., 'Mine the oak log from the tree.', 'Mine the stone block.', 'Kill the sheep.'). "
            f"NEVER put crafting/equipping instructions in tactical_directive (fallback_commands execute immediately in 1 tick!). "
            f"NEVER start tactical_directive with 'Approach ...' when the goal is to mine, chop, or hunt.\n"
            f"5. Choose s2_mode carefully to coordinate Dual-S1 (ROCKET-3 for visible targets vs Motion_policy for egocentric motion/search/digging):\n"
            f"   - If the desired target (tree trunk/oak_log, gray stone/cobblestone, sheep) IS clearly visible in the frame: set s2_mode='grounding', motion_command=''.\n"
            f"   - If the desired target is NOT visible in the frame (e.g. facing bare rock when you need wood logs, or facing a wall): set s2_mode='motion_then_ground', motion_command='turn right' (or 'turn left' or 'move forward,jump'), motion_ticks=45, and tactical_directive='Mine the oak log from the tree.' (or target).\n"
            f"   - CRITICAL FOR STONE IN FOREST/GRASS: When you have a pickaxe (or are crafting+equipping wooden_pickaxe in this turn's fallback_commands) and need stone/cobblestone, if NO gray stone is visibly exposed in the frame, remember stone is 4-5 blocks UNDERNEATH the grass/dirt! Set s2_mode='motion_then_ground', motion_command='turn down,attack/mine', motion_ticks=180, tactical_directive='Mine the stone block.', target_hint='stone'. If you already dug some dirt and still don't see gray stone, emit another s2_mode='motion_then_ground' with motion_command='turn down,attack/mine', motion_ticks=180!\n"
            f"   - If trapped in a pit/hole and needing a surface target (trees/sheep): set s2_mode='motion_then_ground', motion_command='turn up,move forward,jump', motion_ticks=60.\n"
            f"6. Before setting goal_complete=true, verify EVERY SINGLE required item named in GOAL is present in INVENTORY (e.g. if GOAL asks for stone_pickaxe, stone_sword, AND furnace, do NOT set goal_complete=true until ALL THREE are in INVENTORY!). As soon as ALL required items are verified in INVENTORY (and any requested equip is done), IMMEDIATELY set goal_complete=true with empty fallback_commands=[].\n"
            f"{tool_section}"
            f"Return valid JSON matching the schema."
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
    ) -> tuple[StrategicSystem3Decision | None, dict[str, Any]]:
        now = time.monotonic()
        if now < self.backoff_until:
            return None, {"skipped": "backoff", "remaining_sec": round(self.backoff_until - now, 1)}

        from google.genai import types

        jpeg_bytes = downscale_jpeg(frame_rgb, max_dim=self.frame_max_dim)
        prompt = self._build_prompt(
            goal=goal,
            current_directive=current_directive,
            inventory_summary=inventory_summary,
            craftable_text=craftable_text,
            memory_text=memory_text,
            trigger_reason=trigger_reason,
            proprioception_text=proprioception_text,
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
