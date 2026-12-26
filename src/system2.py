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
            f"(active for {ticks_on_skill} ticks). If the agent is digging/chopping without picking up drops or stuck in a pit, "
            f"chain a short repositioning skill ('walk forward', 'explore', or 'look around') before resuming gathering.\n"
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
