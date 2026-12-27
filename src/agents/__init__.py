"""Swappable System 1 visuomotor policy backends.

``Rocket3Agent`` and ``Steve1Agent`` are imported lazily so pure-NumPy/PIL
utilities like ``agents.masking`` can be imported without PyTorch installed.
"""

from __future__ import annotations

from typing import Any

from .masking import generate_goal_mask, resize_mask, resize_rgb

__all__ = [
    "MotionAgent",
    "Rocket3Agent",
    "Steve1Agent",
    "generate_goal_mask",
    "resize_mask",
    "resize_rgb",
]


def __getattr__(name: str) -> Any:
    if name == "MotionAgent":
        from .motion_agent import MotionAgent

        return MotionAgent
    if name == "Rocket3Agent":
        from .rocket3_agent import Rocket3Agent

        return Rocket3Agent
    if name == "Steve1Agent":
        from .steve1_agent import Steve1Agent

        return Steve1Agent
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
