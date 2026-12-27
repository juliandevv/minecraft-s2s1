"""Systematic OpenHA-7B configuration & dual-S1 (ROCKET-3 + Motion_policy) experiment runner.

Supports all 6 CraftJarvis OpenHA prompt modes (motion, motion_coa, grounding,
grounding_coa, text_action, mix), both S1 policies (Motion_policy-2509 and
ROCKET-3-1.5x + SAM2), CraftJarvis's raw TextActionTokenizer decoder, and
dual-S1 eager routing, in either synchronous (CraftJarvis exact interval) or
asynchronous real-time mode.
"""

from __future__ import annotations

import argparse
import base64
import datetime as dt
import io
import json
import re
import subprocess
import threading
import time
import urllib.request
from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np
import torch
from PIL import Image

from adapters import MineStudioAdapter
from agents.motion_agent import MotionAgent, normalize_motion_instruction
from agents.rocket3_agent import Rocket3Agent
from harness.interfaces import GoalSpec

# --- Exact CraftJarvis OpenHA system prompts ---

PROMPT_MOTION = """You are an AI agent performing tasks in Minecraft based on given instructions and visual observations (screenshots). Your goal is to take the next optimal action to complete the task.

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

PROMPT_GROUNDING = """You are an AI agent performing tasks in Minecraft based on given instructions, action history, and visual observations (screenshots). Your goal is to take the next optimal action to complete the task. 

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

PROMPT_MOTION_COA = """You are an AI agent performing tasks in Minecraft based on given instructions, history, and visual observations (screenshots). Your goal is to take the next optimal action to complete the task.
## Action Space
Your action space is hierarchical, including motion-level and raw-action. You need to output a hierarchical action chain until the final raw-action is output. The action spaces at each level are as follows:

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
Motion: motion actions 
Action: raw actions
## User Instruction"""

PROMPT_GROUNDING_COA = """You are an AI agent performing tasks in Minecraft based on given instructions, history, and visual observations (screenshots). Your goal is to take the next optimal action to complete the task.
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

PROMPT_TEXT_ACTION = """You are an AI agent performing tasks in Minecraft based on given instructions, action history, and visual observations (screenshots). Your goal is to take the optimal action to complete the task.

## Output Format
Action: ... 

## Action Space
* move('dx', 'dy') # Move the mouse position; dx and dy represent horizontal and vertical movement, respectively.
* click('left' or 'right')) # left click or right click the mouse
    - left_click # Attack; In GUI, pick up the stack of items or place the stack of items in a GUI cell; when used as a double click (attack - no attack - attack sequence), collect all items of the same kind present in inventory as a single stack.
    - right_click # Place the item currently held or use the block the player is looking at. In GUI, pick up the stack of items or place a single item from a stack held by mouse.
* press(keys) # press the keyboard buttons
    - 'w' # Move forward.
    - 's' # Move backward.
    - 'a' # Strafe left.
    - 'd' # Strafe right.
    - 'e' # Open or close inventory and the 2x2 crafting grid.
    - 'space' # Jump.
    - 'q' # Drop a single item from the stack of items the player is currently holding. If the player presses ctrl+q then it drops the entire stack. In the GUI, the same thing happens except to the item the mouse is hovering over.
    - '1'-'9' # Switch active item to the one in a given hotbar cell.
    - 'left.control' # Move fast in the current direction of motion.
    - 'left.shift' # Move carefully in current direction of motion. In the GUI it acts as a modifier key: when used with attack it moves item from/to the inventory to/from the hotbar, and when used with craft it crafts the maximum number of items possible instead of just 1.
* no_op # wait and do not interact with the world

If multiple actions are activated, use `, ` connect.

## User Instruction"""

PROMPT_MIX = """You are an AI agent performing tasks in Minecraft based on given instructions, history, and visual observations (screenshots). Your goal is to take the next optimal action to complete the task.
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

SYSTEM_PROMPTS = {
    "motion": PROMPT_MOTION,
    "grounding": PROMPT_GROUNDING,
    "motion_coa": PROMPT_MOTION_COA,
    "grounding_coa": PROMPT_GROUNDING_COA,
    "text_action": PROMPT_TEXT_ACTION,
    "mix": PROMPT_MIX,
}

# --- Parsers ---

CAMERA_SCALER = 0.15
_NUM = r"[-+]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][-+]?\d+)?"
_CAM_RE = re.compile(rf"move\(\s*['\"]?({_NUM})['\"]?\s*,\s*['\"]?({_NUM})['\"]?\s*\)")
_KB_RE = re.compile(r"press\((.*?)\)")
_CLICK_RE = re.compile(r"click\(\s*['\"]?(\w+)['\"]?\s*\)")
_ACTION_LINE_RE = re.compile(r"Action:\s*(.+?)(?=\n|$)", re.IGNORECASE)
_MOTION_LINE_RE = re.compile(r"Motion:\s*(.+?)(?=\n|$)", re.IGNORECASE)
_GROUNDING_LINE_RE = re.compile(r"Grounding:\s*(.+?)(?=\n|$)", re.IGNORECASE)
_POINT_RE = re.compile(r"\(\s*(\d+(?:\.\d+)?)\s*,\s*(\d+(?:\.\d+)?)\s*\)")

_KB_MAP = {
    "w": "forward",
    "s": "back",
    "a": "left",
    "d": "right",
    "space": "jump",
    "left.shift": "sneak",
    "left.control": "sprint",
    "shift": "sneak",
    "ctrl": "sprint",
}


def decode_text_action(raw_text: str, noop_template: dict[str, Any]) -> tuple[dict[str, Any], bool]:
    """Decode CraftJarvis ``Action: move(dx, dy) and press(w) and click(left)`` to env_action.

    Returns ``(env_action, is_non_noop)``.
    """
    env_action = {k: (v.copy() if isinstance(v, np.ndarray) else v) for k, v in noop_template.items()}
    m = _ACTION_LINE_RE.search(raw_text or "")
    if not m:
        return env_action, False
    text = m.group(1).strip()
    if not text or "no_op" in text.lower():
        return env_action, False

    non_noop = False
    cam = _CAM_RE.search(text)
    if cam:
        dx, dy = float(cam.group(1)), float(cam.group(2))
        if abs(dx) > 1e-4 or abs(dy) > 1e-4:
            non_noop = True
        # CraftJarvis: camera = [dy * 0.15, dx * 0.15] (pitch, yaw)
        env_action["camera"] = np.array([dy * CAMERA_SCALER, dx * CAMERA_SCALER], dtype=np.float32)

    kb = _KB_RE.search(text)
    if kb:
        for tok in kb.group(1).split(","):
            k = tok.strip().strip("'\"")
            mapped = _KB_MAP.get(k)
            if mapped and mapped in env_action:
                env_action[mapped] = 1
                non_noop = True

    for click in _CLICK_RE.findall(text):
        c = click.lower()
        if c == "left":
            env_action["attack"] = 1
            non_noop = True
        elif c == "right":
            env_action["use"] = 1
            non_noop = True

    return env_action, non_noop


def parse_openha_all(raw_text: str) -> dict[str, Any]:
    """Parse Grounding, Motion, and Action fields from any OpenHA output."""
    text = (raw_text or "").strip()

    # Motion
    motion_norm = "none"
    mm = _MOTION_LINE_RE.search(text)
    if mm:
        motion_norm = normalize_motion_instruction(mm.group(1))

    # Grounding
    grounding_type = "none"
    point_yx: tuple[int, int] | None = None
    gm = _GROUNDING_LINE_RE.search(text)
    if gm:
        g_body = gm.group(1).strip()
        low = g_body.lower()
        if low.startswith("mine"):
            grounding_type = "mine"
        elif low.startswith("kill") or low.startswith("hunt"):
            grounding_type = "hunt"
        elif low.startswith("approach"):
            grounding_type = "approach"
        elif low.startswith("right click") or low.startswith("use") or low.startswith("interact"):
            grounding_type = "interact"
        elif low.startswith("explore"):
            grounding_type = "explore"
        elif "no-op" in low or "no_op" in low:
            grounding_type = "no_op"

        pts = _POINT_RE.findall(g_body)
        if pts:
            # OpenHA outputs (x, y) in 0..1000; convert to harness (y, x)
            xs = [float(p[0]) for p in pts]
            ys = [float(p[1]) for p in pts]
            x = int(round(sum(xs) / len(xs)))
            y = int(round(sum(ys) / len(ys)))
            point_yx = (max(0, min(1000, y)), max(0, min(1000, x)))

    return {
        "raw": text,
        "motion": motion_norm,
        "grounding_type": grounding_type,
        "point_yx": point_yx,
    }


def is_certain_motion(motion: str) -> bool:
    """Exact CraftJarvis ``OpenHA.whether_certain_motion`` check."""
    if not motion or motion in ("none", "no_op", "no-op"):
        return False
    for part in motion.split(","):
        p = part.strip().lower()
        if "turn" in p or "cursor move" in p or p in ("no_op", "no-op", "none"):
            return False
    return True


def encode_png(frame_rgb: np.ndarray, width: int = 384, height: int = 216) -> str:
    img = Image.fromarray(frame_rgb)
    if img.size != (width, height):
        img = img.resize((width, height), Image.BILINEAR)
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return base64.b64encode(buf.getvalue()).decode("ascii")


class OpenHAClient:
    def __init__(
        self,
        base_url: str,
        prompt_mode: str,
        instruction: str,
        temperature: float = 0.7,
        top_p: float = 0.99,
        max_tokens: int = 64,
        history_turns: int = 0,
        image_first: bool = False,
        frame_width: int = 384,
        frame_height: int = 216,
    ) -> None:
        self.base_url = base_url.rstrip("/")
        self.prompt_mode = prompt_mode
        self.system_prompt = SYSTEM_PROMPTS[prompt_mode].rstrip()
        self.instruction = instruction.strip()
        self.temperature = float(temperature)
        self.top_p = float(top_p)
        self.max_tokens = int(max_tokens)
        self.history_turns = max(0, int(history_turns))
        self.image_first = bool(image_first)
        self.frame_width = int(frame_width)
        self.frame_height = int(frame_height)
        self._history: list[tuple[str, str]] = []
        self.latencies_ms: list[float] = []
        self.calls = 0
        self.errors = 0

    def query(self, frame_rgb: np.ndarray) -> dict[str, Any]:
        b64 = encode_png(frame_rgb, self.frame_width, self.frame_height)
        prompt_text = f"{self.system_prompt}\n{self.instruction}"
        messages: list[dict[str, Any]] = []

        if self.history_turns > 0 and self._history:
            for idx, (h_b64, h_out) in enumerate(self._history[-self.history_turns :]):
                u_content: list[dict[str, Any]] = []
                if self.image_first:
                    u_content.append({"type": "image_url", "image_url": {"url": f"data:image/png;base64,{h_b64}"}})
                    if idx == 0:
                        u_content.append({"type": "text", "text": prompt_text})
                else:
                    if idx == 0:
                        u_content.append({"type": "text", "text": prompt_text})
                    u_content.append({"type": "image_url", "image_url": {"url": f"data:image/png;base64,{h_b64}"}})
                messages.append({"role": "user", "content": u_content})
                messages.append({"role": "assistant", "content": h_out})
            messages.append({
                "role": "user",
                "content": [{"type": "image_url", "image_url": {"url": f"data:image/png;base64,{b64}"}}],
            })
        else:
            if self.image_first:
                u_content = [
                    {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{b64}"}},
                    {"type": "text", "text": prompt_text},
                ]
            else:
                u_content = [
                    {"type": "text", "text": prompt_text},
                    {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{b64}"}},
                ]
            messages.append({"role": "user", "content": u_content})

        payload: dict[str, Any] = {
            "model": "openha-7b-Q4_K_M",
            "temperature": self.temperature,
            "max_tokens": self.max_tokens,
            "cache_prompt": True,
            "messages": messages,
        }
        if self.temperature > 0.0:
            payload["top_p"] = self.top_p

        req = urllib.request.Request(
            f"{self.base_url}/v1/chat/completions",
            data=json.dumps(payload).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        self.calls += 1
        t0 = time.perf_counter()
        try:
            with urllib.request.urlopen(req, timeout=15.0) as resp:
                data = json.loads(resp.read().decode("utf-8"))
            dt_ms = (time.perf_counter() - t0) * 1e3
            self.latencies_ms.append(dt_ms)
            content = (data["choices"][0]["message"]["content"] or "").strip()
            if self.history_turns > 0 and content:
                self._history.append((b64, content))
                self._history = self._history[-self.history_turns :]
            parsed = parse_openha_all(content)
            parsed["latency_ms"] = round(dt_ms, 1)
            return parsed
        except Exception as exc:
            self.errors += 1
            return {
                "raw": "",
                "motion": "none",
                "grounding_type": "none",
                "point_yx": None,
                "error": str(exc),
                "latency_ms": round((time.perf_counter() - t0) * 1e3, 1),
            }


def get_vram_mb() -> int:
    try:
        out = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
            text=True,
            timeout=5,
        ).strip()
        return int(out.splitlines()[0].strip())
    except Exception:
        return 0


def main() -> None:
    p = argparse.ArgumentParser(description="OpenHA config & dual-S1 experiment runner")
    p.add_argument("--name", type=str, required=True)
    p.add_argument("--prompt-mode", choices=list(SYSTEM_PROMPTS.keys()), required=True)
    p.add_argument(
        "--router",
        choices=[
            "motion_only",
            "motion_eager",
            "rocket_only",
            "rocket_eager",
            "dual_mix_eager",
            "dual_grounding_motion",
            "raw_only",
        ],
        required=True,
    )
    p.add_argument("--cadence", choices=["sync", "async"], default="sync")
    p.add_argument("--poll-sec", type=float, default=0.25)
    p.add_argument("--motion-interval", type=int, default=4)
    p.add_argument("--grounding-interval", type=int, default=12)
    p.add_argument("--raw-interval", type=int, default=2)
    p.add_argument("--instruction", type=str, default="Mine the oak log from the tree.")
    p.add_argument("--biome", type=str, default="forest")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--ticks", type=int, default=800)
    p.add_argument("--temperature", type=float, default=0.7)
    p.add_argument("--top-p", type=float, default=0.99)
    p.add_argument("--max-tokens", type=int, default=64)
    p.add_argument("--history-turns", type=int, default=0)
    p.add_argument("--image-first", action="store_true")
    p.add_argument("--sticky-noop", action="store_true")
    p.add_argument("--use-sam2", action="store_true")
    p.add_argument("--no-approach", action="store_true", help="CraftJarvis grounding_no_approach: map Approach -> task interaction")
    p.add_argument("--task-interaction", type=str, default="mine", choices=["mine", "hunt", "interact", "approach"])
    p.add_argument("--vis-gate", action="store_true", help="Hold ROCKET-3 lock while visibility >= 0.25, early-release on target loss")
    p.add_argument("--explore-motion", type=str, default="move forward,jump", help="Motion_policy prompt when grounding returns Explore")
    p.add_argument("--give-item", type=str, default="", help="Optional /give item e.g. stone_sword or wooden_pickaxe")
    p.add_argument("--base-url", type=str, default="http://127.0.0.1:11000")
    p.add_argument("--out-json", type=Path, required=True)
    args = p.parse_args()

    need_motion = args.router in ("motion_only", "motion_eager", "dual_mix_eager", "dual_grounding_motion")
    need_rocket = args.router in ("rocket_only", "rocket_eager", "dual_mix_eager", "dual_grounding_motion")

    motion_agent: MotionAgent | None = None
    rocket_agent: Rocket3Agent | None = None

    if need_motion:
        motion_agent = MotionAgent(dtype="bf16", reset_memory_on_goal=False, obs_size=(128, 128))
    if need_rocket:
        rocket_agent = Rocket3Agent(
            dtype="bf16",
            reset_memory_on_goal=False,
            obs_size=(224, 224),
            use_sam2=args.use_sam2,
            cache_goal_encoding=True,
        )

    env = MineStudioAdapter(obs_size=(224, 224), render_size=(640, 360), seed=args.seed, biome=args.biome)
    obs = env.reset().obs
    if args.give_item:
        try:
            obs = env.execute_cmd(f"/give @p minecraft:{args.give_item} 1", settle_ticks=4).obs
        except Exception as exc:
            print(f"[warn] give-item failed: {exc}", flush=True)

    client = OpenHAClient(
        base_url=args.base_url,
        prompt_mode=args.prompt_mode,
        instruction=args.instruction,
        temperature=args.temperature,
        top_p=args.top_p,
        max_tokens=args.max_tokens,
        history_turns=args.history_turns,
        image_first=args.image_first,
    )

    noop_template = env.sim.env.action_space.no_op()
    controller_counts: Counter[str] = Counter()
    motion_counts: Counter[str] = Counter()
    grounding_counts: Counter[str] = Counter()
    raw_samples: list[str] = []

    # Active decision state
    active_controller = "motion" if need_motion else ("rocket" if need_rocket else "raw")
    last_valid_motion = "move forward"
    active_raw_action = noop_template
    ticks_until_query = 0
    if motion_agent is not None:
        motion_agent.set_goal(GoalSpec(skill_id="explore_for", instruction="Motion: move forward", metadata={"motion": "move forward"}))
    if rocket_agent is not None:
        rocket_agent.set_goal(GoalSpec(skill_id="explore_for", instruction=args.instruction, interaction_type="none"))

    # Async worker state
    lock = threading.Lock()
    stop_ev = threading.Event()
    latest_frame: list[np.ndarray | None] = [env.current_frame()]
    pending_parsed: list[tuple[dict[str, Any], np.ndarray] | None] = [None]

    def _async_worker() -> None:
        while not stop_ev.is_set():
            with lock:
                fr = latest_frame[0]
            if fr is not None:
                res = client.query(fr)
                with lock:
                    pending_parsed[0] = (res, fr)
            stop_ev.wait(timeout=args.poll_sec)

    worker_thread: threading.Thread | None = None
    if args.cadence == "async":
        worker_thread = threading.Thread(target=_async_worker, daemon=True)
        worker_thread.start()

    def _apply_decision(parsed: dict[str, Any], dec_frame: np.ndarray) -> int:
        nonlocal active_controller, last_valid_motion, active_raw_action
        m_str = parsed["motion"]
        g_type = parsed["grounding_type"]
        pt_yx = parsed["point_yx"]
        motion_counts[m_str] += 1
        grounding_counts[f"{g_type}:{'pt' if pt_yx else 'no_pt'}"] += 1
        if len(raw_samples) < 12:
            raw_samples.append(parsed["raw"][:120])

        raw_env_act, raw_non_noop = decode_text_action(parsed["raw"], noop_template)

        if g_type == "approach" and args.no_approach:
            g_type = args.task_interaction

        if args.router == "motion_only":
            active_controller = "motion"
            if m_str not in ("none", "no_op", "no-op"):
                last_valid_motion = m_str
                eff_m = m_str
            else:
                eff_m = last_valid_motion if args.sticky_noop else "no_op"
            assert motion_agent is not None
            motion_agent.set_goal(GoalSpec(skill_id="explore_for", instruction=f"Motion: {eff_m}", metadata={"motion": eff_m}))
            return args.motion_interval

        if args.router == "motion_eager":
            if is_certain_motion(m_str):
                active_controller = "motion"
                last_valid_motion = m_str
                assert motion_agent is not None
                motion_agent.set_goal(GoalSpec(skill_id="explore_for", instruction=f"Motion: {m_str}", metadata={"motion": m_str}))
                return args.motion_interval
            elif raw_non_noop:
                active_controller = "raw"
                active_raw_action = raw_env_act
                return args.raw_interval
            else:
                active_controller = "motion"
                eff_m = last_valid_motion if args.sticky_noop else "move forward"
                assert motion_agent is not None
                motion_agent.set_goal(GoalSpec(skill_id="explore_for", instruction=f"Motion: {eff_m}", metadata={"motion": eff_m}))
                return args.motion_interval

        if args.router == "rocket_only":
            active_controller = "rocket"
            assert rocket_agent is not None
            if g_type in ("mine", "hunt", "approach", "interact") and pt_yx is not None:
                rocket_agent.set_goal(
                    GoalSpec(
                        skill_id="acquire_resource" if g_type == "mine" else ("hunt_target" if g_type == "hunt" else "approach_target"),
                        instruction=args.instruction,
                        interaction_type=g_type,
                        target_point_yx=pt_yx,
                        goal_image=dec_frame,
                    )
                )
                return args.grounding_interval
            else:
                rocket_agent.set_goal(
                    GoalSpec(
                        skill_id="explore_for",
                        instruction=args.instruction,
                        interaction_type="none",
                        goal_image=dec_frame,
                    )
                )
                return args.motion_interval

        if args.router == "rocket_eager":
            assert rocket_agent is not None
            if g_type in ("mine", "hunt", "approach", "interact") and pt_yx is not None:
                active_controller = "rocket"
                rocket_agent.set_goal(
                    GoalSpec(
                        skill_id="acquire_resource" if g_type == "mine" else ("hunt_target" if g_type == "hunt" else "approach_target"),
                        instruction=args.instruction,
                        interaction_type=g_type,
                        target_point_yx=pt_yx,
                        goal_image=dec_frame,
                    )
                )
                return args.grounding_interval
            elif raw_non_noop:
                active_controller = "raw"
                active_raw_action = raw_env_act
                return args.raw_interval
            else:
                active_controller = "rocket"
                rocket_agent.set_goal(GoalSpec(skill_id="explore_for", instruction=args.instruction, interaction_type="none"))
                return args.motion_interval

        if args.router == "dual_mix_eager":
            assert rocket_agent is not None and motion_agent is not None
            if g_type in ("mine", "hunt", "approach", "interact") and pt_yx is not None:
                active_controller = "rocket"
                rocket_agent.set_goal(
                    GoalSpec(
                        skill_id="acquire_resource" if g_type == "mine" else ("hunt_target" if g_type == "hunt" else "approach_target"),
                        instruction=args.instruction,
                        interaction_type=g_type,
                        target_point_yx=pt_yx,
                        goal_image=dec_frame,
                    )
                )
                return args.grounding_interval
            elif is_certain_motion(m_str):
                active_controller = "motion"
                last_valid_motion = m_str
                motion_agent.set_goal(GoalSpec(skill_id="explore_for", instruction=f"Motion: {m_str}", metadata={"motion": m_str}))
                return args.motion_interval
            elif raw_non_noop:
                active_controller = "raw"
                active_raw_action = raw_env_act
                return args.raw_interval
            else:
                active_controller = "motion"
                eff_m = last_valid_motion if args.sticky_noop else "move forward"
                motion_agent.set_goal(GoalSpec(skill_id="explore_for", instruction=f"Motion: {eff_m}", metadata={"motion": eff_m}))
                return args.motion_interval

        if args.router == "dual_grounding_motion":
            assert rocket_agent is not None and motion_agent is not None
            if g_type in ("mine", "hunt", "approach", "interact") and pt_yx is not None:
                active_controller = "rocket"
                rocket_agent.set_goal(
                    GoalSpec(
                        skill_id="acquire_resource" if g_type == "mine" else ("hunt_target" if g_type == "hunt" else "approach_target"),
                        instruction=args.instruction,
                        interaction_type=g_type,
                        target_point_yx=pt_yx,
                        goal_image=dec_frame,
                    )
                )
                return args.grounding_interval
            elif raw_non_noop and args.prompt_mode in ("grounding_coa", "mix"):
                active_controller = "raw"
                active_raw_action = raw_env_act
                return args.raw_interval
            else:
                active_controller = "motion"
                eff_m = m_str if (m_str not in ("none", "no_op", "no-op")) else args.explore_motion
                motion_agent.set_goal(GoalSpec(skill_id="explore_for", instruction=f"Motion: {eff_m}", metadata={"motion": eff_m}))
                return args.motion_interval

        # raw_only
        active_controller = "raw"
        active_raw_action = raw_env_act
        return args.raw_interval

    attack_ticks = 0
    use_ticks = 0
    start_pos = env.position_xyz()
    last_pos = start_pos
    total_path_m = 0.0
    peak_vram = get_vram_mb()
    t_run0 = time.perf_counter()

    try:
        for tick in range(args.ticks):
            frame = env.current_frame()
            if args.cadence == "sync":
                if ticks_until_query <= 0:
                    parsed = client.query(frame)
                    ticks_until_query = _apply_decision(parsed, frame)
                ticks_until_query -= 1
            else:
                with lock:
                    latest_frame[0] = frame
                    item = pending_parsed[0]
                    pending_parsed[0] = None
                if item is not None:
                    _apply_decision(item[0], item[1])

            controller_counts[active_controller] += 1
            if active_controller == "rocket":
                assert rocket_agent is not None
                agent_act, pctx = rocket_agent.act(obs)
                env_act = env.sim.agent_action_to_env_action(agent_act)
                if args.vis_gate and pctx.visibility is not None and pctx.visibility < 0.20 and ticks_until_query > 4:
                    # Target disappeared from view — trigger early re-query!
                    ticks_until_query = 1
            elif active_controller == "motion":
                assert motion_agent is not None
                agent_act, _ = motion_agent.act(obs)
                env_act = env.sim.agent_action_to_env_action(agent_act)
            else:
                env_act = {k: (v.copy() if isinstance(v, np.ndarray) else v) for k, v in active_raw_action.items()}

            if "camera" in env_act:
                env_act["camera"] = np.clip(np.asarray(env_act["camera"], dtype=np.float32), -15.0, 15.0)

            step_res = env._execute_env_action(env_act, "building", True, rocket_agent)
            obs = step_res.obs
            if step_res.attack_active:
                attack_ticks += 1
            if step_res.use_active:
                use_ticks += 1

            pos = env.position_xyz()
            if pos is not None and last_pos is not None:
                d = float(np.hypot(pos[0] - last_pos[0], pos[2] - last_pos[2]))
                if d < 5.0:
                    total_path_m += d
            if pos is not None:
                last_pos = pos
            if tick % 200 == 0:
                peak_vram = max(peak_vram, get_vram_mb())
    finally:
        stop_ev.set()
        if worker_thread is not None:
            worker_thread.join(timeout=3.0)
        env.close()

    elapsed_s = time.perf_counter() - t_run0
    end_pos = last_pos
    net_xz = (
        float(np.hypot(end_pos[0] - start_pos[0], end_pos[2] - start_pos[2]))
        if (start_pos and end_pos)
        else 0.0
    )

    result = {
        "name": args.name,
        "timestamp_utc": dt.datetime.now(dt.timezone.utc).strftime("%Y%m%dT%H%M%SZ"),
        "prompt_mode": args.prompt_mode,
        "router": args.router,
        "cadence": args.cadence,
        "instruction": args.instruction,
        "biome": args.biome,
        "seed": args.seed,
        "ticks": args.ticks,
        "temperature": args.temperature,
        "history_turns": args.history_turns,
        "image_first": args.image_first,
        "sticky_noop": args.sticky_noop,
        "use_sam2": args.use_sam2,
        "motion_interval": args.motion_interval,
        "grounding_interval": args.grounding_interval,
        "raw_interval": args.raw_interval,
        "elapsed_s": round(elapsed_s, 1),
        "mean_hz": round(args.ticks / max(1e-6, elapsed_s), 2),
        "peak_vram_mb": peak_vram,
        "s2_calls": client.calls,
        "s2_errors": client.errors,
        "s2_mean_ms": round(float(np.mean(client.latencies_ms)), 1) if client.latencies_ms else None,
        "attack_pct": round(100.0 * attack_ticks / args.ticks, 1),
        "use_pct": round(100.0 * use_ticks / args.ticks, 1),
        "net_xz_m": round(net_xz, 2),
        "total_path_m": round(total_path_m, 2),
        "controller_ticks": dict(controller_counts),
        "top_motions": motion_counts.most_common(6),
        "top_groundings": grounding_counts.most_common(6),
        "inventory_counts": env.inventory_counts(),
        "inventory_summary": env.inventory_summary(),
        "raw_samples": raw_samples[:8],
    }

    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(
        f"[DONE {args.name}] hz={result['mean_hz']} s2={result['s2_calls']} ({result['s2_mean_ms']}ms) "
        f"vram={peak_vram}MB atk={result['attack_pct']}% ctrl={dict(controller_counts)} "
        f"inv={result['inventory_summary']}",
        flush=True,
    )


if __name__ == "__main__":
    main()
