"""Unit tests for the portable HiSTEVE harness and goal mask generator.

Runs locally without CUDA, MineStudio, or network access.
"""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

import numpy as np

# Ensure src/ is on sys.path when invoked from repo root
SRC_DIR = Path(__file__).resolve().parent
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from agents.masking import generate_goal_mask, resize_mask, resize_rgb  # noqa: E402
from harness.detector import DetectorConfig, StateDetector, StepObservation  # noqa: E402
from harness.geometry import CameraPose, reproject_norm_point  # noqa: E402
from harness.interfaces import ActionAgent, GoalSpec, HandoffSignal, PolicyContext  # noqa: E402
from harness.memory import LandmarkSnapshot, StructuredMemory, SubtaskRecord  # noqa: E402
from harness.subtasks import (  # noqa: E402
    INTERACTION_TYPE_TO_ID,
    SUBTASK_CATALOG,
    get_subtask,
    resolve_interaction_id,
)
from tools import list_craftable_commands  # noqa: E402


class DummyAgent:
    """Minimal ActionAgent implementation to verify protocol compliance."""

    def __init__(self) -> None:
        self.goal: GoalSpec | None = None
        self.reset_called = False

    def reset(self) -> None:
        self.reset_called = True
        self.goal = None

    def set_goal(self, goal: GoalSpec) -> None:
        self.goal = goal

    def act(self, obs: dict) -> tuple[dict, PolicyContext]:
        return {"noop": 1}, PolicyContext(value=0.5, visibility=0.9)


class TestSubtasks(unittest.TestCase):
    def test_rocket3_interaction_ids(self) -> None:
        # Verified against CraftJarvis/ROCKET-1 README + MineStudio SEG_RE_MAP + ROCKET-3 policy.py
        self.assertEqual(INTERACTION_TYPE_TO_ID["none"], -1)
        self.assertEqual(INTERACTION_TYPE_TO_ID["hunt"], 0)
        self.assertEqual(INTERACTION_TYPE_TO_ID["mine"], 2)
        self.assertEqual(INTERACTION_TYPE_TO_ID["interact"], 3)
        self.assertEqual(INTERACTION_TYPE_TO_ID["use"], 3)
        self.assertEqual(INTERACTION_TYPE_TO_ID["craft"], 4)
        self.assertEqual(INTERACTION_TYPE_TO_ID["switch"], 5)
        self.assertEqual(INTERACTION_TYPE_TO_ID["approach"], 6)

    def test_catalog_entries(self) -> None:
        required = {
            "explore_for",
            "approach_target",
            "acquire_resource",
            "hunt_target",
            "interact_target",
            "place_block",
            "swim_escape",
        }
        self.assertTrue(required.issubset(SUBTASK_CATALOG.keys()))
        self.assertEqual(get_subtask("acquire_resource").interaction_id, 2)
        self.assertEqual(get_subtask("approach_target").interaction_id, 6)
        self.assertEqual(get_subtask("hunt_target").interaction_id, 0)
        self.assertEqual(get_subtask("interact_target").interaction_id, 3)
        self.assertEqual(get_subtask("explore_for").interaction_id, 6)
        self.assertTrue(get_subtask("explore_for").requires_target_mask)
        self.assertEqual(resolve_interaction_id("mine"), 2)
        self.assertEqual(resolve_interaction_id(None, "hunt_target"), 0)

    def test_action_agent_protocol(self) -> None:
        agent = DummyAgent()
        self.assertIsInstance(agent, ActionAgent)
        agent.reset()
        agent.set_goal(GoalSpec(skill_id="acquire_resource", instruction="chop", interaction_type="mine"))
        act, ctx = agent.act({"image": np.zeros((224, 224, 3), dtype=np.uint8)})
        self.assertEqual(act["noop"], 1)
        self.assertAlmostEqual(ctx.visibility or 0.0, 0.9)


class TestMasking(unittest.TestCase):
    def test_bbox_mask_generation(self) -> None:
        frame = np.zeros((360, 640, 3), dtype=np.uint8)
        mask = generate_goal_mask(frame, target_bbox_yxyx=(250, 250, 750, 750), out_size=(224, 224))
        self.assertEqual(mask.shape, (224, 224))
        self.assertEqual(mask.dtype, np.uint8)
        self.assertEqual(set(np.unique(mask).tolist()), {0, 1})
        self.assertEqual(mask[112, 112], 1)
        self.assertEqual(mask[5, 5], 0)

    def test_point_mask_color_aware(self) -> None:
        frame = np.zeros((224, 224, 3), dtype=np.uint8)
        frame[80:140, 90:130] = [139, 90, 43]  # brown tree trunk
        mask = generate_goal_mask(frame, target_point_yx=(500, 500), out_size=(224, 224))
        self.assertEqual(mask.shape, (224, 224))
        self.assertEqual(mask[112, 112], 1)
        self.assertEqual(mask[10, 10], 0)
        self.assertGreater(int(mask.sum()), 200)

    def test_empty_mask_when_no_prompt(self) -> None:
        mask = generate_goal_mask(None, target_point_yx=None, target_bbox_yxyx=None, out_size=(224, 224))
        self.assertEqual(mask.shape, (224, 224))
        self.assertEqual(int(mask.sum()), 0)

    def test_resize_helpers(self) -> None:
        rgb = np.full((128, 128, 3), 200, dtype=np.uint8)
        out = resize_rgb(rgb, (224, 224))
        self.assertEqual(out.shape, (224, 224, 3))
        m = np.ones((64, 64), dtype=np.uint8)
        out_m = resize_mask(m, (224, 224))
        self.assertEqual(out_m.shape, (224, 224))
        self.assertEqual(int(out_m.sum()), 224 * 224)


class TestMemory(unittest.TestCase):
    def test_structured_memory_formatting(self) -> None:
        mem = StructuredMemory(max_records=3, max_landmarks=2)
        mem.update_working_state(active_subtask="acquire_resource", active_target="oak_log", position_xyz=(1.0, 64.0, -2.5))
        mem.add_record(
            SubtaskRecord(
                tick_start=0,
                tick_end=100,
                subtask_id="acquire_resource",
                target_label="oak_log",
                interaction_type="mine",
                outcome="succeeded",
                handoff_reason="inventory_gain",
                inv_delta={"oak_log": 2},
                displacement_m=3.4,
            )
        )
        mem.add_landmark(LandmarkSnapshot(tick=50, label="birch_tree", position_xyz=(4.0, 64.0, 2.0), note="forest edge"))
        text = mem.format_for_planner()
        self.assertIn("acquire_resource", text)
        self.assertIn("oak_log:+2", text)
        self.assertIn("birch_tree", text)


class TestStateDetector(unittest.TestCase):
    def test_inventory_gain_triggers_completion(self) -> None:
        det = StateDetector()
        det.reset_subtask(tick=0, subtask_id="acquire_resource", budget_ticks=200, initial_inventory={"oak_log": 0})
        sig = det.update(StepObservation(tick=10, position_xyz=(0, 64, 0), inventory_counts={"oak_log": 1}))
        self.assertIsInstance(sig, HandoffSignal)
        self.assertTrue(sig.should_handoff)
        self.assertEqual(sig.reason, "inventory_gain")
        # Must not re-trigger on subsequent ticks while System 2 is in flight
        sig2 = det.update(StepObservation(tick=11, position_xyz=(0, 64, 0), inventory_counts={"oak_log": 1}))
        self.assertFalse(sig2.should_handoff)

    def test_budget_expiry(self) -> None:
        det = StateDetector()
        det.reset_subtask(tick=0, subtask_id="explore_for", budget_ticks=50, initial_inventory={})
        sig = det.update(StepObservation(tick=50, position_xyz=(10, 64, 0), inventory_counts={}))
        self.assertTrue(sig.should_handoff)
        self.assertEqual(sig.reason, "budget_expired")

    def test_multi_block_inventory_gain(self) -> None:
        det = StateDetector(DetectorConfig(min_inv_gain_for_handoff=3))
        det.reset_subtask(tick=0, subtask_id="acquire_resource", budget_ticks=250, initial_inventory={"oak_log": 0})
        self.assertFalse(det.update(StepObservation(tick=20, inventory_counts={"oak_log": 1})).should_handoff)
        self.assertFalse(det.update(StepObservation(tick=40, inventory_counts={"oak_log": 2})).should_handoff)
        sig = det.update(StepObservation(tick=60, inventory_counts={"oak_log": 3}))
        self.assertTrue(sig.should_handoff)
        self.assertEqual(sig.reason, "inventory_gain")

    def test_stationary_mining_does_not_falsely_handoff(self) -> None:
        det = StateDetector(DetectorConfig(min_ticks_before_failure=10, cooldown_ticks=10))
        det.reset_subtask(tick=0, subtask_id="acquire_resource", budget_ticks=200, initial_inventory={}, has_target_mask=True)
        for t in range(1, 120):
            sig = det.update(
                StepObservation(
                    tick=t,
                    position_xyz=(0.0, 64.0, 0.0),
                    inventory_counts={},
                    attack_active=True,
                    policy_ctx=PolicyContext(value=1.0, visibility=0.95),
                )
            )
            self.assertFalse(sig.should_handoff, f"Unexpected handoff at tick {t}: {sig}")

    def test_visibility_lost(self) -> None:
        cfg = DetectorConfig(vis_low_threshold=0.15, vis_low_ticks=20, min_ticks_before_failure=15)
        det = StateDetector(cfg)
        det.reset_subtask(tick=0, subtask_id="approach_target", budget_ticks=200, initial_inventory={}, has_target_mask=True)
        triggered = None
        for t in range(30):
            sig = det.update(
                StepObservation(
                    tick=t,
                    position_xyz=(t * 0.2, 64.0, 0.0),
                    inventory_counts={},
                    policy_ctx=PolicyContext(value=0.5, visibility=0.05),
                )
            )
            if sig.should_handoff:
                triggered = sig
                break
        self.assertIsNotNone(triggered)
        self.assertEqual(triggered.reason, "visibility_lost")

    def test_visibility_drop(self) -> None:
        cfg = DetectorConfig(vis_drop_delta=0.45, vis_drop_sustain_ticks=10, min_ticks_before_failure=10)
        det = StateDetector(cfg)
        det.reset_subtask(tick=0, subtask_id="acquire_resource", budget_ticks=200, initial_inventory={}, has_target_mask=True)
        triggered = None
        for t in range(30):
            vis = 0.95 if t < 10 else 0.20
            sig = det.update(
                StepObservation(
                    tick=t,
                    inventory_counts={},
                    policy_ctx=PolicyContext(value=0.5, visibility=vis),
                )
            )
            if sig.should_handoff:
                triggered = sig
                break
        self.assertIsNotNone(triggered)
        self.assertEqual(triggered.reason, "visibility_drop")


class TestGeometry3D(unittest.TestCase):
    def test_reproject_identity_roundtrip(self) -> None:
        pose = CameraPose(x=10.0, y=64.0, z=-5.0, pitch=12.0, yaw=35.0)
        for pt in ((500, 500), (250, 700), (780, 220)):
            out = reproject_norm_point(pt, pose, pose, range_m=4.0)
            self.assertIsNotNone(out)
            self.assertAlmostEqual(out[0], pt[0], delta=1)
            self.assertAlmostEqual(out[1], pt[1], delta=1)

    def test_reproject_yaw_shift_moves_point_opposite_camera_turn(self) -> None:
        src = CameraPose(x=0.0, y=64.0, z=0.0, pitch=0.0, yaw=0.0)
        # Turning camera right (+15 deg yaw) shifts a centered world point left (x < 500)
        dst = CameraPose(x=0.0, y=64.0, z=0.0, pitch=0.0, yaw=15.0)
        out = reproject_norm_point((500, 500), src, dst, range_m=4.0)
        self.assertIsNotNone(out)
        self.assertLess(out[1], 450)

    def test_reproject_behind_camera_returns_none(self) -> None:
        src = CameraPose(x=0.0, y=64.0, z=0.0, pitch=0.0, yaw=0.0)
        dst = CameraPose(x=0.0, y=64.0, z=0.0, pitch=0.0, yaw=180.0)
        self.assertIsNone(reproject_norm_point((500, 500), src, dst, range_m=4.0))


class TestTableRequirement(unittest.TestCase):
    def test_wooden_pickaxe_requires_table_in_inventory(self) -> None:
        no_table = {"inventory": {0: {"type": "oak_planks", "quantity": 6}, 1: {"type": "stick", "quantity": 4}}}
        with_table = {
            "inventory": {
                0: {"type": "oak_planks", "quantity": 6},
                1: {"type": "stick", "quantity": 4},
                2: {"type": "crafting_table", "quantity": 1},
            }
        }
        self.assertNotIn("craft:wooden_pickaxe", list_craftable_commands(no_table))
        self.assertIn("craft:wooden_pickaxe", list_craftable_commands(with_table))


if __name__ == "__main__":
    unittest.main()
