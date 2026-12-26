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

from adapters.minestudio_adapter import MineStudioAdapter  # noqa: E402
from agents.masking import generate_goal_mask, resize_mask, resize_rgb  # noqa: E402
from local_s2 import LocalTacticalS2, build_tactical_json_schema, parse_qwen_point_xy_to_yx  # noqa: E402
from harness.detector import DetectorConfig, StateDetector, StepObservation  # noqa: E402
from harness.geometry import CameraPose, reproject_norm_point  # noqa: E402
from harness.interfaces import ActionAgent, EnvAdapter, GoalSpec, HandoffSignal, PolicyContext  # noqa: E402
from harness.memory import (  # noqa: E402
    LandmarkSnapshot,
    StructuredMemory,
    SubtaskRecord,
    make_landmark_thumb,
    relative_bearing_deg,
)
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

    def test_landmark_relative_bearing_and_thumbs(self) -> None:
        pose = CameraPose(x=0.0, y=64.0, z=0.0, pitch=0.0, yaw=0.0)
        # With yaw=0 in Minecraft/geometry.py, +Z is ahead, -X is right, +X is left
        dist_ahead, bear_ahead = relative_bearing_deg(pose, (0.0, 64.0, 10.0))
        self.assertAlmostEqual(dist_ahead, 10.0, places=2)
        self.assertAlmostEqual(bear_ahead, 0.0, places=1)

        dist_right, bear_right = relative_bearing_deg(pose, (-10.0, 64.0, 0.0))
        self.assertAlmostEqual(dist_right, 10.0, places=2)
        self.assertAlmostEqual(bear_right, 90.0, places=1)

        mem = StructuredMemory()
        thumb = make_landmark_thumb(np.zeros((360, 640, 3), dtype=np.uint8))
        self.assertIsNotNone(thumb)
        self.assertEqual(thumb.shape, (72, 128, 3))
        mem.add_landmark(LandmarkSnapshot(tick=10, label="oak_tree", position_xyz=(-10.0, 64.0, 0.0), image_thumb=thumb))
        text = mem.format_for_planner(current_pose=pose)
        self.assertIn("dist=10.0m", text)
        self.assertIn("bearing=+90deg (right)", text)
        self.assertEqual(len(mem.recent_landmark_thumbs()), 1)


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

    def test_value_drop_and_policy_summary_trend(self) -> None:
        cfg = DetectorConfig(val_drop_delta=0.6, val_drop_sustain_ticks=10, min_ticks_before_failure=10)
        det = StateDetector(cfg)
        det.reset_subtask(
            tick=0,
            subtask_id="acquire_resource",
            budget_ticks=200,
            initial_inventory={},
            has_target_mask=True,
        )
        triggered = None
        for t in range(30):
            val = 0.8 if t < 10 else -0.2
            sig = det.update(
                StepObservation(
                    tick=t,
                    inventory_counts={},
                    policy_ctx=PolicyContext(value=val, visibility=0.8),
                )
            )
            if sig.should_handoff:
                triggered = sig
                break
        self.assertIsNotNone(triggered)
        self.assertEqual(triggered.reason, "value_drop")
        trend = det.value_trend()
        self.assertIsNotNone(trend)
        self.assertLess(trend, -0.5)
        summary = det.format_policy_summary(PolicyContext(value=-0.2, visibility=0.8))
        self.assertIn("trend", summary)
        self.assertIn("peak 0.80", summary)


class _FakeActionSpace:
    def no_op(self) -> dict:
        return {
            "forward": 0,
            "back": 0,
            "attack": 0,
            "use": 0,
            "inventory": 0,
            "drop": 0,
            "camera": np.array([0.0, 0.0], dtype=np.float32),
            **{f"hotbar.{i}": 0 for i in range(1, 10)},
        }


class _FakeEnv:
    def __init__(self) -> None:
        self.action_space = _FakeActionSpace()
        self.last_action: dict | None = None

    def step(self, action: dict):
        self.last_action = dict(action)
        frame = np.zeros((224, 224, 3), dtype=np.uint8)
        info = {
            "pov": frame,
            "player_pos": {"x": 1.0, "y": 64.0, "z": 2.0, "pitch": 10.0, "yaw": -20.0},
            "inventory": {0: {"type": "oak_log", "quantity": 2}},
        }
        return {"image": frame}, 0.0, False, info


class _FakeSim:
    def __init__(self) -> None:
        self.env = _FakeEnv()
        self.closed = False

    def reset(self):
        frame = np.zeros((224, 224, 3), dtype=np.uint8)
        info = {
            "pov": frame,
            "player_pos": {"x": 0.0, "y": 64.0, "z": 0.0, "pitch": 0.0, "yaw": 0.0},
            "inventory": {},
        }
        return {"image": frame}, info

    def _wrap_obs_info(self, raw_obs, raw_info):
        return raw_obs, raw_info

    def agent_action_to_env_action(self, action: dict) -> dict:
        out = self.env.action_space.no_op()
        out.update(action)
        return out

    def close(self) -> None:
        self.closed = True


class TestEnvAdapter(unittest.TestCase):
    def test_minestudio_adapter_protocol_and_masking(self) -> None:
        sim = _FakeSim()
        adapter = MineStudioAdapter(sim=sim)
        self.assertIsInstance(adapter, EnvAdapter)

        init_res = adapter.reset()
        self.assertEqual(init_res.frame_rgb.shape, (224, 224, 3))

        res = adapter.step_agent_action(
            {"attack": 1, "use": 1, "hotbar.3": 1, "camera": np.array([25.0, -30.0], dtype=np.float32)},
            mask_profile="gathering",
            mask_enabled=True,
            max_cam_deg=12.0,
        )
        self.assertTrue(res.attack_active)
        self.assertEqual(res.camera_delta_deg, (12.0, -12.0))
        self.assertEqual(sim.env.last_action["use"], 0)
        self.assertEqual(sim.env.last_action["hotbar.3"], 0)
        self.assertEqual(adapter.masked_counts["use"], 1)
        self.assertEqual(adapter.masked_counts["hotbar"], 1)
        self.assertEqual(adapter.inventory_counts(), {"oak_log": 2})
        self.assertIn("craft:planks", adapter.list_available_tools())

        ego_res = adapter.step_ego_primitive("back_up")
        self.assertFalse(ego_res.terminated)
        self.assertEqual(sim.env.last_action["back"], 1)

        adapter.close()
        self.assertTrue(sim.closed)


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


class TestLocalTacticalS2(unittest.TestCase):
    def test_qwen_xy_to_yx_swap_and_clamp(self) -> None:
        self.assertEqual(parse_qwen_point_xy_to_yx([100, 300]), [300, 100])
        self.assertEqual(parse_qwen_point_xy_to_yx([1200, -50]), [0, 1000])
        self.assertIsNone(parse_qwen_point_xy_to_yx(None))
        self.assertIsNone(parse_qwen_point_xy_to_yx([100]))

    def test_tactical_schema_and_mocked_decide(self) -> None:
        import io
        import json
        from unittest import mock

        schema = build_tactical_json_schema(list(SUBTASK_CATALOG.keys()))
        self.assertIn("acquire_resource", schema["properties"]["subtask_id"]["enum"])
        self.assertIn("point_2d", schema["required"])

        fake_body = json.dumps({
            "choices": [{
                "message": {
                    "content": json.dumps({
                        "thought": "Birch trunk directly ahead in range.",
                        "prev_outcome": "succeeded",
                        "subtask_id": "acquire_resource",
                        "target_label": "birch_log",
                        "point_2d": [130, 380],
                        "needs_s3": False,
                    })
                }
            }],
            "usage": {"prompt_tokens": 350, "completion_tokens": 52},
        }).encode("utf-8")

        class _FakeResp:
            def __enter__(self):
                return self

            def __exit__(self, *args):
                return False

            def read(self):
                return fake_body

        s2 = LocalTacticalS2(subtask_catalog=SUBTASK_CATALOG)
        frame = np.zeros((360, 640, 3), dtype=np.uint8)
        with mock.patch("urllib.request.urlopen", return_value=_FakeResp()):
            dec, meta = s2.decide(frame_rgb=frame, directive="Chop birch logs")
        self.assertIsNotNone(dec)
        self.assertEqual(dec.subtask_id, "acquire_resource")
        self.assertEqual(dec.interaction_type, "mine")
        # Native [x=130, y=380] must be swapped to harness [y=380, x=130]
        self.assertEqual(dec.target_point_yx, [380, 130])
        self.assertEqual(meta["raw_point_xy"], [130, 380])
        self.assertFalse(meta["needs_s3"])
        self.assertEqual(s2.stats.calls_ok, 1)


if __name__ == "__main__":
    unittest.main()
