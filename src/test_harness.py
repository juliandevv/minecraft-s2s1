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
from agents.masking import (  # noqa: E402
    generate_goal_mask,
    resize_mask,
    resize_rgb,
    resolve_sam2_max_area_frac,
)
from local_s2 import (  # noqa: E402
    LocalTacticalS2,
    OpenHALocalS2,
    _parse_or_salvage_json,
    build_tactical_json_schema,
    infer_subtask_for_motion,
    parse_openha_motion_response,
    parse_qwen_point_xy_to_yx,
)
from harness.bridge import (  # noqa: E402
    HarnessBridge,
    StallUnstickReflex,
    check_raw_material_wake,
    should_pause_on_trigger,
    should_skip_duplicate_s3_tools,
    should_wake_s2_on_s3,
)
from harness.detector import DetectorConfig, StateDetector, StepObservation  # noqa: E402
from harness.geometry import (  # noqa: E402
    CameraPose,
    estimate_target_world_xyz,
    maybe_reproject_target,
    reproject_norm_point,
)
from harness.interfaces import ActionAgent, EnvAdapter, GoalSpec, HandoffSignal, PolicyContext  # noqa: E402
from harness.memory import (  # noqa: E402
    LandmarkSnapshot,
    PlanState,
    StructuredMemory,
    SubtaskRecord,
    make_landmark_thumb,
    relative_bearing_deg,
)
from harness.subtasks import (  # noqa: E402
    INTERACTION_TYPE_TO_ID,
    SUBTASK_CATALOG,
    build_active_catalog,
    get_subtask,
    resolve_interaction_id,
)
from tools import (  # noqa: E402
    execute_fallback_command,
    format_craftable_summary,
    list_craftable_commands,
)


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
        self.cmds_executed: list[str] = []

    def step(self, action: dict):
        self.last_action = dict(action)
        frame = np.zeros((224, 224, 3), dtype=np.uint8)
        info = {
            "pov": frame,
            "player_pos": {"x": 1.0, "y": 64.0, "z": 2.0, "pitch": 10.0, "yaw": -20.0},
            "inventory": {0: {"type": "oak_log", "quantity": 2}},
        }
        return {"image": frame}, 0.0, False, info

    def execute_cmd(self, cmd: str):
        self.cmds_executed.append(cmd)
        frame = np.zeros((224, 224, 3), dtype=np.uint8)
        info = {
            "pov": frame,
            "player_pos": {"x": 0.0, "y": 64.0, "z": 0.0, "pitch": 0.0, "yaw": 0.0},
            "inventory": {0: {"type": "wooden_sword", "quantity": 1}},
        }
        return {"image": frame}, 0.0, False, info


class _FakeSim:
    def __init__(self) -> None:
        self.env = _FakeEnv()
        self.closed = False
        self.settle_steps = 0

    def reset(self):
        frame = np.zeros((224, 224, 3), dtype=np.uint8)
        info = {
            "pov": frame,
            "player_pos": {"x": 0.0, "y": 64.0, "z": 0.0, "pitch": 0.0, "yaw": 0.0},
            "inventory": {},
        }
        return {"image": frame}, info

    def noop_action(self) -> dict:
        return self.env.action_space.no_op()

    def step(self, action: dict):
        self.settle_steps += 1
        raw_obs, r, done, raw_info = self.env.step(action)
        return raw_obs, r, done, False, raw_info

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
        import json
        from unittest import mock

        schema = build_tactical_json_schema(list(SUBTASK_CATALOG.keys()))
        # Ultra-compact 4-key schema: s, t, p, e
        self.assertEqual(schema["required"], ["s", "t", "p", "e"])
        self.assertIn("acquire_resource", schema["properties"]["s"]["enum"])
        self.assertNotIn("thought", schema["properties"])

        fake_body = json.dumps({
            "choices": [{
                "message": {
                    "content": json.dumps({
                        "s": "acquire_resource",
                        "t": "birch_log",
                        "p": [130, 380],
                        "e": False,
                    })
                }
            }],
            "usage": {"prompt_tokens": 220, "completion_tokens": 22},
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
        self.assertEqual(dec.target_label, "birch_log")
        # Native [x=130, y=380] must be swapped to harness [y=380, x=130]
        self.assertEqual(dec.target_point_yx, [380, 130])
        self.assertEqual(meta["raw_point_xy"], [130, 380])
        self.assertFalse(meta["needs_s3"])
        self.assertEqual(s2.stats.calls_ok, 1)

    def test_truncated_json_salvage(self) -> None:
        # Compact s/t/p/e truncated payload
        truncated_compact = '{"s": "hunt_target", "t": "sheep", "p": [610, 440], "e": fal'
        parsed_c, salvaged_c = _parse_or_salvage_json(truncated_compact, set(SUBTASK_CATALOG.keys()))
        self.assertTrue(salvaged_c)
        self.assertIsNotNone(parsed_c)
        self.assertEqual(parsed_c["subtask_id"], "hunt_target")
        self.assertEqual(parsed_c["target_label"], "sheep")
        self.assertEqual(parsed_c["point_2d"], [610, 440])
        self.assertFalse(parsed_c["needs_s3"])

        # Legacy schema truncated payload still supported
        truncated = (
            '{"thought": "Oak trunk right ahead", "prev_outcome": "in_progress", '
            '"subtask_id": "acquire_resource", "target_label": "oak_log", '
            '"point_2d": [420, 510], "needs_s3": fal'
        )
        parsed, salvaged = _parse_or_salvage_json(truncated, set(SUBTASK_CATALOG.keys()))
        self.assertTrue(salvaged)
        self.assertIsNotNone(parsed)
        self.assertEqual(parsed["subtask_id"], "acquire_resource")
        self.assertEqual(parsed["point_2d"], [420, 510])
        self.assertEqual(parsed["target_label"], "oak_log")

    def test_init_cmd_adapter_execution(self) -> None:
        sim = _FakeSim()
        adapter = MineStudioAdapter(sim=sim)
        adapter.reset()
        res = adapter.execute_cmd("/summon minecraft:sheep ~4 ~1 ~4", settle_ticks=2)
        self.assertEqual(sim.env.cmds_executed, ["/summon minecraft:sheep ~4 ~1 ~4"])
        self.assertEqual(sim.settle_steps, 2)
        self.assertEqual(res.frame_rgb.shape, (224, 224, 3))


class TestWave1Upgrades(unittest.TestCase):
    def test_bridge_generation_id_guard_and_escalate(self) -> None:
        mem = StructuredMemory()
        bridge = HarnessBridge(memory=mem)
        frame = np.zeros((360, 640, 3), dtype=np.uint8)
        bridge.update_snapshot(0, frame, "empty")

        # Periodic poll reads gen=0
        snap0 = bridge.read_for_local_s2()
        gen0 = snap0[-1]
        self.assertEqual(gen0, 0)

        # Hard handoff increments gen to 1
        waiting_gen = bridge.request_replan(10, "visibility_lost")
        self.assertEqual(waiting_gen, 1)

        # Stale poll posts decision with gen=0 -> must NOT clear waiting_for_handoff_replan
        dummy_dec = LocalTacticalS2(subtask_catalog=SUBTASK_CATALOG)
        from local_s2 import LocalS2Decision
        stale_dec = LocalS2Decision(observation="stale", subtask_id="explore_for")
        bridge.post_decision(5, stale_dec, frame, None, {}, "poll", gen=gen0)
        item = bridge.consume_decision()
        self.assertIsNotNone(item)
        self.assertLess(item[3], waiting_gen)

        # Real handoff worker reads gen=1 and posts decision with gen=1 -> clears wait
        snap1 = bridge.read_for_local_s2()
        self.assertEqual(snap1[-1], 1)
        fresh_dec = LocalS2Decision(observation="fresh", subtask_id="acquire_resource")
        bridge.post_decision(10, fresh_dec, frame, None, {}, "visibility_lost", gen=snap1[-1])
        item2 = bridge.consume_decision()
        self.assertIsNotNone(item2)
        self.assertGreaterEqual(item2[3], waiting_gen)

        # Thread-safe S3 escalation debounce
        self.assertTrue(bridge.try_escalate_s3(100, cooldown_ticks=200))
        self.assertFalse(bridge.try_escalate_s3(250, cooldown_ticks=200))
        self.assertTrue(bridge.try_escalate_s3(300, cooldown_ticks=200))

    def test_initial_s3_wake_and_rtc_pause_policy(self) -> None:
        # First non-empty target_hint must wake S2 even when prev_hint is empty
        self.assertTrue(
            should_wake_s2_on_s3("Gather wood", "", "Chop oak logs", "oak_log", any_tool_ok=False)
        )
        # Same target_hint with reworded directive must NOT wake S2 (prevents ping-pong)
        self.assertFalse(
            should_wake_s2_on_s3("Chop oak logs", "oak_log", "Keep chopping oak trees", "oak_log", any_tool_ok=False)
        )
        # Target class change MUST wake S2
        self.assertTrue(
            should_wake_s2_on_s3("Chop oak logs", "oak_log", "Mine cobblestone", "stone", any_tool_ok=False)
        )
        # Tool success MUST wake S2
        self.assertTrue(
            should_wake_s2_on_s3("Chop oak logs", "oak_log", "Chop oak logs", "oak_log", any_tool_ok=True)
        )

        # RTC-inspired soft_replan_no_pause=True pauses only on hard triggers
        for hard in ("init", "visibility_lost", "pose_stall", "s3_directive_update", "hazard"):
            self.assertTrue(should_pause_on_trigger(hard, pause_on_replan=True, soft_replan_no_pause=True))
        for soft in ("poll", "budget_expired", "visibility_drop", "value_drop", "inventory_gain"):
            self.assertFalse(should_pause_on_trigger(soft, pause_on_replan=True, soft_replan_no_pause=True))

    def test_budget_clamp_allows_short_ego_primitives(self) -> None:
        det = StateDetector()
        det.reset_subtask(tick=0, subtask_id="level_pitch", budget_ticks=14)
        self.assertEqual(det.budget_ticks, 14)
        self.assertFalse(det.update(StepObservation(tick=13)).should_handoff)
        sig = det.update(StepObservation(tick=14))
        self.assertTrue(sig.should_handoff)
        self.assertEqual(sig.reason, "budget_expired")
        # Minimum clamp is 6 ticks
        det.reset_subtask(tick=20, subtask_id="level_pitch", budget_ticks=2)
        self.assertEqual(det.budget_ticks, 6)

    def test_pose_stall_detection_and_suppression(self) -> None:
        cfg = DetectorConfig(
            stall_window_ticks=40,
            stall_min_disp_m=0.35,
            min_ticks_before_failure=40,
            cooldown_ticks=20,
        )
        # MUST fire during locomotion subtasks (approach_target and explore_for)
        for sub_id in ("approach_target", "explore_for"):
            det = StateDetector(cfg)
            det.reset_subtask(tick=0, subtask_id=sub_id, budget_ticks=200, has_target_mask=True)
            triggered = None
            for t in range(46):
                sig = det.update(
                    StepObservation(
                        tick=t,
                        position_xyz=(1.0, 64.0, 1.0),
                        policy_ctx=PolicyContext(value=0.3, visibility=0.8),
                    )
                )
                if sig.should_handoff:
                    triggered = sig
                    break
            self.assertIsNotNone(triggered, f"Expected pose_stall on {sub_id}")
            self.assertEqual(triggered.reason, "pose_stall")

        # MUST NOT fire during acquire_resource (breaking a wood log takes ~60 ticks standing still)
        det_mine = StateDetector(cfg)
        det_mine.reset_subtask(
            tick=0,
            subtask_id="acquire_resource",
            budget_ticks=200,
            initial_inventory={"oak_log": 0},
            target_label="oak_log",
        )
        for t in range(65):
            sig = det_mine.update(
                StepObservation(
                    tick=t,
                    position_xyz=(0.0, 64.0, 0.0),
                    inventory_counts={"oak_log": 0},
                    attack_active=False,
                    policy_ctx=PolicyContext(value=0.3, visibility=0.8),
                )
            )
            self.assertNotEqual(sig.reason, "pose_stall", f"False pose_stall during acquire_resource at tick {t}")

    def test_target_aware_inventory_gain(self) -> None:
        det = StateDetector(DetectorConfig(min_inv_gain_for_handoff=3))
        det.reset_subtask(
            tick=0,
            subtask_id="acquire_resource",
            budget_ticks=250,
            initial_inventory={},
            target_label="oak_tree",
        )
        # Junk gains must be ignored when chopping logs
        self.assertFalse(
            det.update(StepObservation(tick=10, inventory_counts={"wheat_seeds": 2, "oak_sapling": 1, "stick": 2})).should_handoff
        )
        # 1 log is below threshold=2
        self.assertFalse(
            det.update(StepObservation(tick=20, inventory_counts={"wheat_seeds": 2, "oak_log": 1})).should_handoff
        )
        # 2 logs triggers inventory_gain
        sig = det.update(StepObservation(tick=30, inventory_counts={"wheat_seeds": 2, "oak_log": 2}))
        self.assertTrue(sig.should_handoff)
        self.assertEqual(sig.reason, "inventory_gain")
        self.assertEqual(sig.details["gains"], {"oak_log": 2})

        # Stone mining ignores dirt/gravel, triggers on >=2 cobblestone
        det.reset_subtask(tick=40, subtask_id="acquire_resource", budget_ticks=250, initial_inventory={}, target_label="stone")
        self.assertFalse(det.update(StepObservation(tick=50, inventory_counts={"dirt": 4, "gravel": 2})).should_handoff)
        sig_stone = det.update(StepObservation(tick=60, inventory_counts={"dirt": 4, "cobblestone": 2}))
        self.assertTrue(sig_stone.should_handoff)
        self.assertEqual(sig_stone.reason, "inventory_gain")

    def test_hazard_trigger(self) -> None:
        det = StateDetector(DetectorConfig(hazard_health_drop=1.0, hazard_water_ticks=5))
        det.reset_subtask(tick=0, subtask_id="explore_for", budget_ticks=200)
        self.assertFalse(det.update(StepObservation(tick=1, health=20.0)).should_handoff)
        sig = det.update(StepObservation(tick=2, health=18.0))
        self.assertTrue(sig.should_handoff)
        self.assertEqual(sig.reason, "hazard")

    def test_native_aspect_sam2_and_adaptive_max_area(self) -> None:
        from unittest import mock

        self.assertAlmostEqual(resolve_sam2_max_area_frac("acquire_resource", "cobblestone"), 0.30)
        self.assertAlmostEqual(resolve_sam2_max_area_frac("acquire_resource", "oak_tree"), 0.16)

        captured: dict = {}

        def _fake_sam2(frame_rgb, point_yx_px, bbox_yxyx_px, max_area_frac=0.16):
            captured["shape"] = frame_rgb.shape
            captured["pt"] = point_yx_px
            captured["max_area_frac"] = max_area_frac
            m = np.zeros(frame_rgb.shape[:2], dtype=np.uint8)
            m[120:240, 260:380] = 1
            return m

        native_frame = np.zeros((360, 640, 3), dtype=np.uint8)
        with mock.patch("agents.masking._try_sam2_mask", side_effect=_fake_sam2):
            mask = generate_goal_mask(
                native_frame,
                target_point_yx=(500, 500),
                out_size=(224, 224),
                use_sam2=True,
                max_area_frac=0.30,
            )
        # SAM-2 MUST see native 360x640 before resize to 224x224
        self.assertEqual(captured["shape"], (360, 640, 3))
        self.assertEqual(captured["pt"], (180, 320))
        self.assertAlmostEqual(captured["max_area_frac"], 0.30)
        self.assertEqual(mask.shape, (224, 224))
        self.assertEqual(mask[112, 112], 1)

    def test_stationary_reproject_preserves_box_and_parallax_guard(self) -> None:
        dec_f = np.zeros((360, 640, 3), dtype=np.uint8)
        live_f = np.ones((360, 640, 3), dtype=np.uint8)
        pose0 = CameraPose(x=0.0, y=64.0, z=0.0, pitch=0.0, yaw=0.0)
        box = (200, 300, 600, 700)

        # Stationary (dec_pose == cur_pose): skip re-projection AND preserve eff_box
        out_f, out_pt, out_box, used, status = maybe_reproject_target(
            dec_f, live_f, (400, 500), box, pose0, pose0
        )
        self.assertFalse(used)
        self.assertEqual(status, "stationary")
        self.assertEqual(out_box, box)
        self.assertIs(out_f, dec_f)

        # Large displacement (>3.5m) -> parallax_unsafe, preserves eff_box
        far_pose = CameraPose(x=4.0, y=64.0, z=0.0, pitch=0.0, yaw=0.0)
        _, _, out_box2, used2, status2 = maybe_reproject_target(
            dec_f, live_f, (400, 500), box, pose0, far_pose
        )
        self.assertFalse(used2)
        self.assertEqual(status2, "parallax_unsafe")
        self.assertEqual(out_box2, box)

        # Large yaw (>45 deg) -> parallax_unsafe
        turn_pose = CameraPose(x=0.0, y=64.0, z=0.0, pitch=0.0, yaw=60.0)
        _, _, _, used3, status3 = maybe_reproject_target(
            dec_f, live_f, (400, 500), box, pose0, turn_pose
        )
        self.assertFalse(used3)
        self.assertEqual(status3, "parallax_unsafe")

        # Small yaw (10 deg) -> re-projection hits on live_frame
        small_pose = CameraPose(x=0.0, y=64.0, z=0.0, pitch=0.0, yaw=10.0)
        out_f4, out_pt4, out_box4, used4, status4 = maybe_reproject_target(
            dec_f, live_f, (500, 500), box, pose0, small_pose
        )
        self.assertTrue(used4)
        self.assertEqual(status4, "hit")
        self.assertIs(out_f4, live_f)
        self.assertIsNone(out_box4)
        self.assertIsNotNone(out_pt4)

    def test_jump_forward_primitive_and_catalog_filtering_and_cam_ema(self) -> None:
        # Dead use-only subtasks excluded by default, opt-in when include_use_subtasks=True
        cat = build_active_catalog(ego_primitives=True, include_use_subtasks=False)
        self.assertIn("jump_forward", cat)
        self.assertNotIn("interact_target", cat)
        self.assertNotIn("place_block", cat)
        cat_with_use = build_active_catalog(ego_primitives=True, include_use_subtasks=True)
        self.assertIn("interact_target", cat_with_use)

        sim = _FakeSim()
        adapter = MineStudioAdapter(sim=sim)
        adapter.reset()
        adapter.step_ego_primitive("jump_forward")
        self.assertEqual(sim.env.last_action["forward"], 1)
        self.assertEqual(sim.env.last_action["jump"], 1)

        # back_up hops when elapsed_ticks >= 10
        adapter.step_ego_primitive("back_up", elapsed_ticks=2)
        self.assertEqual(sim.env.last_action.get("jump", 0), 0)
        adapter.step_ego_primitive("back_up", elapsed_ticks=12)
        self.assertEqual(sim.env.last_action["back"], 1)
        self.assertEqual(sim.env.last_action["jump"], 1)

        # Camera EMA smoothing blends current and previous camera deltas
        res1 = adapter.step_agent_action(
            {"camera": np.array([10.0, 0.0], dtype=np.float32)},
            mask_profile="navigation",
            cam_ema_alpha=0.5,
        )
        self.assertAlmostEqual(res1.camera_delta_deg[0], 5.0, places=3)
        res2 = adapter.step_agent_action(
            {"camera": np.array([10.0, 0.0], dtype=np.float32)},
            mask_profile="navigation",
            cam_ema_alpha=0.5,
        )
        self.assertAlmostEqual(res2.camera_delta_deg[0], 7.5, places=3)


class TestWave3LongTermControl(unittest.TestCase):
    def test_plan_state_milestones_deps_and_exhausted_zones(self) -> None:
        ps = PlanState()
        ps.set_phase("Mine 3 cobblestone", "stone")
        ps.update_milestones_from_inventory({"oak_log": 2, "wooden_pickaxe": 1})
        self.assertIn("oak_log", ps.completed_milestones)
        self.assertIn("wooden_pickaxe", ps.completed_milestones)

        # Four consecutive pose_stalls at ~(10, 64, 5) mark an exhausted zone (2-3 is not enough)
        for i in range(3):
            rec = SubtaskRecord(i * 40, (i + 1) * 40, "acquire_resource", "stone", "mine", "failed", "pose_stall", {}, 0.1)
            ps.record_subtask_outcome(rec, pos_xyz=(10.0 + i * 0.5, 64.0, 5.0), target_hint="stone")
        self.assertEqual(ps.failed_attempts["stone"], 3)
        self.assertEqual(len(ps.exhausted_zones), 0)

        rec4 = SubtaskRecord(120, 160, "acquire_resource", "stone", "mine", "failed", "pose_stall", {}, 0.2)
        ps.record_subtask_outcome(rec4, pos_xyz=(11.0, 64.0, 5.5), target_hint="stone")
        self.assertEqual(ps.failed_attempts["stone"], 4)
        self.assertEqual(len(ps.exhausted_zones), 1)
        self.assertIn("pose_stall", ps.last_failure_explanation)

        pose_near = CameraPose(x=12.0, y=64.0, z=6.0, pitch=0.0, yaw=0.0)
        s3_block = ps.format_for_s3(current_pose=pose_near)
        self.assertIn("PlanState:", s3_block)
        self.assertIn("DEPS Explain", s3_block)
        self.assertIn("relocate >=15m away", s3_block)

        # Auto-expires exhausted zone once player moves >=12m away
        pose_far = CameraPose(x=25.0, y=64.0, z=5.0, pitch=0.0, yaw=0.0)
        s3_block_far = ps.format_for_s3(current_pose=pose_far)
        self.assertEqual(len(ps.exhausted_zones), 0)
        self.assertNotIn("Exhausted zones:", s3_block_far)

        # Success resets failure counter and records milestone
        rec_ok = SubtaskRecord(120, 180, "acquire_resource", "stone", "mine", "succeeded", "inventory_gain", {"cobblestone": 2}, 2.0)
        ps.record_subtask_outcome(rec_ok, pos_xyz=(30.0, 64.0, 5.0), target_hint="stone")
        self.assertEqual(ps.failed_attempts["stone"], 0)
        self.assertIn("cobblestone", ps.completed_milestones)

    def test_estimate_target_world_xyz_and_bearing_consistency(self) -> None:
        pose = CameraPose(x=0.0, y=64.0, z=0.0, pitch=0.0, yaw=0.0)
        # Center point (500, 500) at yaw=0 projects straight ahead along +Z at range 4.0 m
        wx, wy, wz = estimate_target_world_xyz(pose, (500, 500), range_m=4.0)
        self.assertAlmostEqual(wx, 0.0, places=2)
        self.assertAlmostEqual(wz, 4.0, places=2)
        dist, bearing = relative_bearing_deg(pose, (wx, wy, wz))
        self.assertAlmostEqual(dist, 4.0, places=2)
        self.assertAlmostEqual(bearing, 0.0, places=1)

        # Point on right half of screen (x=800) should yield positive right bearing
        right_xyz = estimate_target_world_xyz(pose, (500, 800), range_m=4.0)
        _, right_bearing = relative_bearing_deg(pose, right_xyz)
        self.assertGreater(right_bearing, 15.0)

    def test_compact_local_s2_stuck_telemetry(self) -> None:
        mem = StructuredMemory()
        mem.add_record(SubtaskRecord(0, 40, "approach_target", "oak_log", "approach", "failed", "pose_stall", {}, 0.1))
        mem.add_record(SubtaskRecord(40, 80, "acquire_resource", "oak_log", "mine", "interrupted", "pose_stall", {}, 0.2))
        compact = mem.format_compact_for_local_s2(max_records=2)
        self.assertIn("disp=0.1m", compact)
        self.assertIn("stuck=2", compact)

    def test_expanded_tools_recipes_smelt_and_plank_note(self) -> None:
        info_stone = {
            "inventory": {
                0: {"type": "cobblestone", "quantity": 8},
                1: {"type": "stick", "quantity": 2},
                2: {"type": "crafting_table", "quantity": 1},
            }
        }
        cmds = list_craftable_commands(info_stone)
        self.assertIn("craft:furnace", cmds)
        self.assertIn("craft:stone_sword", cmds)
        self.assertIn("craft:stone_shovel", cmds)

        info_smelt = {
            "inventory": {
                0: {"type": "furnace", "quantity": 1},
                1: {"type": "mutton", "quantity": 2},
                2: {"type": "coal", "quantity": 1},
                3: {"type": "iron_ore", "quantity": 1},
            }
        }
        cmds_smelt = list_craftable_commands(info_smelt)
        self.assertIn("smelt:cooked_mutton", cmds_smelt)
        self.assertIn("smelt:iron_ingot", cmds_smelt)

        # Execute smelt:cooked_mutton against _FakeSim
        sim = _FakeSim()
        ok, msg, _, _ = execute_fallback_command(sim, "smelt:cooked_mutton", {}, info_smelt)
        self.assertTrue(ok)
        self.assertIn("cooked_mutton", msg)
        self.assertIn("/give @p minecraft:cooked_mutton 1", sim.env.cmds_executed)

        # Plank planning note triggers when logs/planks are low without crafting_table
        info_low_wood = {"inventory": {0: {"type": "oak_planks", "quantity": 4}}}
        summary = format_craftable_summary(info_low_wood)
        self.assertIn("do NOT craft sticks before having crafting_table", summary)


class TestWave45ControlUpgrades(unittest.TestCase):
    def test_dig_down_primitive_and_early_cobble_handoff(self) -> None:
        cat = build_active_catalog(ego_primitives=True)
        self.assertIn("dig_down", cat)
        self.assertEqual(cat["dig_down"].default_budget_ticks, 55)
        self.assertIn("inventory_gain", cat["dig_down"].progress_signals)

        sim = _FakeSim()
        adapter = MineStudioAdapter(sim=sim)
        adapter.reset()
        adapter.step_ego_primitive("dig_down", mask_profile="gathering", elapsed_ticks=2)
        self.assertEqual(sim.env.last_action["attack"], 1)
        self.assertEqual(sim.env.last_action["forward"], 1)
        # Steeper +82 deg pitch target steps at +12 deg/tick from level
        self.assertAlmostEqual(float(sim.env.last_action["camera"][0]), 12.0, places=2)

        adapter.step_ego_primitive("dig_down", mask_profile="gathering", elapsed_ticks=20)
        self.assertEqual(sim.env.last_action["attack"], 1)
        self.assertEqual(sim.env.last_action["forward"], 0)

        # Second forward pulse on ticks 25..30 to step cleanly into shaft
        adapter.step_ego_primitive("dig_down", mask_profile="gathering", elapsed_ticks=27)
        self.assertEqual(sim.env.last_action["attack"], 1)
        self.assertEqual(sim.env.last_action["forward"], 1)

        # Detector ignores dirt during dig_down, triggers inventory_gain on cobblestone >= 2
        det = StateDetector()
        det.reset_subtask(tick=0, subtask_id="dig_down", budget_ticks=55, initial_inventory={})
        self.assertFalse(det.update(StepObservation(tick=15, inventory_counts={"dirt": 3})).should_handoff)
        sig = det.update(StepObservation(tick=30, inventory_counts={"dirt": 3, "cobblestone": 2}))
        self.assertTrue(sig.should_handoff)
        self.assertEqual(sig.reason, "inventory_gain")

    def test_auto_unstick_reflex_cycle_and_reset(self) -> None:
        reflex = StallUnstickReflex()
        seq = [reflex.next_primitive() for _ in range(4)]
        self.assertEqual(seq, ["jump_forward", "back_up", "turn_right", "jump_forward"])
        self.assertEqual(reflex.streak, 4)
        reflex.reset()
        self.assertEqual(reflex.streak, 0)
        self.assertEqual(reflex.next_primitive(), "jump_forward")

    def test_raw_material_wake_and_debounce(self) -> None:
        last_wakes: dict[str, int] = {}
        self.assertIsNone(check_raw_material_wake({"oak_log": 2}, last_wakes, tick=10))
        self.assertEqual(check_raw_material_wake({"oak_log": 3}, last_wakes, tick=20), "logs_for_wood_pick")
        # Debounced within 120 ticks
        self.assertIsNone(check_raw_material_wake({"oak_log": 4}, last_wakes, tick=80))
        # Fires again after debounce if still uncrafted
        self.assertEqual(check_raw_material_wake({"oak_log": 4}, last_wakes, tick=145), "logs_for_wood_pick")
        # Suppressed once wooden_pickaxe is crafted
        self.assertIsNone(check_raw_material_wake({"oak_log": 4, "wooden_pickaxe": 1}, last_wakes, tick=300))
        # Triggers on cobblestone >= 3 for stone pickaxe
        self.assertEqual(
            check_raw_material_wake({"wooden_pickaxe": 1, "cobblestone": 3}, last_wakes, tick=310),
            "cobble_for_stone_pick",
        )
        # Triggers on cobblestone >= 8 for furnace
        self.assertEqual(
            check_raw_material_wake({"stone_pickaxe": 1, "cobblestone": 8}, last_wakes, tick=320),
            "cobble_for_furnace",
        )
        # Triggers on mutton + furnace for smelt
        self.assertEqual(
            check_raw_material_wake({"stone_pickaxe": 1, "furnace": 1, "mutton": 1}, last_wakes, tick=330),
            "mutton_for_smelt",
        )

    def test_cam_ema_alpha_light_smoothing_responsiveness(self) -> None:
        sim = _FakeSim()
        adapter = MineStudioAdapter(sim=sim)
        adapter.reset()
        # With alpha=0.20, output is 80% new + 20% prev (snappy, minimal lag)
        res = adapter.step_agent_action(
            {"camera": np.array([10.0, -5.0], dtype=np.float32)},
            mask_profile="navigation",
            cam_ema_alpha=0.20,
        )
        self.assertAlmostEqual(res.camera_delta_deg[0], 8.0, places=3)
        self.assertAlmostEqual(res.camera_delta_deg[1], -4.0, places=3)

    def test_idempotent_crafting_table_and_s3_duplicate_guard(self) -> None:
        sim = _FakeSim()
        info_has_table = {
            "inventory": {
                0: {"type": "oak_planks", "quantity": 8},
                1: {"type": "crafting_table", "quantity": 1},
            }
        }
        ok, msg, _, _ = execute_fallback_command(sim, "craft:crafting_table", {}, info_has_table)
        self.assertTrue(ok)
        self.assertIn("already have crafting_table", msg)
        # Must NOT consume planks or issue any slash commands
        self.assertEqual(sim.env.cmds_executed, [])

        self.assertTrue(should_skip_duplicate_s3_tools(tick=901, last_s3_tool_tick=900, cooldown_ticks=20))
        self.assertTrue(should_skip_duplicate_s3_tools(tick=919, last_s3_tool_tick=900, cooldown_ticks=20))
        self.assertFalse(should_skip_duplicate_s3_tools(tick=920, last_s3_tool_tick=900, cooldown_ticks=20))

    def test_wave5a_idempotent_single_instance_and_local_s2_override(self) -> None:
        sim = _FakeSim()
        info_owned = {
            "inventory": {
                0: {"type": "cobblestone", "quantity": 12},
                1: {"type": "stick", "quantity": 4},
                2: {"type": "crafting_table", "quantity": 1},
                3: {"type": "stone_pickaxe", "quantity": 1},
                4: {"type": "furnace", "quantity": 1},
            }
        }
        # Already-owned single-instance items must be excluded from list_craftable_commands
        cmds = list_craftable_commands(info_owned)
        self.assertNotIn("craft:stone_pickaxe", cmds)
        self.assertNotIn("craft:furnace", cmds)
        self.assertNotIn("craft:crafting_table", cmds)
        self.assertIn("craft:stone_sword", cmds)

        # Calling craft:stone_pickaxe or craft:furnace when already owned is a zero-cost idempotent no-op
        ok1, msg1, _, _ = execute_fallback_command(sim, "craft:stone_pickaxe", {}, info_owned)
        ok2, msg2, _, _ = execute_fallback_command(sim, "craft:furnace", {}, info_owned)
        self.assertTrue(ok1)
        self.assertTrue(ok2)
        self.assertIn("already have stone_pickaxe", msg1)
        self.assertIn("already have furnace", msg2)
        self.assertEqual(sim.env.cmds_executed, [])

        # Local S2 prompt explicitly overrides 'Explore'/'Relocate' when target is visible
        s2 = LocalTacticalS2(subtask_catalog=SUBTASK_CATALOG)
        self.assertIn("Even if the directive says 'Explore' or 'Relocate'", s2._system_prompt)
        self.assertIn("staircase_out", s2._system_prompt)

    def test_wave5d_staircase_out_and_include_dig_down_flag(self) -> None:
        cat_default = build_active_catalog(ego_primitives=True, include_dig_down=True)
        self.assertIn("dig_down", cat_default)
        self.assertIn("staircase_out", cat_default)
        self.assertEqual(cat_default["staircase_out"].default_budget_ticks, 60)

        cat_no_dig = build_active_catalog(ego_primitives=True, include_dig_down=False)
        self.assertNotIn("dig_down", cat_no_dig)
        self.assertIn("staircase_out", cat_no_dig)

        sim = _FakeSim()
        adapter = MineStudioAdapter(sim=sim)
        adapter.reset()

        # Phase 1 (ticks 0..24): pitch up (-25 deg), attack=1
        adapter.step_ego_primitive("staircase_out", mask_profile="gathering", elapsed_ticks=5)
        self.assertEqual(sim.env.last_action["attack"], 1)
        self.assertEqual(sim.env.last_action["forward"], 0)
        self.assertLess(float(sim.env.last_action["camera"][0]), 0.0)

        # Phase 2 (ticks 25..44): pitch down (+15 deg), attack=1, forward=1
        adapter.step_ego_primitive("staircase_out", mask_profile="gathering", elapsed_ticks=30)
        self.assertEqual(sim.env.last_action["attack"], 1)
        self.assertEqual(sim.env.last_action["forward"], 1)
        self.assertGreater(float(sim.env.last_action["camera"][0]), 0.0)

        # Phase 3 (ticks 45..59): pitch slightly up (-10 deg), forward=1, jump=1
        adapter.step_ego_primitive("staircase_out", mask_profile="gathering", elapsed_ticks=50)
        self.assertEqual(sim.env.last_action["forward"], 1)
        self.assertEqual(sim.env.last_action["jump"], 1)
        self.assertLess(float(sim.env.last_action["camera"][0]), 0.0)

    def test_openha_motion_parsing_and_config(self) -> None:
        raw, norm = parse_openha_motion_response("Motion: move forward, attack / mine\n")
        self.assertEqual(raw, "move forward, attack / mine")
        self.assertEqual(norm, "move forward,attack/mine")

        raw2, norm2 = parse_openha_motion_response("Motion: jump, place / use")
        self.assertEqual(raw2, "jump, place / use")
        self.assertEqual(norm2, "jump,place/use")

        self.assertEqual(infer_subtask_for_motion("jump,place/use"), ("place_block", "interact"))
        self.assertEqual(infer_subtask_for_motion("move forward,attack/mine"), ("acquire_resource", "mine"))
        self.assertEqual(infer_subtask_for_motion("turn left,move forward"), ("explore_for", "approach"))

        # Verify zero-shortcut config loads cleanly
        try:
            import tomllib
        except ModuleNotFoundError:
            import tomli as tomllib  # type: ignore[no-redef]
        cfg_path = SRC_DIR.parent / "configs" / "openha_motion.toml"
        with cfg_path.open("rb") as f:
            cfg = tomllib.load(f)
        self.assertEqual(cfg["system1"]["backend"], "motion_policy")
        self.assertFalse(cfg["system1"]["ego_primitives"])
        self.assertFalse(cfg["system1"]["include_dig_down"])
        self.assertFalse(cfg["system1"]["reproject_3d"])
        self.assertTrue(cfg["system1"]["soft_replan_no_pause"])
        self.assertEqual(cfg["system2_local"]["mode"], "openha_motion")
        self.assertIn("11000", cfg["system2_local"]["base_url"])

        # Verify OpenHALocalS2 instantiation
        s2 = OpenHALocalS2(base_url=cfg["system2_local"]["base_url"])
        self.assertIn("place / use", s2._system_prompt)

    def test_openha_grounding_coa_and_dual_s1(self) -> None:
        from agents.dual_s1_agent import DualS1Agent
        from local_s2 import parse_openha_grounding_response

        # Grounding parser with CraftJarvis no_approach remapping
        g_type, pt = parse_openha_grounding_response(
            "Grounding: Approach oak log(611,419) \nAction: move(0, 0) and press(w)",
            no_approach=True,
            default_interaction="mine",
        )
        self.assertEqual(g_type, "mine")
        self.assertEqual(pt, [419, 611])  # (x, y) -> [y, x]

        g_type2, pt2 = parse_openha_grounding_response(
            "Grounding: Approach sheep(300,500)",
            no_approach=True,
            default_interaction="hunt",
        )
        self.assertEqual(g_type2, "hunt")
        self.assertEqual(pt2, [500, 300])

        g_exp, pt_exp = parse_openha_grounding_response("Grounding: Explore", no_approach=True)
        self.assertEqual(g_exp, "explore")
        self.assertIsNone(pt_exp)

        # DualS1Agent routes grounded goals -> rocket and ungrounded/no_op -> motion
        class _FakeSubAgent:
            def __init__(self, tag: str) -> None:
                self.tag = tag
                self.goals: list[GoalSpec] = []
                self.has_target_mask = tag == "rocket"
                self.last_mask_area_frac = 0.05 if tag == "rocket" else 0.0

            def reset(self) -> None:
                self.goals.clear()

            def set_goal(self, goal: GoalSpec) -> None:
                self.goals.append(goal)

            def act(self, obs: object):
                return {"tag": np.array([1 if self.tag == "rocket" else 0])}, PolicyContext(value=0.5, visibility=0.8)

        fake_r = _FakeSubAgent("rocket")
        fake_m = _FakeSubAgent("motion")
        dual = DualS1Agent(rocket_agent=fake_r, motion_agent=fake_m, explore_motion="move forward,jump")

        # Grounded Mine -> ROCKET-3
        dual.set_goal(GoalSpec(skill_id="acquire_resource", instruction="Mine", interaction_type="mine", target_point_yx=(419, 611)))
        self.assertEqual(dual.active_backend, "rocket")
        self.assertTrue(dual.has_target_mask)
        act_r, _ = dual.act({})
        self.assertEqual(int(act_r["tag"][0]), 1)

        # Ungrounded no_op -> Motion_policy with explore_motion fallback
        dual.set_goal(GoalSpec(skill_id="explore_for", instruction="Motion: no_op", interaction_type="approach", target_point_yx=None))
        self.assertEqual(dual.active_backend, "motion")
        self.assertFalse(dual.has_target_mask)
        self.assertEqual(fake_m.goals[-1].metadata["motion"], "move forward,jump")
        act_m, _ = dual.act({})
        self.assertEqual(int(act_m["tag"][0]), 0)
        self.assertEqual(dual.backend_ticks, {"rocket": 1, "motion": 1})

        # Verify openha_dual_s1.toml loads cleanly
        try:
            import tomllib
        except ModuleNotFoundError:
            import tomli as tomllib  # type: ignore[no-redef]
        cfg_path = SRC_DIR.parent / "configs" / "openha_dual_s1.toml"
        with cfg_path.open("rb") as f:
            cfg = tomllib.load(f)
        self.assertEqual(cfg["system1"]["backend"], "dual_s1")
        self.assertTrue(cfg["system1"]["use_sam2"])
        self.assertFalse(cfg["system1"]["ego_primitives"])
        self.assertEqual(cfg["system2_local"]["mode"], "openha_grounding_coa")
        self.assertTrue(cfg["system2_local"]["no_approach"])

        # Semantic target-class guard rejects wrong-class groundings (e.g. cobblestone when wanting oak_log)
        from local_s2 import (
            canonicalize_openha_grounding_instruction,
            grounding_matches_target_hint,
            parse_openha_grounding_with_label,
        )

        self.assertEqual(
            canonicalize_openha_grounding_instruction(
                "Turn around and explore away from the exhausted zone to find oak trees.", "oak_log"
            ),
            "Mine the oak log from the tree.",
        )
        self.assertEqual(
            canonicalize_openha_grounding_instruction("Look down, dig through dirt to stone, and mine 3 cobblestone.", "stone"),
            "Mine the stone block.",
        )

        g_t, pt_c, lbl_c = parse_openha_grounding_with_label("Grounding: Mine cobblestone(517,867)")
        self.assertEqual((g_t, pt_c, lbl_c), ("mine", [867, 517], "cobblestone"))
        self.assertFalse(grounding_matches_target_hint("cobblestone", "tree trunk"))
        self.assertFalse(grounding_matches_target_hint("crafting table", "oak_log"))
        self.assertTrue(grounding_matches_target_hint("oak log", "tree trunk"))
        self.assertFalse(grounding_matches_target_hint("dirt", "stone"))
        self.assertTrue(grounding_matches_target_hint("dirt", "dirt"))
        self.assertTrue(grounding_matches_target_hint("stone", "stone"))

        try:
            from system2 import (
                StrategicStep,
                StrategicSystem3Decision,
                StrategicSystem3Orchestrator,
                resolve_plan_steps,
            )

            # Duck-typed legacy single-step object still resolves cleanly into a 2-step chunk
            from types import SimpleNamespace

            s3d = SimpleNamespace(
                observation="Need stone beneath dirt.",
                plan_steps=[],
                tactical_directive="Mine the stone block.",
                target_hint="stone",
                s2_mode="motion_then_ground",
                motion_command="turn down,attack/mine",
                motion_ticks=120,
            )
            legacy_steps = resolve_plan_steps(s3d)
            self.assertEqual(len(legacy_steps), 2)
            self.assertEqual(legacy_steps[0].mode, "motion")
            self.assertEqual(legacy_steps[0].command, "turn down,attack/mine")
            self.assertEqual(legacy_steps[1].mode, "grounding")
            self.assertEqual(legacy_steps[1].command, "Mine the stone block.")

            # Clean schema: no legacy duplicate motor fields on StrategicSystem3Decision
            schema_fields = set(StrategicSystem3Decision.model_fields.keys())
            self.assertEqual(
                schema_fields,
                {"observation", "plan_steps", "wake_on_inv", "fallback_commands", "goal_complete"},
            )

            # Multi-step receding-horizon action chunk (capped at 3 steps + deduplicated motion tokens)
            chunk_dec = StrategicSystem3Decision(
                observation="Chunking orientation + grounding.",
                plan_steps=[
                    StrategicStep(mode="motion", command="turn right, turn right, attack / mine", ticks=35),
                    StrategicStep(mode="motion", command="turn up,turn up", ticks=25),
                    StrategicStep(mode="grounding", command="Mine the stone block.", target_hint="stone", ticks=100),
                    StrategicStep(mode="motion", command="move forward", ticks=40),
                ],
            )
            resolved = resolve_plan_steps(chunk_dec)
            self.assertEqual(len(resolved), 3)
            self.assertEqual([s.mode for s in resolved], ["motion", "motion", "grounding"])
            self.assertEqual(resolved[0].command, "turn right,attack/mine")
            self.assertEqual(resolved[1].command, "turn up")
            self.assertEqual(resolved[2].target_hint, "stone")

            # General body spec v3 prompt: no hardcoded stone dig-down or pit-escape macros
            dummy_s3 = StrategicSystem3Orchestrator.__new__(StrategicSystem3Orchestrator)
            dummy_s3.enable_tools = True
            dummy_s3.tool_mode = "json_batch"
            prompt = dummy_s3._build_prompt(
                goal="Craft a stone_pickaxe",
                current_directive="",
                inventory_summary="wooden_pickaxe: 1",
                craftable_text="(none)",
                memory_text="PlanState: phase=init",
                trigger_reason="poll",
                proprioception_text="held=wooden_pickaxe, pitch=+10deg (level), yaw=0deg, y=64.0, hp=20.0/20, water=no",
            )
            self.assertIn("Body Spec (Timing, Coordinates & Lower Layers)", prompt)
            self.assertIn("General Survival Principles", prompt)
            self.assertIn("held=wooden_pickaxe", prompt)
            self.assertIn("hp=20.0/20", prompt)
            self.assertNotIn("CRITICAL FOR STONE", prompt)

            prompt_hist = dummy_s3._build_prompt(
                goal="Craft a stone_pickaxe",
                current_directive="",
                inventory_summary="wooden_pickaxe: 1",
                craftable_text="(none)",
                memory_text="PlanState: phase=init",
                trigger_reason="poll",
                has_history_frames=True,
            )
            self.assertIn("rolling sequence of recent frames", prompt_hist)

            # S3 rolling history buffer sampling at 30t vs 60t intervals
            f = np.zeros((32, 32, 3), dtype=np.uint8)
            b30 = HarnessBridge(memory=StructuredMemory(), s3_history_interval_ticks=30)
            for t in (0, 15, 30, 60, 90):
                b30.update_snapshot(t, f, "empty", pose=CameraPose(0.0, 64.0, 0.0, float(t), 0.0))
            _, _, hist30, *_ = b30.read_for_s3(history_count=2)
            self.assertEqual([age for age, _, _ in hist30], [60, 30])

            b60 = HarnessBridge(memory=StructuredMemory(), s3_history_interval_ticks=60)
            for t in (0, 30, 60, 90, 120):
                b60.update_snapshot(t, f, "empty", pose=CameraPose(0.0, 64.0, 0.0, float(t), 0.0))
            _, _, hist60, *_ = b60.read_for_s3(history_count=2)
            self.assertEqual([age for age, _, _ in hist60], [120, 60])
        except ModuleNotFoundError:
            pass

    def test_m6g_stage_io_and_chunk_report(self) -> None:
        from harness.memory import ChunkExecutionReport
        from local_s2 import LocalS2Decision
        from tools import get_held_item

        # 1. Held item extraction: mainhand preferred, hotbar fallback, empty_hand default
        self.assertEqual(
            get_held_item({"equipped_items": {"mainhand": {"type": "wooden_pickaxe", "quantity": 1}}}),
            "wooden_pickaxe",
        )
        inv_info = {"inventory": {"0": {"type": "dirt", "quantity": 12}, "4": {"type": "stone_pickaxe", "quantity": 1}}}
        self.assertEqual(get_held_item(inv_info, selected_slot=1), "dirt")
        self.assertEqual(get_held_item(inv_info, selected_slot=5), "stone_pickaxe")
        self.assertEqual(get_held_item(inv_info, selected_slot=2), "empty_hand")

        # 2. ChunkExecutionReport + HarnessBridge S2->S3 miss tracking & format_for_s3
        mem = StructuredMemory()
        mem.last_chunk_report = ChunkExecutionReport(
            start_tick=100,
            steps_planned=["motion:turn down(15t)", "grounding:Mine the stone block.(100t)"],
            steps_completed=1,
            end_tick=160,
            end_reason="target_not_visible",
            start_pose=CameraPose(0.0, 64.0, 0.0, 0.0, 10.0),
            end_pose=CameraPose(3.0, 63.0, 4.0, 45.0, 25.0),
            start_inv={"wooden_pickaxe": 1},
            end_inv={"wooden_pickaxe": 1, "dirt": 2},
        )
        mem.last_chunk_report.record_visibility(0.8)
        mem.last_chunk_report.record_visibility(0.4)

        bridge = HarnessBridge(memory=mem)
        frame = np.zeros((32, 32, 3), dtype=np.uint8)
        bridge.update_snapshot(160, frame, "wooden_pickaxe: 1, dirt: 2", pose=CameraPose(3.0, 63.0, 4.0, 45.0, 25.0))

        dec_rej = LocalS2Decision(observation="Motion: turn right", subtask_id="explore_for")
        bridge.post_decision(
            120,
            dec_rej,
            frame,
            None,
            {"grounded_label": "dirt", "grounding_rejected": True, "grounding_explored": False, "point_yx": None},
            "poll",
        )
        self.assertEqual(bridge.consecutive_s2_grounding_misses, 1)
        bridge.post_decision(
            140,
            dec_rej,
            frame,
            None,
            {"grounded_label": "", "grounding_rejected": False, "grounding_explored": True, "point_yx": None},
            "poll",
        )
        self.assertEqual(bridge.consecutive_s2_grounding_misses, 2)

        *_, s3_mem_text, _ = bridge.read_for_s3(history_count=0)
        self.assertIn("Last chunk (60t, 1/2 steps, status=target_not_visible)", s3_mem_text)
        self.assertIn("dPitch=+45deg, dYaw=+15deg, dY=-1.0, dXZ=5.0m", s3_mem_text)
        self.assertIn("dInv=dirt:+2", s3_mem_text)
        self.assertIn("rejected_wrong_class={dirt:1}", s3_mem_text)
        self.assertIn("not_visible_explore=1", s3_mem_text)
        self.assertIn("mean_vis=0.60", s3_mem_text)

        # Valid grounding hit resets miss streak
        dec_ok = LocalS2Decision(observation="Grounding: mine stone [500, 500]", subtask_id="acquire_resource")
        bridge.post_decision(
            165,
            dec_ok,
            frame,
            None,
            {"grounded_label": "stone", "grounding_rejected": False, "grounding_explored": False, "point_yx": [500, 500]},
            "poll",
        )
        self.assertEqual(bridge.consecutive_s2_grounding_misses, 0)
        self.assertEqual(mem.last_chunk_report.s2_grounded.get("stone"), 1)

    def test_m6h_wake_on_inv_and_bridge_tool_rpc(self) -> None:
        import threading
        from harness.bridge import check_s3_wake_on_inv

        # 1. S3-declared wake_on_inv watches (#logs, #planks, exact item)
        self.assertIsNone(check_s3_wake_on_inv([("#logs", 3)], {"oak_log": 1, "birch_log": 1}))
        self.assertEqual(
            check_s3_wake_on_inv([("#logs", 3)], {"oak_log": 2, "birch_log": 1}),
            "#logs>=3",
        )
        self.assertEqual(
            check_s3_wake_on_inv([("cobblestone", 8)], {"cobblestone": 9, "oak_log": 5}),
            "cobblestone>=8",
        )
        self.assertIsNone(check_s3_wake_on_inv([("cobblestone", 8)], {"oak_log": 10}))

        # 2. Thread-safe main-thread tool RPC on HarnessBridge (used by native_tools mode)
        bridge = HarnessBridge(memory=StructuredMemory())
        out_box: dict[str, object] = {}

        def _worker() -> None:
            out_box["res"] = bridge.execute_tools_sync(["craft:planks", "equip:wooden_pickaxe"], timeout_sec=2.0)

        t = threading.Thread(target=_worker)
        t.start()
        req = None
        for _ in range(50):
            req = bridge.poll_tool_request()
            if req is not None:
                break
            import time
            time.sleep(0.01)
        self.assertIsNotNone(req)
        assert req is not None
        cmds, done_evt, res_box = req
        self.assertEqual(cmds, ["craft:planks", "equip:wooden_pickaxe"])
        res_box.update({"results": [{"cmd": "craft:planks", "ok": True, "msg": "ok"}], "inventory": "oak_planks: 4", "held": "wooden_pickaxe"})
        done_evt.set()
        t.join(timeout=2.0)
        self.assertEqual(out_box["res"]["held"], "wooden_pickaxe")  # type: ignore[index]

    def test_m7a_er_frame_ring_buffer_and_reprojection(self) -> None:
        bridge = HarnessBridge(memory=StructuredMemory(), s3_history_interval_ticks=30)
        f0 = np.full((360, 640, 3), 10, dtype=np.uint8)
        f30 = np.full((360, 640, 3), 30, dtype=np.uint8)
        f60 = np.full((360, 640, 3), 60, dtype=np.uint8)
        p0 = CameraPose(x=0.0, y=64.0, z=0.0, pitch=0.0, yaw=0.0)
        p30 = CameraPose(x=0.0, y=64.0, z=0.0, pitch=0.0, yaw=5.0)
        p60 = CameraPose(x=0.0, y=64.0, z=0.0, pitch=0.0, yaw=12.0)

        bridge.update_snapshot(0, f0, "empty", pose=p0)
        bridge.update_snapshot(30, f30, "empty", pose=p30)
        bridge.update_snapshot(60, f60, "oak_log: 1", pose=p60)

        tick, cur_fid, cur_f, cur_p, hist, inv, _prop, _mem, _reason, _gen = bridge.read_for_er(history_count=2)
        self.assertEqual(tick, 60)
        self.assertEqual(cur_fid, "f60")
        self.assertEqual(inv, "oak_log: 1")
        self.assertEqual([h[0] for h in hist], ["f0", "f30"])
        self.assertEqual([h[1] for h in hist], [60, 30])

        # Exact frame lookup from ring buffer + 3D re-projection onto live pose
        entry = bridge.lookup_frame("f30")
        self.assertIsNotNone(entry)
        assert entry is not None
        src_t, src_f, src_p = entry
        self.assertEqual(src_t, 30)
        self.assertEqual(int(src_f[0, 0, 0]), 30)
        out_f, out_pt, _box, used, status = maybe_reproject_target(
            dec_frame=src_f,
            live_frame=f60,
            eff_pt=(500, 500),
            eff_box=None,
            dec_pose=src_p,
            cur_pose=p60,
        )
        self.assertTrue(used)
        self.assertEqual(status, "hit")
        self.assertIs(out_f, f60)
        self.assertIsNotNone(out_pt)
        self.assertIsNone(bridge.lookup_frame("f9999"))

    def test_m7a_er_orchestrator_tools_and_stats(self) -> None:
        from types import SimpleNamespace
        try:
            from google.genai import types as _genai_types  # noqa: F401
            from er_brain import ERDecision, GeminiEROrchestrator, build_er_system_instruction
        except ModuleNotFoundError as exc:
            self.skipTest(f"Optional dependency not installed on this host: {exc}")

        # Static system instruction is deterministic for prompt caching
        self.assertEqual(build_er_system_instruction(True), build_er_system_instruction(True))

        class _FakeModels:
            def __init__(self, responses: list[object]) -> None:
                self._responses = list(responses)
                self.calls = 0

            def generate_content(self, model: str, contents: object, config: object) -> object:
                idx = min(self.calls, len(self._responses) - 1)
                self.calls += 1
                return self._responses[idx]

        def _make_resp(fcs: list[tuple[str, dict[str, object]]], in_tok: int = 500, cached: int = 200, out_tok: int = 40, think: int = 80) -> object:
            fc_objs = [SimpleNamespace(name=n, args=a) for n, a in fcs]
            return SimpleNamespace(
                function_calls=fc_objs,
                candidates=[SimpleNamespace(content=SimpleNamespace(role="model", parts=[]))],
                usage_metadata=SimpleNamespace(
                    prompt_token_count=in_tok,
                    cached_content_token_count=cached,
                    candidates_token_count=out_tok,
                    thoughts_token_count=think,
                ),
            )

        frame = np.zeros((240, 320, 3), dtype=np.uint8)
        pose = CameraPose(x=0.0, y=64.0, z=0.0, pitch=0.0, yaw=0.0)

        # 1. ground_target with wake_on_inv and cached/thinking token telemetry
        fake_client = SimpleNamespace(
            models=_FakeModels([
                _make_resp([
                    ("ground_target", {
                        "frame_id": "f60",
                        "point_yx": [450, 510],
                        "action": "mine",
                        "label": "oak_log",
                        "max_ticks": 120,
                        "wake_on_inv": [{"item": "#logs", "count": 3}],
                        "observation": "Chopping visible oak trunk.",
                    })
                ])
            ])
        )
        er = GeminiEROrchestrator(client=fake_client)
        dec, meta = er.decide("f60", frame, pose, "Get logs", "empty", "PlanState: init")
        self.assertIsInstance(dec, ERDecision)
        assert dec is not None
        self.assertEqual(dec.kind, "ground_target")
        self.assertEqual(dec.frame_id, "f60")
        self.assertEqual(dec.point_yx, [450, 510])
        self.assertEqual(dec.action, "mine")
        self.assertEqual(len(dec.wake_on_inv), 1)
        self.assertEqual(meta["cached_tokens"], 200)
        self.assertEqual(er.stats.summary()["cache_hit_pct"], 40.0)

        # 2. Multi-turn: failed craft blocks speculative finish_goal -> second round recovers via run_motion
        fake_client2 = SimpleNamespace(
            models=_FakeModels([
                _make_resp([
                    ("execute_inventory_tools", {"commands": ["craft:stone_pickaxe"]}),
                    ("finish_goal", {"observation": "Speculative finish"}),
                ]),
                _make_resp([
                    ("run_motion", {"command": "turn right,turn right", "ticks": 15, "observation": "Need more cobble."})
                ]),
            ])
        )
        er2 = GeminiEROrchestrator(client=fake_client2)
        tool_calls_seen: list[list[str]] = []

        def _fail_tool(cmds: list[str]) -> dict[str, object]:
            tool_calls_seen.append(cmds)
            return {"results": [{"cmd": cmds[0], "ok": False, "msg": "missing cobble"}], "inventory": "empty", "held": "empty_hand"}

        dec2, meta2 = er2.decide("f90", frame, pose, "Craft stone_pickaxe", "empty", "PlanState: init", tool_executor=_fail_tool)
        assert dec2 is not None
        self.assertEqual(tool_calls_seen, [["craft:stone_pickaxe"]])
        self.assertEqual(dec2.kind, "run_motion")
        self.assertEqual(dec2.motion_command, "turn right")
        self.assertEqual(dec2.max_ticks, 15)
        self.assertEqual(meta2["native_tool_rounds"], 1)


if __name__ == "__main__":
    unittest.main()
