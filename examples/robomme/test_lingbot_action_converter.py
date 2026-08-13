from __future__ import annotations

import sys
import types
import unittest
from pathlib import Path

import numpy as np


sys.path.insert(0, str(Path(__file__).resolve().parent))

from lingbot_action_converter import LingBotRoboMMEActionConverter


class _FakeWebsocketClientPolicy:
    def __init__(self, *args, **kwargs) -> None:
        self.response = {}

    def infer(self, observation):
        return self.response


_fake_client_package = types.ModuleType("openpi_client")
_fake_client_module = types.ModuleType(
    "openpi_client.websocket_client_policy"
)
_fake_client_module.WebsocketClientPolicy = _FakeWebsocketClientPolicy
_fake_client_package.websocket_client_policy = _fake_client_module
sys.modules.setdefault("openpi_client", _fake_client_package)
sys.modules.setdefault(
    "openpi_client.websocket_client_policy", _fake_client_module
)

from lingbot_websocket_client import LingBotWebsocketClientPolicy


def _chunk() -> np.ndarray:
    return np.arange(8 * 4 * 4, dtype=np.float32).reshape(8, 4, 4)


class LingBotActionConverterTest(unittest.TestCase):
    def test_absolute_chunk_is_flattened_in_temporal_order(self) -> None:
        action = _chunk()
        converter = LingBotRoboMMEActionConverter(clip_gripper=False)

        plan = converter.convert({"action": action})

        self.assertEqual(plan.shape, (12, 8))
        np.testing.assert_array_equal(plan[0], action[:, 1, 0])
        np.testing.assert_array_equal(plan[-1], action[:, 3, 3])

    def test_server_conditioned_frame_metadata_is_authoritative(self) -> None:
        action = _chunk()
        converter = LingBotRoboMMEActionConverter(clip_gripper=False)

        plan = converter.convert(
            {"action": action, "conditioned_action_frames": 0}
        )

        self.assertEqual(plan.shape, (16, 8))
        np.testing.assert_array_equal(plan[0], action[:, 0, 0])

    def test_joint_delta_is_converted_to_absolute_targets(self) -> None:
        action = np.zeros((8, 4, 4), dtype=np.float32)
        action[:7, 1:, :] = np.arange(1, 8, dtype=np.float32)[:, None, None]
        action[7, 1:, :] = 2.0
        state = np.arange(10, 18, dtype=np.float32)
        converter = LingBotRoboMMEActionConverter(
            action_representation="joint_delta"
        )

        plan = converter.convert(
            {
                "action": action,
                "action_representation": "joint_delta",
            },
            current_state=state,
        )

        np.testing.assert_array_equal(
            plan[0, :7], state[:7] + np.arange(1, 8)
        )
        self.assertTrue(np.all(plan[:, 7] == 1.0))

    def test_representation_mismatch_and_nonfinite_values_are_rejected(
        self,
    ) -> None:
        converter = LingBotRoboMMEActionConverter()
        with self.assertRaisesRegex(ValueError, "representation mismatch"):
            converter.convert(
                {
                    "action": _chunk(),
                    "action_representation": "joint_delta",
                }
            )

        action = _chunk()
        action[0, 0, 0] = np.nan
        with self.assertRaisesRegex(ValueError, "NaN or Inf"):
            converter.convert({"action": action})

    def test_dedicated_client_uses_production_converter(self) -> None:
        client = LingBotWebsocketClientPolicy()
        client.response = {
            "action": _chunk(),
            "action_representation": "absolute_joint",
            "conditioned_action_frames": 0,
        }

        plan, response = client.infer_action_plan({"obs": []})

        self.assertIs(response, client.response)
        self.assertEqual(plan.shape, (16, 8))
        np.testing.assert_array_equal(plan[0, :7], _chunk()[:7, 0, 0])
        self.assertEqual(plan[0, 7], 1.0)


if __name__ == "__main__":
    unittest.main()
