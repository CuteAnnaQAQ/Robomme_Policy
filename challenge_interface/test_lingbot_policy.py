"""不依赖 GPU、模拟器或 WebSocket 的 LingbotVAPolicy 协议测试。"""

from __future__ import annotations

import unittest
from typing import Any

import numpy as np

from challenge_interface.lingbot_policy import LingbotVAPolicy


class FakeLingBotClient:
    def __init__(
        self,
        *,
        action_value: float = 0.5,
        first_conditioned_frames: int = 1,
    ) -> None:
        self.action_value = action_value
        self.first_conditioned_frames = first_conditioned_frames
        self.requests: list[dict[str, Any]] = []
        self.cache_started = False
        self.closed = False

    def infer(self, request: dict[str, Any]) -> dict[str, Any]:
        self.requests.append(request)
        if request.get("reset", False):
            self.cache_started = False
            return {}
        if request.get("compute_kv_cache", False):
            self.cache_started = True
            return {}

        conditioned = 0 if self.cache_started else self.first_conditioned_frames
        action = np.full((8, 4, 4), self.action_value, dtype=np.float32)
        action[7] = 2.0
        return {
            "action": action,
            "action_representation": request.get(
                "test_action_representation", "absolute_joint"
            ),
            "conditioned_action_frames": conditioned,
        }

    def close(self) -> None:
        self.closed = True


def make_inputs(
    length: int,
    *,
    first: bool,
    prompt: str = "move the cube",
) -> dict[str, Any]:
    front = []
    wrist = []
    joints = []
    grippers = []
    for index in range(length):
        front.append(np.full((8, 8, 3), index % 255, dtype=np.uint8))
        wrist.append(np.full((8, 8, 3), (index + 1) % 255, dtype=np.uint8))
        joints.append(np.arange(7, dtype=np.float32) + index)
        grippers.append(np.array([0.04 if index % 2 else 0.0], dtype=np.float32))
    return {
        "front_rgb_list": front,
        "wrist_rgb_list": wrist,
        "joint_state_list": joints,
        "gripper_state_list": grippers,
        "task_goal": [prompt],
        "is_first_step": first,
    }


class LingbotVAPolicyTest(unittest.TestCase):
    def test_online_episode_returns_12_then_16_actions(self) -> None:
        client = FakeLingBotClient()
        policy = LingbotVAPolicy(model=client)

        first = policy.infer(make_inputs(1, first=True))["actions"]
        second = policy.infer(make_inputs(12, first=False))["actions"]

        self.assertEqual(first.shape, (12, 8))
        self.assertEqual(second.shape, (16, 8))
        self.assertEqual(first.dtype, np.float32)
        self.assertTrue(first.flags.c_contiguous)
        cache_requests = [r for r in client.requests if r.get("compute_kv_cache")]
        self.assertEqual([len(r["obs"]) for r in cache_requests], [12])
        self.assertEqual(cache_requests[0]["state"].shape, (8, 4, 4))

    def test_initial_demonstration_prefills_all_cache_chunks(self) -> None:
        client = FakeLingBotClient()
        policy = LingbotVAPolicy(model=client)

        output = policy.infer(make_inputs(30, first=True))["actions"]

        self.assertEqual(output.shape, (16, 8))
        cache_requests = [r for r in client.requests if r.get("compute_kv_cache")]
        self.assertEqual([len(r["obs"]) for r in cache_requests], [12, 16, 16])
        prediction_requests = [
            r
            for r in client.requests
            if "obs" in r and not r.get("compute_kv_cache", False)
        ]
        self.assertEqual([len(r["obs"]) for r in prediction_requests], [1, 1])

    def test_reset_is_deferred_until_the_new_prompt_arrives(self) -> None:
        client = FakeLingBotClient()
        policy = LingbotVAPolicy(model=client)
        policy.infer(make_inputs(1, first=True, prompt="task one"))

        policy.reset()
        self.assertEqual(sum(bool(r.get("reset")) for r in client.requests), 1)
        policy.infer(make_inputs(1, first=True, prompt="task two"))

        resets = [r for r in client.requests if r.get("reset")]
        self.assertEqual([r["prompt"] for r in resets], ["task one", "task two"])
        policy.close()
        self.assertTrue(client.closed)

    def test_feedback_length_and_prompt_are_episode_invariants(self) -> None:
        client = FakeLingBotClient()
        policy = LingbotVAPolicy(model=client)
        policy.infer(make_inputs(1, first=True))

        with self.assertRaisesRegex(ValueError, "expected 12, got 11"):
            policy.infer(make_inputs(11, first=False))

        policy.reset()
        policy.infer(make_inputs(1, first=True, prompt="original"))
        with self.assertRaisesRegex(ValueError, "task_goal changed"):
            policy.infer(make_inputs(12, first=False, prompt="changed"))

    def test_joint_delta_conversion_and_demo_proxy_actions(self) -> None:
        client = FakeLingBotClient()
        policy = LingbotVAPolicy(
            model=client,
            action_representation="joint_delta",
        )
        initial = make_inputs(2, first=True)
        # The fake response must advertise the same representation as the policy.
        original_infer = client.infer

        def infer_delta(request: dict[str, Any]) -> dict[str, Any]:
            response = original_infer(request)
            if "action" in response:
                response["action_representation"] = "joint_delta"
            return response

        client.infer = infer_delta  # type: ignore[method-assign]

        actions = policy.infer(initial)["actions"]
        np.testing.assert_allclose(actions[0, :7], initial["joint_state_list"][-1] + 0.5)
        self.assertEqual(actions[0, 7], 1.0)

        cache_request = next(r for r in client.requests if r.get("compute_kv_cache"))
        cache_rows = cache_request["state"].transpose(1, 2, 0).reshape(-1, 8)
        np.testing.assert_allclose(cache_rows[4, :7], np.ones(7, dtype=np.float32))
        np.testing.assert_allclose(cache_rows[5:, :7], 0.0)

    def test_first_prediction_requires_one_conditioned_frame(self) -> None:
        policy = LingbotVAPolicy(
            model=FakeLingBotClient(first_conditioned_frames=2)
        )
        with self.assertRaisesRegex(RuntimeError, "exactly one"):
            policy.infer(make_inputs(1, first=True))


if __name__ == "__main__":
    unittest.main()
