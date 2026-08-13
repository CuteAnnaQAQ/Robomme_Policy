"""将 LingBot action chunk 转换为 RoboMME 可执行的 8D action。"""
# 删除条件帧，按时间展开，delta->absolute,夹爪限幅
from __future__ import annotations

import dataclasses
from typing import Any, Literal

import numpy as np


ActionRepresentation = Literal["absolute_joint", "joint_delta"]


@dataclasses.dataclass(frozen=True)
class LingBotRoboMMEActionConverter:
    """校验、按时间展开并解释 LingBot action chunk。

    RoboMME 执行绝对目标 ``[panda_j0, ..., panda_j6, gripper]``。官方
    RoboMME LeRobot 数据集已经采用这种绝对 8D 格式，因此默认使用
    ``absolute_joint``。仅当 checkpoint 明确使用 RoboMME/OpenPI 风格的
    关节增量训练时，才使用 ``joint_delta``。
    """

    action_representation: ActionRepresentation = "absolute_joint"
    action_dim: int = 8
    frame_chunk_size: int = 4
    action_per_frame: int = 4
    default_conditioned_action_frames: int = 1
    clip_gripper: bool = True

    def convert(
        self,
        response: dict[str, Any],
        *,
        current_state: np.ndarray | None = None,
    ) -> np.ndarray:
        if "action" not in response:
            raise RuntimeError(
                f"LingBot response has no 'action': {response.keys()}"
            )

        response_representation = response.get(
            "action_representation", self.action_representation
        )
        if response_representation != self.action_representation:
            raise ValueError(
                "LingBot action representation mismatch: "
                f"client expects {self.action_representation!r}, server returned "
                f"{response_representation!r}"
            )

        action = np.asarray(response["action"], dtype=np.float32)
        expected_shape = (
            self.action_dim,
            self.frame_chunk_size,
            self.action_per_frame,
        )
        if action.shape != expected_shape:
            raise ValueError(
                f"Expected LingBot action shape {expected_shape}, got {action.shape}"
            )
        if not np.isfinite(action).all():
            raise ValueError("LingBot action contains NaN or Inf")

        conditioned_frames = int(
            response.get(
                "conditioned_action_frames",
                self.default_conditioned_action_frames,
            )
        )
        if not 0 <= conditioned_frames < action.shape[1]:
            raise ValueError(
                f"Invalid conditioned action frames={conditioned_frames} for "
                f"action shape {action.shape}"
            )

        executable = action[:, conditioned_frames:, :]
        plan = executable.transpose(1, 2, 0).reshape(-1, self.action_dim).copy()

        if self.action_representation == "joint_delta":
            if current_state is None:
                raise ValueError(
                    "current_state is required for joint_delta action conversion"
                )
            state = np.asarray(current_state, dtype=np.float32)
            if state.shape != (self.action_dim,) or not np.isfinite(state).all():
                raise ValueError(
                    f"Expected finite RoboMME state shape ({self.action_dim},), "
                    f"got {state.shape}"
                )
            # 与 RoboMME/OpenPI 的 AbsoluteActions 保持一致：预测窗口中的每个
            # 目标都相对于本次推理时的初始 state，而不是在 action chunk 内累加。
            plan[:, :7] += state[None, :7]
        elif self.action_representation != "absolute_joint":
            raise ValueError(
                f"Unsupported action representation {self.action_representation!r}"
            )

        if self.clip_gripper:
            plan[:, 7] = np.clip(plan[:, 7], -1.0, 1.0)

        return np.ascontiguousarray(plan, dtype=np.float32)
