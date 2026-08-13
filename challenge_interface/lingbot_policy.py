"""LingBot-VA 到 RoboMME Challenge Policy 的完整流式适配。"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any, Literal, Protocol

import numpy as np


ActionRepresentation = Literal["absolute_joint", "joint_delta"]


class LingBotClient(Protocol):
    def infer(self, observation: dict[str, Any]) -> dict[str, Any]: ...

    def close(self) -> None: ...


def _as_rgb_uint8(value: Any, name: str) -> np.ndarray:
    image = np.asarray(value)
    if image.ndim != 3 or image.shape[-1] != 3:
        raise ValueError(f"{name} must be HWC RGB, got {image.shape}")
    if not np.isfinite(image).all():
        raise ValueError(f"{name} contains NaN or Inf")
    if image.dtype != np.uint8:
        image = image.astype(np.float32)
        if image.size and image.min() >= 0.0 and image.max() <= 1.0:
            image *= 255.0
        image = np.clip(np.rint(image), 0, 255).astype(np.uint8)
    return np.ascontiguousarray(image)


def _pack_state(joint_state: Any, gripper_state: Any) -> np.ndarray:
    joints = np.asarray(joint_state, dtype=np.float32).reshape(-1)
    gripper = np.asarray(gripper_state, dtype=np.float32).reshape(-1)
    if joints.shape != (7,) or gripper.size < 1:
        raise ValueError(
            "RoboMME state must contain seven joints and at least one gripper "
            f"value, got {joints.shape} and {gripper.shape}"
        )
    state = np.concatenate([joints, gripper[:1]]).astype(np.float32)
    if not np.isfinite(state).all():
        raise ValueError("RoboMME state contains NaN or Inf")
    return state


def _task_prompt(task_goal: Any) -> str:
    if isinstance(task_goal, str):
        prompt = task_goal
    elif isinstance(task_goal, Sequence) and task_goal:
        prompt = str(task_goal[0])
    else:
        raise ValueError("task_goal must be a non-empty string or sequence")
    prompt = prompt.strip()
    if not prompt:
        raise ValueError("task_goal must not be empty")
    return prompt


class LingBotRoboMMEActionConverter:
    """将 LingBot ``[8,F,H]`` 输出转换为 RoboMME 绝对关节动作。"""

    def __init__(
        self,
        *,
        action_representation: ActionRepresentation = "absolute_joint",
        action_dim: int = 8,
        frame_chunk_size: int = 4,
        action_per_frame: int = 4,
        default_conditioned_action_frames: int = 1,
    ) -> None:
        self.action_representation = action_representation
        self.action_dim = action_dim
        self.frame_chunk_size = frame_chunk_size
        self.action_per_frame = action_per_frame
        self.default_conditioned_action_frames = default_conditioned_action_frames

    def convert(
        self,
        response: dict[str, Any],
        *,
        current_state: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray, int]:
        if "action" not in response:
            raise RuntimeError(f"LingBot response has no 'action': {response.keys()}")

        representation = response.get(
            "action_representation", self.action_representation
        )
        if representation != self.action_representation:
            raise ValueError(
                "LingBot action representation mismatch: client expects "
                f"{self.action_representation!r}, server returned {representation!r}"
            )

        raw_action = np.asarray(response["action"], dtype=np.float32)
        expected = (
            self.action_dim,
            self.frame_chunk_size,
            self.action_per_frame,
        )
        if raw_action.shape != expected:
            raise ValueError(
                f"Expected LingBot action shape {expected}, got {raw_action.shape}"
            )
        if not np.isfinite(raw_action).all():
            raise ValueError("LingBot action contains NaN or Inf")

        conditioned = int(
            response.get(
                "conditioned_action_frames",
                self.default_conditioned_action_frames,
            )
        )
        if not 0 <= conditioned < self.frame_chunk_size:
            raise ValueError(
                f"Invalid conditioned_action_frames={conditioned} for {expected}"
            )

        plan = raw_action[:, conditioned:, :].transpose(1, 2, 0).reshape(-1, 8)
        plan = plan.copy()
        if self.action_representation == "joint_delta":
            state = np.asarray(current_state, dtype=np.float32)
            if state.shape != (8,) or not np.isfinite(state).all():
                raise ValueError(
                    f"Expected finite current_state shape (8,), got {state.shape}"
                )
            plan[:, :7] += state[None, :7]
        elif self.action_representation != "absolute_joint":
            raise ValueError(
                f"Unsupported action representation {self.action_representation!r}"
            )
        plan[:, 7] = np.clip(plan[:, 7], -1.0, 1.0)
        return np.ascontiguousarray(plan, dtype=np.float32), raw_action, conditioned


class LingbotVAPolicy:
    """把 LingBot-VA 流式服务适配为 RoboMME Challenge Policy。

    RoboMME 每次调用会提供自上一 action chunk 以来累积的观测。本类先把
    已执行观测和上一 LingBot 原始 action chunk 回灌到 KV cache，再预测
    下一段绝对 8D 关节动作。

    首次输入可能包含 RoboMME 的视频示范历史，但 Challenge 接口不提供示范
    planner action。因此使用观测到的绝对关节状态重建代理 action 历史，并从
    夹爪宽度推断开合命令；在线阶段始终回灌模型的精确原始 action chunk。
    """

    def __init__(
        self,
        model: LingBotClient | None = None,
        *,
        lingbot_host: str = "127.0.0.1",
        lingbot_port: int = 29536,
        action_representation: ActionRepresentation = "absolute_joint",
        frame_chunk_size: int = 4,
        action_per_frame: int = 4,
        default_conditioned_action_frames: int = 1,
        connect_timeout: float = 60.0,
        retry_interval: float = 5.0,
    ) -> None:
        if frame_chunk_size < 1 or action_per_frame < 1:
            raise ValueError("frame_chunk_size and action_per_frame must be positive")
        if action_per_frame % 4 != 0:
            raise ValueError("action_per_frame must be divisible by four")

        if model is None:
            from .lingbot_client import LingBotWebsocketClient

            model = LingBotWebsocketClient(
                lingbot_host,
                lingbot_port,
                connect_timeout=connect_timeout,
                retry_interval=retry_interval,
            )
        self._model = model
        self.frame_chunk_size = frame_chunk_size
        self.action_per_frame = action_per_frame
        self.action_representation = action_representation
        # 与 LingBot 官方客户端一致：每 H/4 个低层动作选取执行后的最后一帧，
        # 使每个 latent frame 始终对应 4 张观测。RoboMME 当前 H=4，因此
        # stride=1，实际不会丢弃任何观测。
        self._obs_stride = action_per_frame // 4
        self._converter = LingBotRoboMMEActionConverter(
            action_representation=action_representation,
            frame_chunk_size=frame_chunk_size,
            action_per_frame=action_per_frame,
            default_conditioned_action_frames=default_conditioned_action_frames,
        )
        self.reset()

    def reset(self) -> None:
        """延迟下游 reset，直到首次 infer 获得当前 episode 的 prompt。"""
        self._episode_started = False
        self._prompt: str | None = None
        self._pending_raw_action: np.ndarray | None = None
        self._pending_conditioned_frames = 0
        self._expected_feedback_steps = 0
        self._cache_started = False

    def close(self) -> None:
        close = getattr(self._model, "close", None)
        if callable(close):
            close()

    def _extract_history(
        self, inputs: dict[str, Any]
    ) -> tuple[list[dict[str, np.ndarray]], np.ndarray]:
        required = (
            "front_rgb_list",
            "wrist_rgb_list",
            "joint_state_list",
            "gripper_state_list",
        )
        missing = [key for key in required if key not in inputs]
        if missing:
            raise KeyError(f"RoboMME inputs missing fields: {missing}")

        values = [inputs[key] for key in required]
        lengths = [len(value) for value in values]
        if not lengths or lengths[0] < 1 or len(set(lengths)) != 1:
            raise ValueError(
                "RoboMME observation lists must have the same positive length, "
                f"got {dict(zip(required, lengths))}"
            )

        observations: list[dict[str, np.ndarray]] = []
        states: list[np.ndarray] = []
        for index in range(lengths[0]):
            observations.append(
                {
                    "image": _as_rgb_uint8(
                        inputs["front_rgb_list"][index], f"front_rgb_list[{index}]"
                    ),
                    "wrist_image": _as_rgb_uint8(
                        inputs["wrist_rgb_list"][index], f"wrist_rgb_list[{index}]"
                    ),
                }
            )
            states.append(
                _pack_state(
                    inputs["joint_state_list"][index],
                    inputs["gripper_state_list"][index],
                )
            )
        return observations, np.stack(states, axis=0)

    def _state_to_proxy_action(
        self,
        states: np.ndarray,
        *,
        previous_states: np.ndarray | None = None,
    ) -> np.ndarray:
        proxy = np.asarray(states, dtype=np.float32).copy()
        if self.action_representation == "joint_delta":
            if previous_states is None:
                raise ValueError("joint_delta proxy history requires previous_states")
            previous = np.asarray(previous_states, dtype=np.float32)
            if previous.shape != proxy.shape:
                raise ValueError(
                    "previous_states must match states for joint_delta history, got "
                    f"{previous.shape} and {proxy.shape}"
                )
            proxy[:, :7] -= previous[:, :7]
        # RoboMME 状态存储单指宽度，动作使用 -1/1 夹爪命令。
        proxy[:, 7] = np.where(proxy[:, 7] > 0.02, 1.0, -1.0)
        return proxy

    def _action_tensor_from_rows(
        self,
        rows: np.ndarray,
        *,
        conditioned_prefix: np.ndarray | None = None,
    ) -> np.ndarray:
        rows = np.asarray(rows, dtype=np.float32)
        required_rows = self.frame_chunk_size * self.action_per_frame
        if conditioned_prefix is None:
            flat = rows
        else:
            prefix = np.asarray(conditioned_prefix, dtype=np.float32)
            flat = np.concatenate(
                [prefix.transpose(1, 2, 0).reshape(-1, 8), rows], axis=0
            )
        if flat.shape != (required_rows, 8):
            raise ValueError(
                f"Cache action rows must have shape ({required_rows}, 8), got "
                f"{flat.shape}"
            )
        return np.ascontiguousarray(
            flat.reshape(self.frame_chunk_size, self.action_per_frame, 8).transpose(
                2, 0, 1
            ),
            dtype=np.float32,
        )

    def _cache_chunk(
        self,
        observations: list[dict[str, np.ndarray]],
        raw_action: np.ndarray,
        *,
        conditioned_frames: int,
    ) -> None:
        expected_observations = self.frame_chunk_size * 4
        if not self._cache_started:
            expected_observations -= conditioned_frames * 4
        if len(observations) != expected_observations:
            raise ValueError(
                "LingBot cache observation count does not match its temporal "
                f"contract: expected {expected_observations}, got {len(observations)}"
            )
        response = self._model.infer(
            {
                "obs": observations,
                "compute_kv_cache": True,
                "state": np.ascontiguousarray(raw_action, dtype=np.float32),
            }
        )
        if not isinstance(response, dict):
            raise RuntimeError(
                "LingBot compute_kv_cache returned an invalid response: "
                f"{type(response).__name__}"
            )
        self._cache_started = True

    def _initialize_episode(
        self,
        prompt: str,
        observations: list[dict[str, np.ndarray]],
        states: np.ndarray,
    ) -> tuple[list[dict[str, np.ndarray]], np.ndarray, dict[str, Any] | None]:
        reset_response = self._model.infer({"reset": True, "prompt": prompt})
        if not isinstance(reset_response, dict):
            raise RuntimeError(
                "LingBot reset returned an invalid response: "
                f"{type(reset_response).__name__}"
            )
        self._episode_started = True
        self._prompt = prompt

        # 用第一帧初始化 streaming VAE，并取得首个 cache 的条件 action 前缀。
        bootstrap = self._model.infer({"obs": [observations[0]], "prompt": prompt})
        _, bootstrap_raw, conditioned = self._converter.convert(
            bootstrap, current_state=states[0]
        )
        if conditioned != 1:
            raise RuntimeError(
                "The first LingBot prediction must contain exactly one "
                f"conditioned action frame, got {conditioned}"
            )

        if len(observations) == 1:
            return [observations[0]], states[0], bootstrap

        history_observations = list(observations[1:])
        history_states = np.asarray(states[1:], dtype=np.float32)
        previous_history_states = np.asarray(states[:-1], dtype=np.float32)
        current_observation = observations[-1]
        current_state = states[-1]

        prefix_actions = bootstrap_raw[:, :conditioned, :]
        first_capacity = (
            self.frame_chunk_size - conditioned
        ) * self.action_per_frame
        later_capacity = self.frame_chunk_size * self.action_per_frame
        offset = 0
        first_cache = True
        proxy_rows = self._state_to_proxy_action(
            history_states, previous_states=previous_history_states
        )

        while offset < len(history_observations):
            capacity = first_capacity if first_cache else later_capacity
            take = min(capacity, len(history_observations) - offset)
            obs_group = history_observations[offset : offset + take]
            action_group = proxy_rows[offset : offset + take]

            if take < capacity:
                pad_count = capacity - take
                obs_group = obs_group + [current_observation] * pad_count
                pad_previous = (
                    current_state[None, :]
                    if self.action_representation == "joint_delta"
                    else None
                )
                pad_action = self._state_to_proxy_action(
                    current_state[None, :], previous_states=pad_previous
                )
                action_group = np.concatenate(
                    [action_group, np.repeat(pad_action, pad_count, axis=0)], axis=0
                )

            raw_action = self._action_tensor_from_rows(
                action_group,
                conditioned_prefix=prefix_actions if first_cache else None,
            )
            # 选择每个低层动作分组执行完成后的观测，而不是分组开始前的观测。
            cache_observations = obs_group[
                self._obs_stride - 1 :: self._obs_stride
            ]
            self._cache_chunk(
                cache_observations,
                raw_action,
                conditioned_frames=conditioned if first_cache else 0,
            )
            offset += take
            first_cache = False

        return [current_observation], current_state, None

    def _cache_previous_execution(
        self,
        observations: list[dict[str, np.ndarray]],
        states: np.ndarray,
    ) -> tuple[list[dict[str, np.ndarray]], np.ndarray]:
        if self._pending_raw_action is None:
            raise RuntimeError("LingBot feedback arrived without a pending action chunk")
        if len(observations) != self._expected_feedback_steps:
            raise ValueError(
                "RoboMME feedback length does not match the previously returned "
                f"LingBot chunk: expected {self._expected_feedback_steps}, got "
                f"{len(observations)}"
            )
        # 官方客户端的条件是 (j + 1) % stride == 0，对应以下尾帧切片。
        cache_observations = observations[
            self._obs_stride - 1 :: self._obs_stride
        ]
        self._cache_chunk(
            cache_observations,
            self._pending_raw_action,
            conditioned_frames=self._pending_conditioned_frames,
        )
        self._pending_raw_action = None
        self._pending_conditioned_frames = 0
        self._expected_feedback_steps = 0
        return [observations[-1]], states[-1]

    def infer(self, inputs: dict[str, Any]) -> dict[str, np.ndarray]:
        observations, states = self._extract_history(inputs)
        prompt = _task_prompt(inputs.get("task_goal"))
        is_first_step = bool(inputs.get("is_first_step", False))

        if not self._episode_started:
            if not is_first_step:
                raise RuntimeError(
                    "First RoboMME request after reset must set is_first_step=True"
                )
            (
                current_observations,
                current_state,
                initial_response,
            ) = self._initialize_episode(prompt, observations, states)
        else:
            if is_first_step:
                raise RuntimeError(
                    "Received another is_first_step=True without resetting the policy"
                )
            if prompt != self._prompt:
                raise ValueError(
                    f"task_goal changed within one episode: {self._prompt!r} -> "
                    f"{prompt!r}"
                )
            current_observations, current_state = self._cache_previous_execution(
                observations, states
            )
            initial_response = None

        response = initial_response
        if response is None:
            response = self._model.infer(
                {"obs": current_observations, "prompt": self._prompt}
            )
        plan, raw_action, conditioned = self._converter.convert(
            response, current_state=current_state
        )
        self._pending_raw_action = raw_action
        self._pending_conditioned_frames = conditioned
        self._expected_feedback_steps = plan.shape[0]

        expected_conditioned = 0 if self._cache_started else 1
        if conditioned != expected_conditioned:
            raise RuntimeError(
                "LingBot conditioned-frame state is inconsistent with its cache: "
                f"expected {expected_conditioned}, got {conditioned}"
            )
        return {"actions": plan}


LingbotVaPolicy = LingbotVAPolicy
