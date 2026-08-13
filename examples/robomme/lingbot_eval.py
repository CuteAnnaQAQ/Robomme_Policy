"""LingBot-VA 与 RoboMME 的单 episode 连通性冒烟测试。

该脚本只执行少量预测 action，用来检查通信和 action 契约，不评估任务成功率或
策略质量。
组织观测、传入当前 state、将 (N,8) action 送给 RoboMME
"""

from __future__ import annotations

import dataclasses
from pathlib import Path
from typing import Any, Literal

import numpy as np


FRONT_CAMERA_KEY = "image"
WRIST_CAMERA_KEY = "wrist_image"
ACTION_DIM = 8
FRAME_CHUNK_SIZE = 4
ACTION_PER_FRAME = 4
CONDITIONED_ACTION_FRAMES = 1


@dataclasses.dataclass
class Args:
    host: str = "127.0.0.1"  # LingBot-VA server 地址
    port: int = 29536  # WebSocket 端口
    episode_id: int = 0  # MoveCube 测试集 episode 编号
    num_env_steps: int = 1  # 本次冒烟测试实际执行的 action 数量
    max_steps: int = 10  # RoboMME 环境允许的最大步数
    save_dir: str = "runs/lingbot_smoke"  # 评测产物保存目录
    # LingBot checkpoint 使用的 action 表示方式，必须与 server 配置一致。
    action_representation: Literal["absolute_joint", "joint_delta"] = (
        "absolute_joint"
    )


def _as_rgb_uint8(image: np.ndarray, name: str) -> np.ndarray:
    image = np.asarray(image)
    if image.ndim != 3 or image.shape[-1] != 3:
        raise ValueError(f"{name} must be HWC RGB, got shape {image.shape}")
    if not np.isfinite(image).all():
        raise ValueError(f"{name} contains NaN or Inf")

    if image.dtype != np.uint8:
        image = image.astype(np.float32)
        if image.size and image.min() >= 0.0 and image.max() <= 1.0:
            image = image * 255.0
        image = np.clip(np.rint(image), 0, 255).astype(np.uint8)
    return np.ascontiguousarray(image)


def _extract_action_plan(
    response: dict[str, Any],
    current_state: np.ndarray | None = None,
    action_representation: Literal["absolute_joint", "joint_delta"] = (
        "absolute_joint"
    ),
) -> np.ndarray:
    """生产 action 转换器的纯函数兼容封装。"""
    from lingbot_action_converter import LingBotRoboMMEActionConverter

    converter = LingBotRoboMMEActionConverter(
        action_representation=action_representation,
        action_dim=ACTION_DIM,
        frame_chunk_size=FRAME_CHUNK_SIZE,
        action_per_frame=ACTION_PER_FRAME,
        default_conditioned_action_frames=CONDITIONED_ACTION_FRAMES,
    )
    return converter.convert(response, current_state=current_state)


def run_eval(args: Args) -> dict[str, Any]:
    if args.episode_id < 0:
        raise ValueError("episode_id must be non-negative")
    if args.num_env_steps < 1:
        raise ValueError("num_env_steps must be at least 1")

    # 使用局部导入，使纯 shape/校验逻辑无需模拟器或 WebSocket server 即可测试。
    from env_runner import EnvRunner
    from lingbot_websocket_client import LingBotWebsocketClientPolicy

    save_dir = Path(args.save_dir)
    save_dir.mkdir(parents=True, exist_ok=True)

    env_runner = EnvRunner(
        env_id="MoveCube",
        video_save_dir=str(save_dir),
        max_steps=max(args.max_steps, args.num_env_steps),
    )
    client = None
    executed_steps = 0
    last_status = "unknown"

    try:
        env_runner.make_env(args.episode_id)
        initial = env_runner.get_init_obs()
        prompt = initial["task_goal"]
        front = _as_rgb_uint8(initial["images"][-1], "front image")
        wrist = _as_rgb_uint8(initial["wrist_images"][-1], "wrist image")
        robot_state = np.asarray(initial["states"][-1], dtype=np.float32)
        if robot_state.shape != (8,) or not np.isfinite(robot_state).all():
            raise ValueError(
                f"Expected finite RoboMME state shape (8,), got {robot_state.shape}"
            )

        client = LingBotWebsocketClientPolicy(
            args.host,
            args.port,
            action_representation=args.action_representation,
        )
        reset_response = client.reset_with_prompt(prompt)
        if not isinstance(reset_response, dict):
            raise RuntimeError(
                "LingBot reset returned an invalid response: "
                f"{type(reset_response).__name__}"
            )
        print(f"[PASS 1/4] reset with prompt accepted: {prompt!r}")

        request = {
            "obs": [{
                FRONT_CAMERA_KEY: front,
                WRIST_CAMERA_KEY: wrist,
            }],
            "prompt": prompt,
        }
        action_plan, response = client.infer_action_plan(
            request,
            current_state=robot_state,
        )
        print(
            "[PASS 2/4] images transferred: "
            f"front={front.shape}/{front.dtype}, "
            f"wrist={wrist.shape}/{wrist.dtype}"
        )

        print(
            "[PASS 3/4] finite LingBot action received: "
            f"chunk={np.asarray(response['action']).shape}, "
            f"executable={action_plan.shape}"
        )
        if args.num_env_steps > len(action_plan):
            raise ValueError(
                f"Requested {args.num_env_steps} env steps, but one LingBot chunk "
                f"contains only {len(action_plan)} executable actions"
            )

        for action in action_plan[:args.num_env_steps]:
            obs, stop, last_status = env_runner.step(action)
            if last_status == "error" or any(item is None for item in obs):
                raise RuntimeError(
                    f"RoboMME env.step() rejected the LingBot action: {action}"
                )
            executed_steps += 1
            if stop:
                break

        if executed_steps == 0:
            raise RuntimeError("No LingBot action reached RoboMME env.step()")
        print(
            "[PASS 4/4] RoboMME env.step() accepted "
            f"{executed_steps} LingBot action(s); task status={last_status!r}"
        )
        print("SMOKE TEST PASSED (task success is intentionally not evaluated)")
        return {
            "task": "MoveCube",
            "episode_id": args.episode_id,
            "executed_steps": executed_steps,
            "task_status": last_status,
        }
    finally:
        if client is not None:
            client.close()
        env_runner.close_env()


if __name__ == "__main__":
    import tyro

    run_eval(tyro.cli(Args))
