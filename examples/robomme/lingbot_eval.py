<<<<<<< HEAD
"""LingBot-VA 与 RoboMME 的单 episode 连通性冒烟测试。

该脚本只执行少量预测 action，用来检查通信和 action 契约，不评估任务成功率或
策略质量。
组织观测、传入当前 state、将 (N,8) action 送给 RoboMME
=======
"""One-episode LingBot-VA <-> RoboMME connectivity smoke test.

This intentionally executes only a small number of predicted actions. It tests
the transport and action contract, not task success or policy quality.
>>>>>>> d84eb0a9013680629ff83b6c5c04f45848d81143
"""

from __future__ import annotations

import dataclasses
from pathlib import Path
<<<<<<< HEAD
from typing import Any, Literal
=======
from typing import Any
>>>>>>> d84eb0a9013680629ff83b6c5c04f45848d81143

import numpy as np


<<<<<<< HEAD
FRONT_CAMERA_KEY = "image"
WRIST_CAMERA_KEY = "wrist_image"
=======
FRONT_CAMERA_KEY = "observation.images.front_rgb"
WRIST_CAMERA_KEY = "observation.images.wrist_rgb"
>>>>>>> d84eb0a9013680629ff83b6c5c04f45848d81143
ACTION_DIM = 8
FRAME_CHUNK_SIZE = 4
ACTION_PER_FRAME = 4
CONDITIONED_ACTION_FRAMES = 1


@dataclasses.dataclass
class Args:
<<<<<<< HEAD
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
=======
    host: str = "127.0.0.1" #lingbot va server地址
    port: int = 29536 #websocket端口
    episode_id: int = 0 #MoveCube 测试集episode编号ID
    num_env_steps: int = 1 #
    max_steps: int = 10
    save_dir: str = "runs/lingbot_smoke"
>>>>>>> d84eb0a9013680629ff83b6c5c04f45848d81143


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


<<<<<<< HEAD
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
=======
def _extract_action_plan(response: dict[str, Any]) -> np.ndarray:
    if "action" not in response:
        raise RuntimeError(f"LingBot response has no 'action': {response.keys()}")

    action = np.asarray(response["action"], dtype=np.float32)
    expected_shape = (ACTION_DIM, FRAME_CHUNK_SIZE, ACTION_PER_FRAME)
    if action.shape != expected_shape:
        raise ValueError(
            f"Expected LingBot action shape {expected_shape}, got {action.shape}"
        )
    if not np.isfinite(action).all():
        raise ValueError("LingBot action contains NaN or Inf")

    if CONDITIONED_ACTION_FRAMES >= action.shape[1]:
        raise ValueError(
            f"Invalid conditioned action frames={CONDITIONED_ACTION_FRAMES} for "
            f"action shape {action.shape}"
        )

    # Server output is (action_channel, latent_frame, action_substep).
    # The first frame of the first chunk is a forced condition, not a policy
    # prediction, so execute only the remaining frames in temporal order.
    executable = action[:, CONDITIONED_ACTION_FRAMES:, :]
    return np.ascontiguousarray(
        executable.transpose(1, 2, 0).reshape(-1, action.shape[0])
    )


def run_smoke_test(args: Args) -> dict[str, Any]:
>>>>>>> d84eb0a9013680629ff83b6c5c04f45848d81143
    if args.episode_id < 0:
        raise ValueError("episode_id must be non-negative")
    if args.num_env_steps < 1:
        raise ValueError("num_env_steps must be at least 1")

<<<<<<< HEAD
    # 使用局部导入，使纯 shape/校验逻辑无需模拟器或 WebSocket server 即可测试。
=======
    # Local imports keep the pure shape/validation helpers independently
    # testable without a simulator or WebSocket server.
>>>>>>> d84eb0a9013680629ff83b6c5c04f45848d81143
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

<<<<<<< HEAD
        client = LingBotWebsocketClientPolicy(
            args.host,
            args.port,
            action_representation=args.action_representation,
        )
=======
        client = LingBotWebsocketClientPolicy(args.host, args.port)
>>>>>>> d84eb0a9013680629ff83b6c5c04f45848d81143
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
<<<<<<< HEAD
        action_plan, response = client.infer_action_plan(
            request,
            current_state=robot_state,
        )
=======
        response = client.infer(request)
>>>>>>> d84eb0a9013680629ff83b6c5c04f45848d81143
        print(
            "[PASS 2/4] images transferred: "
            f"front={front.shape}/{front.dtype}, "
            f"wrist={wrist.shape}/{wrist.dtype}"
        )

<<<<<<< HEAD
=======
        action_plan = _extract_action_plan(response)
>>>>>>> d84eb0a9013680629ff83b6c5c04f45848d81143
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

<<<<<<< HEAD
    run_eval(tyro.cli(Args))
=======
    run_smoke_test(tyro.cli(Args))
>>>>>>> d84eb0a9013680629ff83b6c5c04f45848d81143
