"""RoboMME 侧的 LingBot-VA WebSocket 适配器。"""
#请求server,调用转换器
from __future__ import annotations

from typing import Any

from openpi_client.websocket_client_policy import WebsocketClientPolicy

from lingbot_action_converter import (
    ActionRepresentation,
    LingBotRoboMMEActionConverter,
)


class LingBotWebsocketClientPolicy(WebsocketClientPolicy):
    """隔离 LingBot 专用控制消息，避免修改通用 policy client。"""

    def __init__(
        self,
        host: str = "0.0.0.0",
        port: int | None = None,
        api_key: str | None = None,
        *,
        action_representation: ActionRepresentation = "absolute_joint",
    ) -> None:
        super().__init__(host, port, api_key)
        self._action_converter = LingBotRoboMMEActionConverter(
            action_representation=action_representation
        )

    def reset_with_prompt(self, prompt: str) -> dict[str, Any]:
        """重置 LingBot 流式状态，并设置当前 episode 的 prompt。"""
        return self.infer({"reset": True, "prompt": prompt})

    def infer_action_plan(
        self,
        observation: dict[str, Any],
        *,
        current_state: Any = None,
    ) -> tuple[Any, dict[str, Any]]:
        """推理一个 LingBot chunk，并转换为 RoboMME 绝对 8D action 序列。"""
        response = self.infer(observation)
        action_plan = self._action_converter.convert(
            response, current_state=current_state
        )
        return action_plan, response

    def close(self) -> None:
        self._ws.close()
