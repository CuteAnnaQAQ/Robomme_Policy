"""RoboMME-side WebSocket adapter for LingBot-VA."""

from __future__ import annotations

from typing import Any

from openpi_client.websocket_client_policy import WebsocketClientPolicy


class LingBotWebsocketClientPolicy(WebsocketClientPolicy):
    """Keep LingBot-specific control messages out of shared policy clients."""

    def reset_with_prompt(self, prompt: str) -> dict[str, Any]:
        """Reset LingBot's streaming state and install the episode prompt."""
        return self.infer({"reset": True, "prompt": prompt})

    def close(self) -> None:
        self._ws.close()
