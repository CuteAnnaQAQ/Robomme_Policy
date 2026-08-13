"""连接下游 LingBot-VA 推理服务的 WebSocket 客户端。"""

from __future__ import annotations

import logging
import time
from typing import Any

from . import msgpack_numpy


class LingBotWebsocketClient:
    def __init__(
        self,
        host: str = "127.0.0.1",
        port: int = 29536,
        *,
        api_key: str | None = None,
        connect_timeout: float = 60.0,
        retry_interval: float = 5.0,
    ) -> None:
        if connect_timeout <= 0 or retry_interval <= 0:
            raise ValueError("connect_timeout and retry_interval must be positive")
        self._uri = f"ws://{host}:{port}"
        self._api_key = api_key
        self._connect_timeout = connect_timeout
        self._retry_interval = retry_interval
        self._packer = msgpack_numpy.Packer()
        self._ws, self._metadata = self._wait_for_server()

    def _wait_for_server(self):
        import websockets.sync.client

        deadline = time.monotonic() + self._connect_timeout
        last_error: Exception | None = None
        while time.monotonic() < deadline:
            try:
                headers = (
                    {"Authorization": f"Api-Key {self._api_key}"}
                    if self._api_key
                    else None
                )
                connection = websockets.sync.client.connect(
                    self._uri,
                    compression=None,
                    max_size=None,
                    additional_headers=headers,
                    ping_interval=None,
                    open_timeout=min(60.0, self._connect_timeout),
                    close_timeout=10,
                )
                metadata = msgpack_numpy.unpackb(connection.recv())
                return connection, metadata
            except (OSError, TimeoutError) as error:
                last_error = error
                logging.info("Waiting for LingBot server at %s: %s", self._uri, error)
                time.sleep(
                    min(self._retry_interval, max(0.0, deadline - time.monotonic()))
                )
        raise ConnectionError(
            f"Timed out waiting for LingBot server at {self._uri}"
        ) from last_error

    def get_server_metadata(self) -> dict[str, Any]:
        return self._metadata

    def infer(self, observation: dict[str, Any]) -> dict[str, Any]:
        self._ws.send(self._packer.pack(observation))
        response = self._ws.recv()
        if isinstance(response, str):
            raise RuntimeError(f"Error in LingBot inference server:\n{response}")
        unpacked = msgpack_numpy.unpackb(response)
        if not isinstance(unpacked, dict):
            raise RuntimeError(
                "LingBot server returned an invalid response: "
                f"{type(unpacked).__name__}"
            )
        return unpacked

    def close(self) -> None:
        self._ws.close()
