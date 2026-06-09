"""WebSocket plumbing for the LicensePlate service.

Encapsulates everything WebSocket-related:
  * Local ``websockets`` server that accepts dashboard clients to broadcast to.
  * An optional outbound ``dashboard_ws_url`` connection that mirrors payloads.
  * A bounded send queue + background sender task that drains payloads to
    both destinations with timeouts and reconnection.
"""

import asyncio
import logging
from typing import Any, Optional

import msgpack
import websockets

logger = logging.getLogger("LicensePlateServer")


class WebSocketManager:
    def __init__(
        self,
        dashboard_ws_url: Optional[str] = None,
        queue_maxsize: int = 8,
        dashboard_send_timeout: float = 2.0,
        max_message_size: int = 20 * 1024 * 1024,
    ):
        self.dashboard_ws_url = dashboard_ws_url
        self.dashboard_send_timeout = dashboard_send_timeout
        self.max_message_size = max_message_size
        self._queue_maxsize = queue_maxsize

        self.connected: set = set()
        self._packer = msgpack.Packer(use_bin_type=True)
        self._dashboard_ws = None
        self._send_queue: Optional[asyncio.Queue] = None
        self._sender_task: Optional[asyncio.Task] = None
        self._server = None
        self._stop_event: Optional[asyncio.Event] = None
        self._dropped_messages = 0

    # ── lifecycle ────────────────────────────────────────────────────────────
    async def start(self, host: str, port: int, stop_event: asyncio.Event) -> None:
        self._stop_event = stop_event
        self._dropped_messages = 0
        self._send_queue = asyncio.Queue(maxsize=self._queue_maxsize)
        await self._connect_dashboard()
        logger.info(f"📡 LicensePlate WS listening on ws://{host}:{port}")
        self._server = await websockets.serve(
            self._handler, host, port, max_size=self.max_message_size
        )
        self._sender_task = asyncio.create_task(self._sender_loop())

    async def stop(self) -> None:
        if self._sender_task is not None:
            self._sender_task.cancel()
            try:
                await self._sender_task
            except asyncio.CancelledError:
                pass
            self._sender_task = None
        if self._server is not None:
            self._server.close()
            await self._server.wait_closed()
            self._server = None
        if self._dashboard_ws is not None and not self._ws_is_closed(self._dashboard_ws):
            try:
                await self._dashboard_ws.close()
            except Exception:
                pass
        self._dashboard_ws = None

    # ── public send API ──────────────────────────────────────────────────────
    def pack(self, payload: Any) -> Optional[bytes]:
        try:
            return self._packer.pack(payload)
        except Exception as e:
            logger.error(f"Failed to pack payload: {e}")
            return None

    def enqueue(self, packed: bytes) -> None:
        """Push a payload onto the send queue. Must run on the event loop thread.

        If the queue is full, the oldest payload is dropped to make room.
        """
        if self._send_queue is None:
            return
        try:
            self._send_queue.put_nowait(packed)
            return
        except asyncio.QueueFull:
            pass
        try:
            self._send_queue.get_nowait()
            self._dropped_messages += 1
        except asyncio.QueueEmpty:
            pass
        try:
            self._send_queue.put_nowait(packed)
        except asyncio.QueueFull:
            self._dropped_messages += 1

    # ── stats ────────────────────────────────────────────────────────────────
    @property
    def dropped_messages(self) -> int:
        return self._dropped_messages

    @property
    def queue_depth(self) -> int:
        return self._send_queue.qsize() if self._send_queue is not None else 0

    # ── internals ────────────────────────────────────────────────────────────
    @staticmethod
    def _ws_is_closed(ws) -> bool:
        closed = getattr(ws, "closed", None)
        if isinstance(closed, bool):
            return closed
        code = getattr(ws, "close_code", None)
        return code is not None

    async def _connect_dashboard(self) -> None:
        if not self.dashboard_ws_url:
            return
        if self._dashboard_ws is not None and not self._ws_is_closed(self._dashboard_ws):
            return
        try:
            self._dashboard_ws = await websockets.connect(self.dashboard_ws_url)
        except Exception as e:
            logger.error(f"[LicensePlate] dashboard connect failed: {e!r}")
            self._dashboard_ws = None

    async def _forward_to_dashboard(self, packed: bytes) -> None:
        if not self.dashboard_ws_url:
            return
        try:
            try:
                await self._dashboard_ws.send(packed)
                logger.info(f"Successfully sent to dashboard {self.dashboard_ws_url}")
            except Exception:
                await self._connect_dashboard()
                logger.info(f"Reconnect to dashboard {self.dashboard_ws_url}")
        except Exception as e:
            logger.error(f"Dashboard send failed: {e}")
            try:
                await self._dashboard_ws.close()
            except Exception:
                pass
            self._dashboard_ws = None

    async def _broadcast(self, packed: bytes) -> None:
        to_remove = []
        for ws in list(self.connected):
            if self._ws_is_closed(ws):
                to_remove.append(ws)
                continue
            try:
                await ws.send(packed)
            except Exception as e:
                logger.error(f"Broadcast failed to client: {e}")
                to_remove.append(ws)
        for ws in to_remove:
            self.connected.discard(ws)

    async def _handler(self, ws) -> None:
        self.connected.add(ws)
        try:
            async for _ in ws:
                pass
        except Exception as e:
            logger.error(f"Handler error: {e}")
        finally:
            self.connected.discard(ws)

    async def _sender_loop(self) -> None:
        logger.info("Sender loop started")
        assert self._send_queue is not None
        assert self._stop_event is not None
        while not self._stop_event.is_set():
            try:
                packed = await asyncio.wait_for(self._send_queue.get(), timeout=0.5)
            except asyncio.TimeoutError:
                continue
            except Exception as e:
                logger.error(f"Sender loop dequeue error: {e}")
                continue
            if self.dashboard_ws_url:
                try:
                    await asyncio.wait_for(
                        self._forward_to_dashboard(packed),
                        timeout=self.dashboard_send_timeout,
                    )
                except asyncio.TimeoutError:
                    logger.warning(
                        f"Dashboard send timed out after {self.dashboard_send_timeout}s — reconnecting"
                    )
                    try:
                        if self._dashboard_ws is not None:
                            await self._dashboard_ws.close()
                    except Exception:
                        pass
                    self._dashboard_ws = None
                except Exception as e:
                    logger.error(f"Sender loop dashboard error: {e}")
            try:
                await asyncio.wait_for(
                    self._broadcast(packed),
                    timeout=self.dashboard_send_timeout,
                )
            except asyncio.TimeoutError:
                logger.warning("Local broadcast timed out — dropping")
            except Exception as e:
                logger.error(f"Sender loop broadcast error: {e}")
        logger.info(
            f"Sender loop stopped (dropped {self._dropped_messages} messages while running)"
        )
