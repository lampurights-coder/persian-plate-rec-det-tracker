from fastapi import WebSocket
import asyncio
from typing import List
from queue import Queue

# WebSocket connection manager for dashboard clients
class ConnectionManager:
    def __init__(self):
        self.active_connections: List[WebSocket] = []

    async def connect(self, websocket: WebSocket):
        await websocket.accept()
        self.active_connections.append(websocket)

    def disconnect(self, websocket: WebSocket):
        if websocket in self.active_connections:
            self.active_connections.remove(websocket)

    async def broadcast(self, message: str):
        if not self.active_connections:
            return
        disconnected = []
        for connection in self.active_connections:
            try:
                await connection.send_text(message)
            except Exception:
                disconnected.append(connection)
        for conn in disconnected:
            self.disconnect(conn)

# Background broadcaster task (pulls from sync queue and broadcasts)
async def dashboard_broadcaster(queue: Queue, mgr: ConnectionManager):
    while True:
        try:
            message = await asyncio.get_event_loop().run_in_executor(None, queue.get)
            await mgr.broadcast(message)
        except Exception as e:
            print(f"[ERROR] Dashboard broadcast error: {e}")
        finally:
            queue.task_done()