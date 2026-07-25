"""
ws_handler.py — WebSocket Connection Manager

Manages WebSocket connections for real-time dashboard updates.
Bridges the simulation engine events to connected browser clients.
"""

import json
import asyncio
import time
from collections import deque
from typing import Set

from fastapi import WebSocket


class ConnectionManager:
    """
    Manages active WebSocket connections and broadcasts events.
    
    Features:
    - Multiple simultaneous dashboard clients
    - Event buffering (last N events for new clients)
    - Graceful disconnect handling
    - JSON serialization with fallback
    """

    def __init__(self, buffer_size=200):
        self.active_connections: Set[WebSocket] = set()
        self.event_buffer: deque = deque(maxlen=buffer_size)

    async def connect(self, websocket: WebSocket):
        """Accept a new WebSocket connection and send buffered events."""
        await websocket.accept()
        self.active_connections.add(websocket)
        
        # Send buffered events to catch up new clients
        try:
            for event in self.event_buffer:
                await websocket.send_text(event)
        except Exception:
            pass  # Client may disconnect during catchup
        
        print(f"[WS] Client connected. Total: {len(self.active_connections)}")

    async def disconnect(self, websocket: WebSocket):
        """Remove a disconnected WebSocket."""
        self.active_connections.discard(websocket)
        print(f"[WS] Client disconnected. Total: {len(self.active_connections)}")

    async def broadcast(self, event: dict):
        """
        Broadcast an event to all connected clients.
        
        Args:
            event: Dictionary that will be JSON-serialized and sent
        """
        # Ensure timestamp
        if 'server_time' not in event:
            event['server_time'] = time.time()

        try:
            message = json.dumps(event, default=str)
        except (TypeError, ValueError) as e:
            print(f"[WS] Serialization error: {e}")
            return

        # Buffer the event
        self.event_buffer.append(message)

        # Broadcast to all connected clients
        disconnected = set()
        for connection in list(self.active_connections):
            try:
                await connection.send_text(message)
            except Exception:
                disconnected.add(connection)

        # Clean up disconnected clients
        if disconnected:
            self.active_connections -= disconnected

    async def broadcast_batch(self, events: list):
        """Broadcast multiple events at once."""
        for event in events:
            await self.broadcast(event)

    def get_connection_count(self):
        """Return number of active connections."""
        return len(self.active_connections)

    def get_buffered_events(self, last_n=50):
        """Return the last N buffered events as dicts."""
        events = []
        for msg in list(self.event_buffer)[-last_n:]:
            try:
                events.append(json.loads(msg))
            except (json.JSONDecodeError, TypeError):
                pass
        return events

    def clear_buffer(self):
        """Clear the event buffer."""
        self.event_buffer.clear()
