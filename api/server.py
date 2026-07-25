"""
server.py — FastAPI Application Server

Main entry point for the Emergency Route Sync backend.
Runs the simulation in a background thread and bridges events
to the React dashboard via WebSocket.

Usage:
    python -m api.server
    # or
    uvicorn api.server:app --host 0.0.0.0 --port 8000 --reload
"""

import os
import sys
import json
import time
import asyncio
import threading
from contextlib import asynccontextmanager

from fastapi import FastAPI, WebSocket, WebSocketDisconnect
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles

# Add project root to path
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from api.ws_handler import ConnectionManager
from api.routes import router as api_router, set_dependencies
from registration.profile_store import ProfileStore
from registration.trust_score import TrustScoreTracker


# ─── Global State ─────────────────────────────────────────────────────

ws_manager = ConnectionManager(buffer_size=500)
profile_store = ProfileStore()
trust_tracker = TrustScoreTracker(profile_store=profile_store)
scenario_runner = None  # Initialized after import check


def _init_scenario_runner():
    """Initialize the scenario runner. Handles import gracefully."""
    global scenario_runner
    try:
        from simulation.scenario_runner import ScenarioRunner
        scenario_runner = ScenarioRunner()
        print("[Server] Scenario runner initialized successfully")
    except ImportError as e:
        print(f"[Server] Warning: Could not import simulation module: {e}")
        print("[Server] Running in API-only mode (no simulation)")
        scenario_runner = _create_mock_scenario_runner()
    except Exception as e:
        print(f"[Server] Warning: Scenario runner init failed: {e}")
        scenario_runner = _create_mock_scenario_runner()


def _create_mock_scenario_runner():
    """Create a mock scenario runner for API-only mode."""
    class MockScenarioRunner:
        is_running = False
        current_time = 0
        _events = []

        def start(self):
            self.is_running = True
            print("[MockScenario] Started (mock mode)")

        def stop(self):
            self.is_running = False
            print("[MockScenario] Stopped (mock mode)")

        def reset(self):
            self.is_running = False
            self.current_time = 0
            self._events = []
            print("[MockScenario] Reset (mock mode)")

        def inject_event(self, event_type, vehicle_id, **kwargs):
            event = {
                "event_type": f"injected_{event_type}",
                "timestamp": time.time(),
                "vehicle_id": vehicle_id,
                "details": kwargs,
                "source": "mock"
            }
            self._events.append(event)
            return event

        def get_vehicle_states(self):
            # Return demo vehicles for UI development
            return [
                {"vehicle_id": "VEH-A", "lat": 17.4250, "lon": 78.5000, "speed_kmh": 45.0,
                 "heading_deg": 180, "state": "NORMAL"},
                {"vehicle_id": "VEH-B", "lat": 17.4300, "lon": 78.5050, "speed_kmh": 65.0,
                 "heading_deg": 220, "state": "NORMAL"},
                {"vehicle_id": "VEH-C", "lat": 17.4200, "lon": 78.4950, "speed_kmh": 30.0,
                 "heading_deg": 45, "state": "NORMAL"},
                {"vehicle_id": "VEH-D", "lat": 17.4280, "lon": 78.4980, "speed_kmh": 55.0,
                 "heading_deg": 0, "state": "NORMAL"},
                {"vehicle_id": "AMB-1", "lat": 17.4350, "lon": 78.5020, "speed_kmh": 80.0,
                 "heading_deg": 190, "state": "AMBULANCE"},
            ]

        def get_signal_states(self):
            return {
                "NS": "green",
                "EW": "red",
                "mode": "normal"
            }

        def get_active_corridors(self):
            return []

    return MockScenarioRunner()


# ─── Simulation Event Bridge ──────────────────────────────────────────

async def simulation_event_loop():
    """
    Background task that polls the simulation's message bus
    and broadcasts events to WebSocket clients.
    """
    global scenario_runner
    if not scenario_runner or not hasattr(scenario_runner, 'message_bus'):
        return

    print("[Server] Starting simulation event bridge...")
    loop = asyncio.get_event_loop()
    while True:
        try:
            # Poll for new events from the simulation message bus
            # Use executor to avoid blocking the event loop on the bus lock
            if hasattr(scenario_runner, 'message_bus') and scenario_runner.message_bus:
                events = await loop.run_in_executor(
                    None, scenario_runner.message_bus.poll, "dashboard/events"
                )
                for event in events:
                    await ws_manager.broadcast(event)

                # Also broadcast vehicle positions periodically
                if scenario_runner.is_running:
                    states = await loop.run_in_executor(
                        None, scenario_runner.get_vehicle_states
                    )
                    await ws_manager.broadcast({
                        "event_type": "vehicle_positions",
                        "timestamp": time.time(),
                        "sim_time": scenario_runner.current_time,
                        "vehicles": states
                    })
        except Exception as e:
            print(f"[Server] Event bridge error: {e}")

        await asyncio.sleep(0.5)  # 2 Hz update rate


# ─── Seed Demo Profiles ──────────────────────────────────────────────

def _seed_demo_profiles():
    """Create demo profiles for the simulation vehicles."""
    demo_profiles = [
        {
            "vehicle_id": "VEH-A",
            "owner_name": "Rajesh Kumar",
            "contact_phone": "+91-9876543210",
            "medical_conditions": ["cardiac"],
            "blood_type": "B+"
        },
        {
            "vehicle_id": "VEH-B",
            "owner_name": "Priya Sharma",
            "contact_phone": "+91-9876543211",
            "medical_conditions": ["pregnancy", "high_risk_pregnancy"],
            "blood_type": "O+"
        },
        {
            "vehicle_id": "VEH-C",
            "owner_name": "Anonymous Troll",
            "contact_phone": "+91-9876543212",
            "medical_conditions": [],
            "blood_type": None
        },
        {
            "vehicle_id": "VEH-D",
            "owner_name": "Amit Patel",
            "contact_phone": "+91-9876543213",
            "medical_conditions": ["asthma"],
            "blood_type": "A+"
        },
    ]

    for p in demo_profiles:
        if not profile_store.has_active_registration(p["vehicle_id"]):
            profile_store.register_profile(**p)
    
    print(f"[Server] Seeded {len(demo_profiles)} demo profiles")


# ─── App Lifecycle ────────────────────────────────────────────────────

@asynccontextmanager
async def lifespan(app: FastAPI):
    """Application startup and shutdown."""
    # Startup
    print("=" * 60)
    print("  EMERGENCY ROUTE SYNC — Backend Server")
    print("  Tata InnoVent 2026")
    print("=" * 60)

    _init_scenario_runner()
    _seed_demo_profiles()

    # Inject dependencies into routes
    set_dependencies(
        scenario_runner=scenario_runner,
        profile_store=profile_store,
        trust_tracker=trust_tracker,
        ws_manager=ws_manager
    )

    # Start event bridge
    event_task = asyncio.create_task(simulation_event_loop())

    print("[Server] Backend ready at http://localhost:8000")
    print("[Server] WebSocket at ws://localhost:8000/ws")
    print("[Server] API docs at http://localhost:8000/docs")

    yield

    # Shutdown
    event_task.cancel()
    if scenario_runner and hasattr(scenario_runner, 'stop'):
        scenario_runner.stop()
    print("[Server] Shutting down...")


# ─── FastAPI App ──────────────────────────────────────────────────────

app = FastAPI(
    title="Emergency Route Sync API",
    description="Real-time V2X emergency corridor management system — Tata InnoVent 2026",
    version="1.0.0",
    lifespan=lifespan
)

# CORS — allow dashboard dev server
app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:5173", "http://localhost:3000", "http://127.0.0.1:5173", "*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Mount API routes
app.include_router(api_router, prefix="/api")


# ─── WebSocket Endpoint ──────────────────────────────────────────────

@app.websocket("/ws")
async def websocket_endpoint(websocket: WebSocket):
    """
    Main WebSocket endpoint for dashboard real-time updates.
    
    Clients connect here to receive:
    - Vehicle position updates
    - BSM verification events
    - Crash/SOS/Spoof detection events
    - Arbitration decisions
    - Signal state changes
    """
    await ws_manager.connect(websocket)
    try:
        while True:
            # Listen for client messages (e.g., commands from dashboard)
            data = await websocket.receive_text()
            try:
                msg = json.loads(data)
                msg_type = msg.get("type", "")
                
                if msg_type == "inject_crash":
                    vid = msg.get("vehicle_id", "VEH-A")
                    if scenario_runner:
                        scenario_runner.inject_event("crash", vid)
                    await ws_manager.broadcast({
                        "event_type": "user_injected_crash",
                        "timestamp": time.time(),
                        "vehicle_id": vid
                    })
                
                elif msg_type == "inject_sos":
                    vid = msg.get("vehicle_id", "VEH-B")
                    if scenario_runner:
                        scenario_runner.inject_event("sos", vid)
                    await ws_manager.broadcast({
                        "event_type": "user_injected_sos",
                        "timestamp": time.time(),
                        "vehicle_id": vid
                    })
                
                elif msg_type == "inject_spoof":
                    vid = msg.get("vehicle_id", "VEH-C")
                    if scenario_runner:
                        scenario_runner.inject_event("spoof", vid)
                    await ws_manager.broadcast({
                        "event_type": "user_injected_spoof",
                        "timestamp": time.time(),
                        "vehicle_id": vid
                    })
                
                elif msg_type == "start_scenario":
                    if scenario_runner:
                        scenario_runner.reset()
                        ws_manager.clear_buffer()
                        scenario_runner.start()
                    await ws_manager.broadcast({
                        "event_type": "scenario_started",
                        "timestamp": time.time()
                    })
                
                elif msg_type == "stop_scenario":
                    if scenario_runner:
                        scenario_runner.reset()
                        ws_manager.clear_buffer()
                    await ws_manager.broadcast({
                        "event_type": "scenario_stopped",
                        "timestamp": time.time()
                    })
                
                elif msg_type == "ping":
                    await websocket.send_text(json.dumps({
                        "type": "pong",
                        "timestamp": time.time()
                    }))

            except json.JSONDecodeError:
                pass  # Ignore malformed messages

    except WebSocketDisconnect:
        await ws_manager.disconnect(websocket)
    except Exception:
        await ws_manager.disconnect(websocket)


# ─── Root Endpoint ────────────────────────────────────────────────────

@app.get("/")
async def root():
    return {
        "project": "Emergency Route Sync",
        "competition": "Tata InnoVent 2026",
        "status": "operational",
        "api_docs": "/docs",
        "websocket": "/ws",
        "dashboard": "http://localhost:5173"
    }


# ─── Main ─────────────────────────────────────────────────────────────

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(
        "api.server:app",
        host="0.0.0.0",
        port=8000,
        reload=True,
        log_level="info"
    )
