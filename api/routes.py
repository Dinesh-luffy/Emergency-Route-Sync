"""
routes.py — REST API Endpoints

Provides HTTP endpoints for:
- Vehicle status and positions
- Event history
- Simulation control (start/stop/inject events)
- Profile management
- Trust score queries
"""

import time
from fastapi import APIRouter, HTTPException
from pydantic import BaseModel, Field
from typing import Optional, List

router = APIRouter()

# ─── Request/Response Models ───────────────────────────────────────────

class VehicleStatus(BaseModel):
    vehicle_id: str
    lat: float
    lon: float
    speed_kmh: float
    heading_deg: float
    state: str
    trust_score: Optional[float] = None

class EventResponse(BaseModel):
    event_type: str
    timestamp: float
    vehicle_id: Optional[str] = None
    details: dict = {}

class ScenarioAction(BaseModel):
    action: str = Field(..., description="start, stop, reset, inject_crash, inject_sos, inject_spoof")
    vehicle_id: Optional[str] = None
    params: dict = {}

class ProfileCreateRequest(BaseModel):
    vehicle_id: str
    owner_name: str
    contact_phone: Optional[str] = None
    medical_conditions: List[str] = []
    blood_type: Optional[str] = None

class TrustScoreResponse(BaseModel):
    vehicle_id: str
    trust_score: float
    level: str
    factors: dict = {}


# ─── Shared State (set by server.py at startup) ───────────────────────

_scenario_runner = None
_profile_store = None
_trust_tracker = None
_ws_manager = None


def set_dependencies(scenario_runner=None, profile_store=None, 
                     trust_tracker=None, ws_manager=None):
    """Called by server.py to inject dependencies."""
    global _scenario_runner, _profile_store, _trust_tracker, _ws_manager
    _scenario_runner = scenario_runner
    _profile_store = profile_store
    _trust_tracker = trust_tracker
    _ws_manager = ws_manager


# ─── Health & Status ──────────────────────────────────────────────────

@router.get("/health")
async def health_check():
    """Health check endpoint."""
    return {
        "status": "healthy",
        "timestamp": time.time(),
        "simulation_running": _scenario_runner.is_running if _scenario_runner else False,
        "ws_clients": _ws_manager.get_connection_count() if _ws_manager else 0
    }


# ─── Vehicle Endpoints ────────────────────────────────────────────────

@router.get("/vehicles", response_model=List[VehicleStatus])
async def get_vehicles():
    """Get current status of all vehicles in the simulation."""
    if not _scenario_runner:
        raise HTTPException(503, "Simulation not initialized")
    
    vehicles = _scenario_runner.get_vehicle_states()
    return [VehicleStatus(**v) for v in vehicles]


@router.get("/vehicles/{vehicle_id}")
async def get_vehicle(vehicle_id: str):
    """Get detailed status of a specific vehicle."""
    if not _scenario_runner:
        raise HTTPException(503, "Simulation not initialized")
    
    vehicles = _scenario_runner.get_vehicle_states()
    for v in vehicles:
        if v.get("vehicle_id") == vehicle_id:
            # Add trust score if available
            if _trust_tracker:
                v["trust_details"] = _trust_tracker.compute_trust_score(vehicle_id)
            return v
    
    raise HTTPException(404, f"Vehicle '{vehicle_id}' not found")


# ─── Event Endpoints ──────────────────────────────────────────────────

@router.get("/events")
async def get_events(last_n: int = 50):
    """Get recent simulation events."""
    if not _ws_manager:
        return {"events": []}
    
    events = _ws_manager.get_buffered_events(last_n=last_n)
    return {"events": events, "count": len(events)}


@router.get("/events/summary")
async def get_event_summary():
    """Get a summary of events by type."""
    if not _ws_manager:
        return {"summary": {}}
    
    events = _ws_manager.get_buffered_events(last_n=500)
    summary = {}
    for e in events:
        etype = e.get("event_type", "unknown")
        summary[etype] = summary.get(etype, 0) + 1
    
    return {"summary": summary, "total_events": len(events)}


# ─── Simulation Control ──────────────────────────────────────────────

@router.post("/scenario/control")
async def control_scenario(action: ScenarioAction):
    """
    Control the simulation scenario.
    
    Actions:
    - start: Begin the demo scenario
    - stop: Stop the simulation
    - reset: Reset to initial state
    - inject_crash: Inject a crash event on a vehicle
    - inject_sos: Inject an SOS event on a vehicle
    - inject_spoof: Inject a spoofing attack on a vehicle
    """
    if not _scenario_runner:
        raise HTTPException(503, "Simulation not initialized")
    
    try:
        if action.action == "start":
            _scenario_runner.start()
            return {"status": "started", "message": "Scenario started"}
        
        elif action.action == "stop":
            _scenario_runner.stop()
            return {"status": "stopped", "message": "Scenario stopped"}
        
        elif action.action == "reset":
            _scenario_runner.reset()
            return {"status": "reset", "message": "Scenario reset to initial state"}
        
        elif action.action == "inject_crash":
            vid = action.vehicle_id
            if not vid:
                raise HTTPException(400, "vehicle_id required for inject_crash")
            _scenario_runner.inject_event("crash", vid)
            return {"status": "injected", "event": "crash", "vehicle_id": vid}
        
        elif action.action == "inject_sos":
            vid = action.vehicle_id
            if not vid:
                raise HTTPException(400, "vehicle_id required for inject_sos")
            _scenario_runner.inject_event("sos", vid, **action.params)
            return {"status": "injected", "event": "sos", "vehicle_id": vid}
        
        elif action.action == "inject_spoof":
            vid = action.vehicle_id
            if not vid:
                raise HTTPException(400, "vehicle_id required for inject_spoof")
            _scenario_runner.inject_event("spoof", vid)
            return {"status": "injected", "event": "spoof", "vehicle_id": vid}
        
        else:
            raise HTTPException(400, f"Unknown action: {action.action}")
    
    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(500, f"Error executing action: {str(e)}")


@router.get("/scenario/status")
async def get_scenario_status():
    """Get current scenario status."""
    if not _scenario_runner:
        return {"status": "not_initialized"}
    
    return {
        "status": "running" if _scenario_runner.is_running else "stopped",
        "current_time": _scenario_runner.current_time if hasattr(_scenario_runner, 'current_time') else 0,
        "events_generated": len(_ws_manager.event_buffer) if _ws_manager else 0,
    }


# ─── Arbitration Endpoints ────────────────────────────────────────────

@router.get("/arbitration/decisions")
async def get_arbitration_decisions():
    """Get recent arbitration decisions."""
    if not _ws_manager:
        return {"decisions": []}
    
    events = _ws_manager.get_buffered_events(last_n=200)
    decisions = [e for e in events if e.get("event_type") in ("arbitration_decision", "corridor_granted", "corridor_denied")]
    return {"decisions": decisions}


@router.get("/arbitration/active-corridors")
async def get_active_corridors():
    """Get currently active emergency corridors."""
    if not _scenario_runner:
        return {"corridors": []}
    
    corridors = _scenario_runner.get_active_corridors() if hasattr(_scenario_runner, 'get_active_corridors') else []
    return {"corridors": corridors}


# ─── Profile & Trust Endpoints ────────────────────────────────────────

@router.post("/profiles")
async def create_profile(req: ProfileCreateRequest):
    """Register a new medical profile."""
    if not _profile_store:
        raise HTTPException(503, "Profile store not initialized")
    
    result = _profile_store.register_profile(
        vehicle_id=req.vehicle_id,
        owner_name=req.owner_name,
        contact_phone=req.contact_phone,
        medical_conditions=req.medical_conditions,
        blood_type=req.blood_type
    )
    return result


@router.get("/profiles/{vehicle_id}")
async def get_profile(vehicle_id: str):
    """Get a vehicle's medical profile."""
    if not _profile_store:
        raise HTTPException(503, "Profile store not initialized")
    
    profile = _profile_store.get_profile(vehicle_id)
    if not profile:
        raise HTTPException(404, f"No profile found for '{vehicle_id}'")
    return profile


@router.get("/trust/{vehicle_id}", response_model=TrustScoreResponse)
async def get_trust_score(vehicle_id: str):
    """Get the trust score for a vehicle."""
    if not _trust_tracker:
        raise HTTPException(503, "Trust tracker not initialized")
    
    result = _trust_tracker.compute_trust_score(vehicle_id)
    return TrustScoreResponse(
        vehicle_id=vehicle_id,
        trust_score=result["trust_score"],
        level=result["level"],
        factors=result["factors"]
    )


# ─── Signal / Traffic Light Endpoints ─────────────────────────────────

@router.get("/signals")
async def get_signal_states():
    """Get current traffic signal states."""
    if not _scenario_runner:
        return {"signals": {}}
    
    signals = _scenario_runner.get_signal_states() if hasattr(_scenario_runner, 'get_signal_states') else {}
    return {"signals": signals}
