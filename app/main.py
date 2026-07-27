"""
Emergency Route Sync - FastAPI Main Application

Cloud backend for V2N emergency alert system.
"""
import asyncio
import logging
import time
from contextlib import asynccontextmanager
from typing import Optional

from fastapi import FastAPI, Depends, HTTPException, WebSocket, WebSocketDisconnect
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from pydantic import BaseModel

# Local imports
from app.core.config import settings
from app.db.database import init_db, close_db, get_db
from app.mqtt.client import init_mqtt, shutdown_mqtt, get_mqtt_client, TopicRouter
from app.services.trust_scorer import get_trust_scorer, TrustScorerInput
from app.services.arbitration_engine import get_arbitration_engine, EmergencyRequest, PriorityTier
from app.services.circuit_breaker import get_circuit_breaker, TelemetrySnapshot
from app.auth import require_ingest_permission, DeviceAuth
from api.routes import router as api_router, set_dependencies
from api.ws_handler import get_ws_manager

# Agents
from app.agents.corridor_dynamics import get_corridor_agent
from app.agents.telematics_audit import get_telematics_audit_agent
from app.agents.pothole_labeling import get_pothole_agent

# Configure logging
logging.basicConfig(
    level=getattr(logging, settings.LOG_LEVEL),
    format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
)
logger = logging.getLogger(__name__)

# Global instances
scenario_runner = None


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Application lifespan handler."""
    global scenario_runner

    logger.info("Starting Emergency Route Sync backend...")

    # Initialize database
    await init_db()
    logger.info("Database initialized")

    # Initialize MQTT
    mqtt_client = init_mqtt()
    if mqtt_client and mqtt_client.is_connected():
        logger.info("MQTT connected")
    else:
        logger.warning("MQTT not connected (will retry in background)")

    # Initialize WebSocket manager
    ws_manager = get_ws_manager()

    # Initialize core services
    trust_scorer = get_trust_scorer()
    arbitration_engine = get_arbitration_engine()
    circuit_breaker = get_circuit_breaker()

    # Initialize agents
    corridor_agent = get_corridor_agent()
    telematics_agent = get_telematics_audit_agent()
    pothole_agent = get_pothole_agent()

    # Set up callbacks
    def on_instant_broadcast(output):
        logger.info(f"INSTANT BROADCAST: {output.path.value} for device {output.details.get('device_id')}")
        mqtt = get_mqtt_client()
        if mqtt and mqtt.is_connected():
            device_id = output.details.get('device_id', 'unknown')
            mqtt.publish_broadcast_alert({
                "type": "EMERGENCY_ALERT",
                "path": output.path.value,
                "device_id": device_id,
                "score": output.final_score,
                "timestamp": output.timestamp,
            })

    def on_arbitration(output):
        logger.info(f"ARBITRATION REQUIRED: {output.path.value} for device {output.details.get('device_id')}")
        arb = get_arbitration_engine()
        device_id = output.details.get('device_id', 'unknown')
        req = EmergencyRequest(
            request_id=f"req_{device_id}_{int(time.time())}",
            vehicle_id=device_id,
            tier=PriorityTier.TIER_3_CIVILIAN_SOS,
            timestamp=output.timestamp,
            confidence=output.final_score,
            route=["intersection_main"],
            direction="N",
            eta=10.0,
        )
        req.is_sos_request = True
        arb.add_request(req)

    def on_suppression(output):
        logger.warning(f"SUPPRESSED: {output.suppression_reason} for device {output.details.get('device_id')}")
        cb = get_circuit_breaker()
        device_id = output.details.get('device_id')
        if device_id and output.suppression_reason and "trust" in output.suppression_reason.value.lower():
            cb.apply_anti_troll_penalty(device_id, None)

    def on_false_positive(device_id, event, status):
        logger.warning(f"FALSE POSITIVE: Device {device_id} - FP count: {status.get('false_positive_count_30d', 0)}")

    def on_device_degraded(device_id, status):
        logger.error(f"DEVICE DEGRADED: {device_id} - FP count: {status.get('false_positive_count_30d', 0)}")

    trust_scorer.on_instant_broadcast = on_instant_broadcast
    trust_scorer.on_arbitration = on_arbitration
    trust_scorer.on_suppression = on_suppression

    circuit_breaker.on_false_positive = on_false_positive
    circuit_breaker.on_device_degraded = on_device_degraded

    # Inject dependencies into API routes
    set_dependencies(
        scenario_runner=scenario_runner,
        profile_store=None,
        trust_tracker=None,
        ws_manager=ws_manager,
    )

    # Start agents
    await corridor_agent.start()
    await telematics_agent.start()
    await pothole_agent.start()

    # Start arbitration loop in background
    arbitration_task = asyncio.create_task(arbitration_loop(arbitration_engine, mqtt_client, ws_manager))

    logger.info("Emergency Route Sync backend started successfully")

    yield

    # Shutdown
    logger.info("Shutting down...")
    arbitration_task.cancel()
    try:
        await arbitration_task
    except asyncio.CancelledError:
        pass

    await corridor_agent.stop()
    await telematics_agent.stop()
    await pothole_agent.stop()

    shutdown_mqtt()
    await close_db()
    logger.info("Shutdown complete")


async def arbitration_loop(arbitration_engine, mqtt_client, ws_manager):
    """Background task running arbitration at regular intervals."""
    while True:
        try:
            await asyncio.sleep(1.0)  # 1 Hz arbitration
            result = arbitration_engine.step(dt=1.0)

            if result.granted:
                primary = result.granted[0]
                logger.info(f"ARBITRATION: Granted {primary.vehicle_id} ({primary.tier.name}) direction={primary.direction}")

                # Publish corridor grant
                if mqtt_client and mqtt_client.is_connected():
                    mqtt_client.grant_corridor(primary.vehicle_id, {
                        "direction": primary.direction,
                        "priority": primary.tier.value,
                        "confidence": primary.confidence,
                        "timestamp": time.time(),
                    })

                # Broadcast to WebSocket clients
                await ws_manager.broadcast({
                    "event_type": "corridor_granted",
                    "vehicle_id": primary.vehicle_id,
                    "tier": primary.tier.name,
                    "direction": primary.direction,
                    "confidence": primary.confidence,
                    "timestamp": time.time(),
                })

            if result.delayed:
                for req in result.delayed:
                    await ws_manager.broadcast({
                        "event_type": "corridor_delayed",
                        "vehicle_id": req.vehicle_id,
                        "tier": req.tier.name,
                        "wait_time": req.wait_time_seconds,
                        "timestamp": time.time(),
                    })

        except asyncio.CancelledError:
            break
        except Exception as e:
            logger.error(f"Arbitration loop error: {e}")
            await asyncio.sleep(5)


# Create FastAPI app
app = FastAPI(
    title="Emergency Route Sync",
    description="V2N Emergency Alert System for Indian Roads",
    version=settings.APP_VERSION,
    lifespan=lifespan,
)

# CORS
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Include API routes
app.include_router(api_router, prefix="/api/v1")


# Health check
@app.get("/health")
async def health_check():
    mqtt = get_mqtt_client()
    return {
        "status": "healthy",
        "timestamp": time.time(),
        "version": settings.APP_VERSION,
        "mqtt_connected": mqtt.is_connected() if mqtt else False,
        "services": {
            "trust_scorer": "ready",
            "arbitration": "ready",
            "circuit_breaker": "ready",
        },
    }


# WebSocket endpoint for dashboard
@app.websocket("/ws")
async def websocket_endpoint(websocket: WebSocket):
    ws_manager = get_ws_manager()
    await ws_manager.connect(websocket)
    try:
        while True:
            data = await websocket.receive_text()
            # Handle incoming messages if needed
    except WebSocketDisconnect:
        ws_manager.disconnect(websocket)


# Telemetry ingestion endpoint
class TelemetryIngest(BaseModel):
    device_id: str
    timestamp: float
    lat: float
    lon: float
    speed_kmh: float
    heading_deg: float
    imu_data: Optional[list] = None
    model_1_crash_flag: bool = False
    model_2_spoof_flag: bool = False
    sos_active: bool = False
    sos_features: Optional[dict] = None
    device_status: str = "ACTIVE"


@app.post("/api/v1/ingest/telemetry")
async def ingest_telemetry(telemetry: TelemetryIngest, auth: DeviceAuth = Depends(require_ingest_permission)):
    """
    Ingest telemetry from edge device.

    Processes:
    1. Circuit breaker check (crash flag monitoring)
    2. Trust scoring (SOS evaluation)
    3. Arbitration (if SOS/crash)
    """
    # 1. Circuit breaker
    cb = get_circuit_breaker()
    ts = TelemetrySnapshot(
        timestamp=telemetry.timestamp,
        speed_kmh=telemetry.speed_kmh,
        lat=telemetry.lat,
        lon=telemetry.lon,
        heading=telemetry.heading_deg,
        imu_crash_flag=telemetry.model_1_crash_flag,
        manual_sos=telemetry.sos_active,
    )

    cb_result = None
    if telemetry.model_1_crash_flag:
        cb_result = cb.process_crash_flag(auth.device_id, telemetry.timestamp, ts)
    else:
        cb_result = cb.process_telemetry(auth.device_id, ts)

    # 2. Trust scoring for SOS
    score_result = None
    if telemetry.sos_active and telemetry.sos_features:
        scorer = get_trust_scorer()
        inp = TrustScorerInput(
            trust_score=telemetry.sos_features.get("trust_score", 0.5),
            heading_to_hospital_deg=telemetry.sos_features.get("heading_to_hospital_deg", 180.0),
            kinematic_urgency_score=telemetry.sos_features.get("kinematic_urgency_score", 0.0),
            model_1_crash_flag=telemetry.model_1_crash_flag,
            model_2_spoof_flag=telemetry.model_2_spoof_flag,
            device_id=auth.device_id,
            device_status=telemetry.device_status,
            speed_kmh=telemetry.speed_kmh,
        )
        score_result = scorer.score(inp)

    # 3. Return combined result
    return {
        "device_id": auth.device_id,
        "timestamp": telemetry.timestamp,
        "circuit_breaker": cb_result,
        "trust_score": score_result.to_dict() if score_result else None,
        "path_a_allowed": cb.can_use_path_a(auth.device_id),
    }


# Alert broadcast endpoint (for testing)
class AlertBroadcast(BaseModel):
    alert_type: str  # CRASH, MEDICAL_SOS, AMBULANCE
    device_id: str
    lat: float
    lon: float
    confidence: float
    geohash: str
    metadata: Optional[dict] = None


@app.post("/api/v1/alerts/broadcast")
async def broadcast_alert(alert: AlertBroadcast):
    """Broadcast an emergency alert to a geohash region."""
    mqtt = get_mqtt_client()
    if not mqtt or not mqtt.is_connected():
        raise HTTPException(503, "MQTT not connected")

    success = mqtt.publish_alert(alert.geohash, {
        "alert_type": alert.alert_type,
        "device_id": alert.device_id,
        "location": {"lat": alert.lat, "lon": alert.lon},
        "confidence": alert.confidence,
        "timestamp": time.time(),
        "metadata": alert.metadata or {},
    })

    if not success:
        raise HTTPException(500, "Failed to publish alert")

    return {"status": "broadcast_sent", "geohash": alert.geohash}


# Alert resolution endpoint (hooks telematics audit)
class AlertResolve(BaseModel):
    event_id: str
    resolution: str  # "resolved", "false_positive", "test"


@app.post("/api/v1/alerts/{event_id}/resolve")
async def resolve_alert(event_id: str, resolution: AlertResolve):
    """Mark an alert as resolved - triggers telematics audit for crashes."""
    if resolution.resolution in ["resolved", "false_positive"]:
        # Trigger telematics audit for crashes
        telematics_agent = get_telematics_audit_agent()
        asyncio.create_task(telematics_agent.on_crash_resolved(event_id))

    return {"status": "resolved", "event_id": event_id, "telematics_audit_triggered": True}


# Agent status endpoints
@app.get("/api/v1/agents/status")
async def agents_status():
    """Get status of all background agents."""
    corridor = get_corridor_agent()
    telematics = get_telematics_audit_agent()
    pothole = get_pothole_agent()

    return {
        "corridor_dynamics": {
            "running": corridor.running,
            "interval_seconds": corridor.interval,
        },
        "telematics_audit": {
            "running": telematics.running,
            "queue_size": telematics._pending_events.qsize(),
        },
        "pothole_labeling": {
            "running": pothole.running,
            "last_run": pothole._last_run_date.isoformat() if pothole._last_run_date else None,
            "schedule": f"daily at {pothole.schedule_hour:02d}:{pothole.schedule_minute:02d}",
        },
    }


@app.post("/api/v1/agents/pothole/run-now")
async def trigger_pothole_job():
    """Manually trigger the pothole labeling job."""
    pothole = get_pothole_agent()
    asyncio.create_task(pothole.run_nightly())
    return {"status": "triggered", "message": "Nightly job started in background"}


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(
        "app.main:app",
        host="0.0.0.0",
        port=8000,
        reload=True,
        log_level=settings.LOG_LEVEL.lower(),
    )