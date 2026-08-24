"""
RSU Agent - Cloud-Connected Version

Connects to the cloud backend via HTTP/MQTT instead of in-memory MessageBus.
"""
import asyncio
import logging
import time
from typing import Optional

import httpx
import numpy as np

from pki.message_signer import verify_signed_message
from models.misbehavior_detector.inference import MisbehaviorDetector
from models.crash_detector.inference import CrashDetector
from app.services.trust_scorer import get_trust_scorer, TrustScorerInput
from arbitration.priority import EmergencyRequest, PriorityTier
from arbitration.conflict_resolver import ConflictResolver
from arbitration.aging import AgingScheduler

logger = logging.getLogger(__name__)


class CloudConnectedRSUAgent:
    """
    RSU Agent that communicates with cloud backend.

    Replaces in-memory MessageBus with:
    - HTTP POST to /api/v1/ingest/telemetry for telemetry uplink
    - MQTT subscription for corridor grants (if needed)
    - WebSocket for dashboard events (if needed)
    """

    def __init__(
        self,
        rsu_id: str,
        cloud_base_url: str = "http://localhost:8000",
        mqtt_broker: str = "localhost",
        mqtt_port: int = 1883,
        ca_cert=None,
        ca_instance=None,
        signal_controller=None,
    ):
        self.rsu_id = rsu_id
        self.cloud_base_url = cloud_base_url.rstrip("/")
        self.ca_cert = ca_cert
        self.ca_instance = ca_instance
        self.signal_controller = signal_controller

        # HTTP client for cloud API
        self.http_client = httpx.AsyncClient(
            base_url=self.cloud_base_url,
            timeout=httpx.Timeout(5.0),
        )

        # ML Models (same as before)
        self.misbehavior_detector = MisbehaviorDetector()
        self.crash_detector = CrashDetector()
        self.trust_scorer = get_trust_scorer()

        # Arbitration (same logic)
        self.conflict_resolver = ConflictResolver()
        self.aging_scheduler = AgingScheduler()

        # Active requests
        self.active_requests = {}

        # MQTT for corridor grants (optional)
        self.mqtt_broker = mqtt_broker
        self.mqtt_port = mqtt_port

    async def close(self):
        """Cleanup connections."""
        await self.http_client.aclose()

    async def on_bsm_received(self, topic: str, signed_msg: dict):
        """
        Process received BSM - now sends to cloud instead of local processing.

        The cloud handles:
        1. PKI verification
        2. Misbehavior detection
        3. Trust scoring (Path A/B)
        4. Arbitration
        """
        try:
            # Forward to cloud for processing
            response = await self.http_client.post(
                "/api/v1/ingest/telemetry",
                json=signed_msg.get("payload", {}),
            )
            response.raise_for_status()
            result = response.json()

            logger.debug(f"Cloud processed telemetry for {signed_msg.get('payload', {}).get('vehicle_id')}: {result}")

        except httpx.HTTPStatusError as e:
            logger.error(f"Cloud API error: {e.response.status_code} - {e.response.text}")
        except httpx.RequestError as e:
            logger.error(f"Cloud connection failed: {e}")
        except Exception as e:
            logger.error(f"Unexpected error processing BSM: {e}")

    async def process_telemetry_locally(self, payload: dict) -> dict:
        """
        Fallback local processing (same as original RSUAgent).
        Used if cloud is unreachable.
        """
        # 1. PKI Verification
        signed_msg = {
            "payload": payload,
            "signature": payload.get("_signature", ""),
            "certificate": payload.get("_certificate", ""),
        }
        is_valid, reason = verify_signed_message(signed_msg, self.ca_cert, self.ca_instance)
        if not is_valid:
            return {"error": "pki_failed", "reason": reason}

        vid = payload["vehicle_id"]
        ts = payload["timestamp"]

        # 2. Misbehavior Detection
        mb_input = {
            "sender": vid,
            "time": ts,
            "pos_x": payload["lon"],
            "pos_y": payload["lat"],
            "speed": payload["speed"],
        }
        mb_res = self.misbehavior_detector.process_message(mb_input)
        if mb_res["is_misbehavior"]:
            return {"error": "misbehavior", "details": mb_res}

        # 3. Model Inference
        tier = None
        confidence = 0.0

        if payload.get("role") == "emergency_vehicle":
            tier = PriorityTier.TIER_1_AMBULANCE
            confidence = 1.0
        elif payload.get("sos_active"):
            sos_features = payload.get("sos_features", {})
            sos_input = TrustScorerInput(
                trust_score=sos_features.get("trust_score", 0.5),
                heading_to_hospital_deg=sos_features.get("heading_to_hospital_deg", 180.0),
                kinematic_urgency_score=sos_features.get("kinematic_urgency_score", 0.0),
                model_1_crash_flag=False,
                model_2_spoof_flag=mb_res["is_misbehavior"],
                device_id=vid,
                speed_kmh=sos_features.get("speed_kmh", payload.get("speed", 0.0)),
            )
            sos_res = self.trust_scorer.score(sos_input)
            if sos_res.is_genuine:
                tier = PriorityTier.TIER_3_CIVILIAN_SOS
                confidence = sos_res.final_score
        else:
            imu = np.array(payload["imu_data"])
            crash_res = self.crash_detector.predict(imu, use_deep_learning=True)
            if crash_res["crash_detected"]:
                tier = PriorityTier.TIER_2_CIVILIAN_CRASH
                confidence = crash_res["confidence"]

        if tier is not None:
            if vid not in self.active_requests:
                req = EmergencyRequest(
                    request_id=f"req_{vid}",
                    vehicle_id=vid,
                    tier=tier,
                    timestamp=ts,
                    confidence=confidence,
                    route=["rsu_intersection"],
                    direction=payload.get("direction", "N"),
                    eta=5.0,
                )
                self.active_requests[vid] = req

        return {"status": "processed", "tier": tier.name if tier else None}

    async def step(self, dt: float):
        """Run arbitration step (same as before)."""
        if not self.active_requests:
            if self.signal_controller:
                self.signal_controller.reset_emergency()
            return

        req_list = list(self.active_requests.values())
        self.aging_scheduler.update_wait_times(req_list, dt)

        granted, delayed = self.conflict_resolver.resolve(req_list, self.aging_scheduler)

        if granted:
            primary = granted[0]
            if self.signal_controller:
                self.signal_controller.set_emergency(primary.direction)

            # Notify cloud of arbitration decision
            try:
                await self.http_client.post(
                    "/api/v1/alerts/broadcast",
                    json={
                        "alert_type": "CORRIDOR_GRANT",
                        "event_id": primary.request_id,
                        "device_id": primary.vehicle_id,
                        "direction": primary.direction,
                        "priority": primary.tier.value,
                        "confidence": primary.confidence,
                        "timestamp": time.time(),
                    }
                )
            except Exception as e:
                logger.warning(f"Failed to notify cloud of grant: {e}")

        # Handle delayed
        for req in delayed:
            pass  # Could notify cloud of delay

    def subscribe_to_corridor_grants(self):
        """Subscribe to corridor grant topics via MQTT (if using MQTT)."""
        # Implementation for MQTT-based corridor grants
        pass


class CloudConnectedVehicleAgent:
    """
    Vehicle Agent that sends telemetry to cloud backend.
    """

    def __init__(
        self,
        vehicle_id: str,
        ca_instance,
        cloud_base_url: str = "http://localhost:8000",
        lat: float = 17.3850,
        lon: float = 78.4867,
        speed: float = 40.0,
        heading: float = 0.0,
        role: str = "vehicle",
        direction: str = "N",
    ):
        self.vehicle_id = vehicle_id
        self.cloud_base_url = cloud_base_url.rstrip("/")
        self.lat = lat
        self.lon = lon
        self.speed = speed
        self.heading = heading
        self.direction = direction
        self.role = role
        self.state = "NORMAL"
        self.sos_active = False
        self.sos_features = {}

        # Crypto
        from pki.vehicle_cert import VehicleCredentials
        from pki.message_signer import MessageSigner

        self.credentials = VehicleCredentials(vehicle_id, role=role)
        self.credentials.request_certificate(ca_instance)
        self.signer = MessageSigner(self.credentials)

        # HTTP client
        self.http_client = httpx.AsyncClient(
            base_url=self.cloud_base_url,
            timeout=httpx.Timeout(3.0),
        )

    async def close(self):
        await self.http_client.aclose()

    def set_state(self, new_state: str):
        self.state = new_state
        if new_state == "SOS":
            self.sos_active = True
            self.sos_features = {
                "heading_to_hospital_deg": 15.0,
                "distance_to_hospital_km": 2.5,
                "speed_kmh": self.speed,
                "speed_vs_traffic_ratio": 2.0,
                "is_moving": True,
                "trust_score": 0.9,
                "registration_match": True,
            }

    async def step(self, dt: float, current_time: float):
        # Update position
        if self.state == "CRASH":
            self.speed = max(0, self.speed - 30 * dt)
        elif self.state == "SPOOFING":
            self.speed = 300
            self.lat += 0.01

        # Simple position update
        import math
        speed_ms = self.speed / 3.6
        dist_m = speed_ms * dt
        self.lat += (dist_m / 1000.0) / 111.0 * math.cos(math.radians(self.heading))
        self.lon += (dist_m / 1000.0) / (111.0 * math.cos(math.radians(self.lat))) * math.sin(math.radians(self.heading))

        # Generate IMU
        if self.state == "CRASH":
            imu_data = self._simulate_crash_imu()
        else:
            imu_data = self._simulate_normal_imu()

        # Build payload
        payload = {
            "vehicle_id": self.vehicle_id,
            "timestamp": current_time,
            "lat": self.lat,
            "lon": self.lon,
            "speed": self.speed / 3.6,
            "heading": self.heading,
            "direction": self.direction,
            "imu_data": imu_data.tolist() if isinstance(imu_data, np.ndarray) else imu_data,
            "sos_active": self.sos_active,
            "sos_features": self.sos_features,
            "role": self.role,
        }

        # Sign
        signed_msg = self.signer.sign_message(payload)

        # Send to cloud
        try:
            await self.http_client.post("/api/v1/ingest/telemetry", json=payload)
        except Exception as e:
            logger.warning(f"Failed to send telemetry for {self.vehicle_id}: {e}")

    def _simulate_normal_imu(self):
        window = np.random.normal(0, 0.1, (100, 8))
        window[:, 2] += 9.8
        window[:, 6] = np.sqrt(np.sum(window[:, :3]**2, axis=1))
        window[:, 7] = np.sqrt(np.sum(window[:, 3:6]**2, axis=1))
        return window

    def _simulate_crash_imu(self):
        window = np.random.normal(0, 0.5, (100, 8))
        window[45:55, :3] += np.random.uniform(30.0, 60.0, (10, 3))
        window[45:55, 3:6] += np.random.uniform(5.0, 10.0, (10, 3))
        window[:, 6] = np.sqrt(np.sum(window[:, :3]**2, axis=1))
        window[:, 7] = np.sqrt(np.sum(window[:, 3:6]**2, axis=1))
        return window

    async def close(self):
        await self.http_client.aclose()


# Factory for easy integration
async def create_cloud_rsu_agent(
    rsu_id: str,
    cloud_url: str = "http://localhost:8000",
    ca_cert=None,
    ca_instance=None,
    signal_controller=None,
) -> CloudConnectedRSUAgent:
    """Factory to create cloud-connected RSU agent."""
    agent = CloudConnectedRSUAgent(
        rsu_id=rsu_id,
        cloud_base_url=cloud_url,
        ca_cert=ca_cert,
        ca_instance=ca_instance,
        signal_controller=signal_controller,
    )
    return agent


async def create_cloud_vehicle_agent(
    vehicle_id: str,
    ca_instance,
    cloud_url: str = "http://localhost:8000",
    **kwargs
) -> CloudConnectedVehicleAgent:
    """Factory to create cloud-connected vehicle agent."""
    return CloudConnectedVehicleAgent(
        vehicle_id=vehicle_id,
        ca_instance=ca_instance,
        cloud_base_url=cloud_url,
        **kwargs
    )