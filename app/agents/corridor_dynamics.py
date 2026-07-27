"""
Corridor Dynamics Agent - Real-Time Optimization
Runs every 2 seconds. Monitors active GRANTED emergencies.
- Dynamically scales MQTT broadcast radius based on vehicle speed
- Triggers hospital pre-arrival webhooks when GPS distance < 1km
"""
import asyncio
import logging
from dataclasses import dataclass
from datetime import datetime, timedelta
from typing import List, Optional, Dict

from sqlalchemy import select, and_, func, distinct
from sqlalchemy.ext.asyncio import AsyncSession
from geoalchemy2 import functions as gis
from geoalchemy2.types import Geography
from geoalchemy2.types import Geography

from app.db.database import AsyncSessionLocal
from app.models.database_models import AlertEvent, TelemetryLog, Hospital, Device
from app.mqtt.client import get_mqtt_client, TopicRouter
from app.core.config import settings
import httpx

logger = logging.getLogger(__name__)


@dataclass
class ActiveCorridor:
    event_id: str
    device_id: int
    alert_type: str
    lat: float
    lon: float
    speed_kmh: float
    heading_deg: float
    target_hospital_id: Optional[int]
    granted_at: datetime
    device_status: str = "ACTIVE"
    is_path_a_enabled: bool = True


class CorridorDynamicsAgent:
    """
    Agent that optimizes emergency corridor broadcasts in real-time.

    Responsibilities:
    1. Monitor all active GRANTED corridors
    2. Calculate dynamic broadcast radius based on vehicle speed
    3. Republish alerts to appropriate geohash topics
    4. Trigger hospital pre-arrival webhooks (< 1km)
    """

    def __init__(self, interval_seconds: int = None):
        self.interval = interval_seconds or getattr(settings, 'CORRIDOR_AGENT_INTERVAL_SECONDS', 2)
        self.running = False
        self._task: Optional[asyncio.Task] = None
        self._last_webhook_times: Dict[str, datetime] = {}  # Debounce webhooks

        # Hospital webhook config
        self.hospital_webhook_url = getattr(settings, 'HOSPITAL_WEBHOOK_URL', None)
        self.hospital_webhook_timeout = 5.0
        self.webhook_debounce_seconds = 30  # Don't spam same hospital

        # Radius calculation config
        self.min_radius_m = getattr(settings, 'CORRIDOR_MIN_RADIUS_M', 300)
        self.max_radius_m = getattr(settings, 'CORRIDOR_MAX_RADIUS_M', 3000)
        self.min_speed_kmh = 10.0
        self.max_speed_kmh = 120.0

    async def start(self):
        if self.running:
            logger.warning("CorridorDynamicsAgent already running")
            return
        self.running = True
        self._task = asyncio.create_task(self._run_loop())
        logger.info(f"CorridorDynamicsAgent started (interval={self.interval}s)")

    async def stop(self):
        self.running = False
        if self._task:
            self._task.cancel()
            try:
                await self._task
            except asyncio.CancelledError:
                pass
        logger.info("CorridorDynamicsAgent stopped")

    async def _run_loop(self):
        while self.running:
            try:
                start_time = asyncio.get_event_loop().time()
                await self._process_cycle()
                elapsed = asyncio.get_event_loop().time() - start_time
                sleep_time = max(0, self.interval - elapsed)
                await asyncio.sleep(sleep_time)
            except asyncio.CancelledError:
                break
            except Exception as e:
                logger.error(f"CorridorDynamicsAgent cycle error: {e}")
                await asyncio.sleep(self.interval)

    async def _process_cycle(self):
        """Single processing cycle - check all active corridors."""
        async with AsyncSessionLocal() as db:
            # Get all active granted corridors
            corridors = await self._get_active_corridors(db)

            if not corridors:
                return

            mqtt = get_mqtt_client()
            mqtt_connected = mqtt and mqtt.is_connected()

            for corridor in corridors:
                # 1. Calculate dynamic radius based on speed
                radius_m = self._calculate_radius(corridor.speed_kmh)

                # 2. Get affected devices within radius
                nearby_devices = await self._get_devices_in_radius(db, corridor, radius_m)

                # 3. Republish alert with updated radius
                if mqtt_connected:
                    await self._republish_alert(mqtt, corridor, radius_m, nearby_devices)

                # 4. Check hospital proximity for webhook
                if corridor.target_hospital_id:
                    await self._check_hospital_arrival(db, corridor)

            logger.debug(f"Processed {len(corridors)} active corridors")

    async def _get_active_corridors(self, db: AsyncSession) -> List[ActiveCorridor]:
        """Fetch all granted, unresolved emergencies with latest telemetry."""
        # Get active alerts
        result = await db.execute(
            select(AlertEvent).where(
                and_(
                    AlertEvent.is_granted == True,
                    AlertEvent.resolved_at.is_(None),
                    AlertEvent.status.in_(["VERIFIED", "BROADCAST", "GRANTED"])
                )
            )
        )
        alerts = result.scalars().all()

        corridors = []
        for alert in alerts:
            # Get latest telemetry for this device
            tel_result = await db.execute(
                select(TelemetryLog)
                .where(TelemetryLog.device_id == alert.device_id)
                .order_by(TelemetryLog.timestamp.desc())
                .limit(1)
            )
            latest_tel = tel_result.scalar_one_or_none()

            if not latest_tel:
                continue

            # Get device status for Path A eligibility
            device_result = await db.execute(
                select(Device).where(Device.id == alert.device_id)
            )
            device = device_result.scalar_one_or_none()

            corridors.append(ActiveCorridor(
                event_id=alert.event_id,
                device_id=alert.device_id,
                alert_type=alert.alert_type.value,
                lat=latest_tel.lat,
                lon=latest_tel.lon,
                speed_kmh=latest_tel.speed_kmh,
                heading_deg=latest_tel.heading_deg,
                target_hospital_id=alert.target_hospital_id,
                granted_at=alert.granted_at or alert.timestamp,
                device_status=device.status.value if device else "ACTIVE",
                is_path_a_enabled=device.is_path_a_enabled if device else True
            ))

        return corridors

    def _calculate_radius(self, speed_kmh: float) -> int:
        """
        Calculate dynamic broadcast radius based on vehicle speed.

        Formula: Linear interpolation between min/max speed and radius
        - 15 km/h  → 400m   (urban crawl)
        - 30 km/h  → 800m
        - 60 km/h  → 1500m  (urban emergency)
        - 100 km/h → 2500m  (highway)
        """
        speed = max(self.min_speed_kmh, min(self.max_speed_kmh, speed_kmh))
        ratio = (speed - self.min_speed_kmh) / (self.max_speed_kmh - self.min_speed_kmh)
        radius = self.min_radius_m + ratio * (self.max_radius_m - self.min_radius_m)
        return int(radius)

    async def _get_devices_in_radius(
        self, db: AsyncSession, corridor: ActiveCorridor, radius_m: int
    ) -> List[int]:
        """Use PostGIS to find device IDs within broadcast radius."""

        radius_km = radius_m / 1000.0
        cutoff = func.now() - timedelta(seconds=15)  # Recent telemetry only

        result = await db.execute(
            select(distinct(TelemetryLog.device_id))
            .where(
                and_(
                    TelemetryLog.timestamp > cutoff,
                    gis.ST_DWithin(
                        TelemetryLog.location,
                        gis.ST_SetSRID(gis.ST_MakePoint(corridor.lon, corridor.lat), 4326).cast(Geography),
                        radius_km
                    )
                )
            )
        )
        return [row[0] for row in result.all()]

    async def _republish_alert(
        self,
        mqtt,
        corridor: ActiveCorridor,
        radius_m: int,
        device_ids: List[int]
    ):
        """Republish alert to geohash topic with updated radius."""
        import geohash2

        # Determine geohash precision from radius
        # geohash len 5 ≈ 4.9km x 4.9km, len 6 ≈ 1.2km x 0.6km, len 7 ≈ 150m x 150m
        if radius_m > 3000:
            precision = 4
        elif radius_m > 1000:
            precision = 5
        elif radius_m > 300:
            precision = 6
        else:
            precision = 7

        geohash = geohash2.encode(corridor.lat, corridor.lon, precision)

        payload = {
            "event_id": corridor.event_id,
            "alert_type": corridor.alert_type,
            "device_id": corridor.device_id,
            "location": {"lat": corridor.lat, "lon": corridor.lon},
            "speed_kmh": corridor.speed_kmh,
            "heading_deg": corridor.heading_deg,
            "broadcast_radius_m": radius_m,
            "geohash": geohash,
            "geohash_precision": precision,
            "target_device_ids": device_ids,
            "path_a_eligible": corridor.is_path_a_enabled and corridor.device_status != "DEGRADED",
            "timestamp": datetime.utcnow().isoformat() + "Z",
            "agent": "corridor_dynamics"
        }

        mqtt.publish(TopicRouter.alert_geohash(geohash), payload, qos=1)

        # Also publish to broadcast for wide-area awareness
        if radius_m > 2000:
            mqtt.publish(TopicRouter.alert_broadcast(), payload, qos=1)

        logger.debug(f"Republished {corridor.event_id} to {geohash} (radius={radius_m}m, devices={len(device_ids)})")

    async def _check_hospital_arrival(self, db: AsyncSession, corridor: ActiveCorridor):
        """Check if corridor is within 1km of target hospital."""
        if not corridor.target_hospital_id:
            return

        hospital = await db.get(Hospital, corridor.target_hospital_id)
        if not hospital:
            return

        # PostGIS distance
        result = await db.execute(
            select(gis.ST_Distance(
                gis.ST_SetSRID(gis.ST_MakePoint(corridor.lon, corridor.lat), 4326).cast(Geography),
                hospital.location
            ))
        )
        distance_m = result.scalar()

        if distance_m and distance_m < 1000:  # 1km threshold
            await self._trigger_hospital_webhook(corridor, hospital, distance_m)

    async def _trigger_hospital_webhook(self, corridor: ActiveCorridor, hospital: Hospital, distance_m: float):
        """Send pre-arrival notification to hospital."""
        if not self.hospital_webhook_url:
            return

        # Debounce: don't spam same hospital for same event
        webhook_key = f"{corridor.event_id}_{hospital.id}"
        now = datetime.utcnow()
        if webhook_key in self._last_webhook_times:
            if (now - self._last_webhook_times[webhook_key]).total_seconds() < self.webhook_debounce_seconds:
                return

        self._last_webhook_times[webhook_key] = now

        payload = {
            "event_type": "PRE_ARRIVAL",
            "event_id": corridor.event_id,
            "alert_type": corridor.alert_type,
            "vehicle_id": corridor.device_id,
            "eta_minutes": max(1, int(distance_m / (corridor.speed_kmh / 3.6 / 60))) if corridor.speed_kmh > 0 else None,
            "distance_m": round(distance_m),
            "hospital": {
                "id": hospital.id,
                "name": hospital.name,
                "lat": hospital.lat,
                "lon": hospital.lon
            },
            "patient_info": {
                "severity": "HIGH" if corridor.alert_type == "CRASH" else "MEDIUM",
                "timestamp": now.isoformat() + "Z"
            }
        }

        try:
            async with httpx.AsyncClient(timeout=self.hospital_webhook_timeout) as client:
                await client.post(self.hospital_webhook_url, json=payload)
            logger.info(f"Hospital webhook sent for {corridor.event_id} to {hospital.name} ({distance_m:.0f}m)")
        except Exception as e:
            logger.error(f"Hospital webhook failed: {e}")


# Global instance
_corridor_agent: Optional[CorridorDynamicsAgent] = None


def get_corridor_agent() -> CorridorDynamicsAgent:
    global _corridor_agent
    if _corridor_agent is None:
        _corridor_agent = CorridorDynamicsAgent()
    return _corridor_agent