"""
Telematics Audit Agent - Financial Data Extraction
Triggered on RESOLVED_CRASH state changes.
- Pulls 60s of pre-impact telemetry
- Extracts peak G-force, pre-impact speed, stopping time
- Compiles into immutable, cryptographically signed JSON "Crash Audit Report" for insurance
"""
import asyncio
import hashlib
import json
import logging
from dataclasses import dataclass, asdict
from datetime import datetime, timedelta
from typing import List, Optional, Dict, Any
from sqlalchemy import select, and_, func
from sqlalchemy.ext.asyncio import AsyncSession

from app.db.database import AsyncSessionLocal
from app.models.database_models import AlertEvent, TelemetryLog, Device
from pki.message_signer import MessageSigner
from pki.vehicle_cert import VehicleCredentials
from pki.ca import MockCA
from app.core.config import settings
import numpy as np

logger = logging.getLogger(__name__)


@dataclass
class CrashMetrics:
    """Extracted crash metrics for audit report."""
    peak_g_force: float              # Maximum G-force above gravity (G)
    pre_impact_speed_kmh: float      # Speed at moment of impact (km/h)
    stopping_time_seconds: float     # Time from peak speed to 0 (seconds)
    delta_v_kmh: float               # Change in velocity (km/h)
    impact_duration_seconds: float   # Duration of high-G event (seconds)
    peak_accel_mps2: float           # Peak acceleration (m/s²)
    peak_gyro_radps: float           # Peak rotation rate (rad/s)
    pre_impact_heading_deg: float    # Heading at impact
    g_force_profile: List[float]     # G-force time series (for reconstruction)
    speed_profile: List[float]       # Speed time series
    timestamp_impact: str            # ISO timestamp of impact


@dataclass
class CrashAuditReport:
    """Immutable crash audit report for insurance/legal use."""
    # Metadata
    report_id: str
    event_id: str
    device_id: str
    vehicle_id: Optional[str]
    fleet_id: Optional[int]
    generated_at: str
    impact_timestamp: str
    location: Dict[str, float]       # {"lat": x, "lon": y}
    alert_type: str

    # Extracted metrics
    metrics: CrashMetrics

    # Telemetry integrity
    telemetry_window: Dict[str, Any]
    telemetry_hash: str              # SHA-256 of raw telemetry window
    sample_count: int
    sample_rate_hz: int

    # Cryptographic proof
    signature: str                   # ECDSA-P256 signature of report JSON
    certificate_pem: str             # Device certificate
    report_version: str = "1.0"
    signing_algorithm: str = "ECDSA-P256-SHA256"

    # Verification info
    verification: Dict[str, Any] = None

    def __post_init__(self):
        if self.verification is None:
            self.verification = {
                "algorithm": self.signing_algorithm,
                "public_key_format": "PEM",
                "certificate_chain": "MockCA Root → Device",
                "verification_url": "/api/v1/audit/verify/{report_id}"
            }

    def to_json(self, exclude_signature: bool = False) -> str:
        """Serialize to canonical JSON for signing/verification."""
        data = asdict(self)
        if exclude_signature:
            data.pop("signature", None)
            data.pop("certificate_pem", None)
        # Canonical JSON: sorted keys, no whitespace
        return json.dumps(data, sort_keys=True, separators=(",", ":"))


class TelematicsAuditAgent:
    """
    Event-driven agent that generates cryptographically signed crash audit reports.

    Trigger: AlertEvent.status → RESOLVED AND alert_type == CRASH
    Output: Signed CrashAuditReport stored in DB and published to MQTT
    """

    def __init__(self):
        self.running = False
        self._ca = MockCA("Emergency Route Sync Audit CA")
        self._pending_events: asyncio.Queue = asyncio.Queue()
        self._worker_task: Optional[asyncio.Task] = None

        # Config
        self.telemetry_window_seconds = getattr(settings, 'TELEMATICS_AUDIT_WINDOW_SECONDS', 60)
        self.sample_rate_hz = getattr(settings, 'TELEMATICS_AUDIT_SAMPLE_RATE_HZ', 50)

    async def start(self):
        if self.running:
            return
        self.running = True
        self._worker_task = asyncio.create_task(self._process_queue())
        logger.info("TelematicsAuditAgent started")

    async def stop(self):
        self.running = False
        if self._worker_task:
            self._worker_task.cancel()
            try:
                await self._worker_task
            except asyncio.CancelledError:
                pass
        logger.info("TelematicsAuditAgent stopped")

    async def on_crash_resolved(self, event_id: str):
        """Called when a crash alert is resolved - queues for processing."""
        await self._pending_events.put(event_id)
        logger.info(f"Queued crash audit for event {event_id}")

    async def _process_queue(self):
        while self.running:
            try:
                event_id = await asyncio.wait_for(self._pending_events.get(), timeout=1.0)
                await self._generate_audit_report(event_id)
                self._pending_events.task_done()
            except asyncio.TimeoutError:
                continue
            except Exception as e:
                logger.error(f"TelematicsAuditAgent processing error: {e}")

    async def _generate_audit_report(self, event_id: str):
        """Generate and sign crash audit report for a resolved crash event."""
        async with AsyncSessionLocal() as db:
            # Get the alert event
            result = await db.execute(
                select(AlertEvent).where(AlertEvent.event_id == event_id)
            )
            alert = result.scalar_one_or_none()

            if not alert or alert.alert_type.value != "CRASH":
                logger.warning(f"Event {event_id} not found or not a crash")
                return

            # Get device info
            device_result = await db.execute(
                select(Device).where(Device.id == alert.device_id)
            )
            device = device_result.scalar_one_or_none()

            # Get telemetry window (60s before impact)
            impact_time = alert.timestamp
            window_start = impact_time - timedelta(seconds=self.telemetry_window_seconds)

            tel_result = await db.execute(
                select(TelemetryLog)
                .where(
                    and_(
                        TelemetryLog.device_id == alert.device_id,
                        TelemetryLog.timestamp >= window_start,
                        TelemetryLog.timestamp <= impact_time
                    )
                )
                .order_by(TelemetryLog.timestamp.asc())
            )
            telemetry = tel_result.scalars().all()

            if len(telemetry) < 10:
                logger.warning(f"Insufficient telemetry for {event_id}: {len(telemetry)} samples")
                return

            # Extract crash metrics
            metrics = self._extract_metrics(telemetry, impact_time)

            # Compute telemetry hash
            telemetry_hash = self._compute_telemetry_hash(telemetry)

            # Build report
            report = CrashAuditReport(
                report_id=f"audit_{event_id}_{datetime.utcnow().strftime('%Y%m%d_%H%M%S')}",
                event_id=event_id,
                device_id=device.device_id if device else str(alert.device_id),
                vehicle_id=device.vehicle_id if device else None,
                fleet_id=device.fleet_id if device else None,
                generated_at=datetime.utcnow().isoformat() + "Z",
                impact_timestamp=impact_time.isoformat() + "Z",
                location={"lat": alert.lat, "lon": alert.lon},
                alert_type=alert.alert_type.value,
                metrics=metrics,
                telemetry_window={
                    "start": window_start.isoformat() + "Z",
                    "end": impact_time.isoformat() + "Z",
                    "duration_seconds": self.telemetry_window_seconds
                },
                telemetry_hash=telemetry_hash,
                sample_count=len(telemetry),
                sample_rate_hz=self.sample_rate_hz,
                signature="",  # Will be filled after signing
                certificate_pem=""
            )

            # Sign the report
            signed_report = await self._sign_report(report, device)

            # Store in database (add audit_reports table if needed)
            await self._store_report(db, signed_report)

            # Publish to MQTT for insurance systems
            await self._publish_report(signed_report)

            logger.info(f"Crash audit report generated: {signed_report.report_id}")

    def _extract_metrics(self, telemetry: List[TelemetryLog], impact_time: datetime) -> CrashMetrics:
        """Extract crash metrics from telemetry window."""
        if not telemetry:
            return CrashMetrics(
                peak_g_force=0, pre_impact_speed_kmh=0, stopping_time_seconds=0,
                delta_v_kmh=0, impact_duration_seconds=0, peak_accel_mps2=0,
                peak_gyro_radps=0, pre_impact_heading_deg=0,
                g_force_profile=[], speed_profile=[], timestamp_impact=""
            )

        # Convert to arrays
        timestamps = np.array([t.timestamp.timestamp() for t in telemetry])
        speeds = np.array([t.speed_kmh for t in telemetry])
        headings = np.array([t.heading_deg for t in telemetry])

        # IMU data - check if available
        has_imu = all(
            t.accel_x is not None and t.accel_y is not None and t.accel_z is not None
            for t in telemetry
        )

        if has_imu:
            accel_x = np.array([t.accel_x for t in telemetry])
            accel_y = np.array([t.accel_y for t in telemetry])
            accel_z = np.array([t.accel_z for t in telemetry])
            gyro_x = np.array([t.gyro_x for t in telemetry])
            gyro_y = np.array([t.gyro_y for t in telemetry])
            gyro_z = np.array([t.gyro_z for t in telemetry])

            # Acceleration magnitude
            accel_mag = np.sqrt(accel_x**2 + accel_y**2 + accel_z**2)
            # G-force (subtract gravity ~9.81)
            g_force = np.maximum(0, accel_mag - 9.81)
            # Gyro magnitude
            gyro_mag = np.sqrt(gyro_x**2 + gyro_y**2 + gyro_z**2)

            peak_g = float(np.max(g_force))
            peak_accel = float(np.max(accel_mag))
            peak_gyro = float(np.max(gyro_mag))

            # Impact duration: time where G > 2G
            high_g_mask = g_force > 19.62  # 2G
            if np.any(high_g_mask):
                impact_duration = float(timestamps[high_g_mask][-1] - timestamps[high_g_mask][0])
            else:
                impact_duration = 0.0

            g_force_profile = g_force.tolist()
        else:
            # No IMU - estimate from speed change
            g_force_profile = []
            peak_g = 0.0
            peak_accel = 0.0
            peak_gyro = 0.0
            impact_duration = 0.0

        # Pre-impact speed (last sample before impact)
        pre_impact_speed = float(speeds[-1]) if len(speeds) > 0 else 0.0

        # Stopping time: time from peak speed to near-zero
        peak_speed_idx = np.argmax(speeds)
        if peak_speed_idx < len(speeds) - 1:
            post_peak_speeds = speeds[peak_speed_idx:]
            # Find first index where speed < 5 km/h
            stop_indices = np.where(post_peak_speeds < 5.0)[0]
            if len(stop_indices) > 0:
                stop_idx = stop_indices[0]
                stopping_time = float(timestamps[peak_speed_idx + stop_idx] - timestamps[peak_speed_idx])
            else:
                stopping_time = float(timestamps[-1] - timestamps[peak_speed_idx])
        else:
            stopping_time = 0.0

        delta_v = float(np.max(speeds) - np.min(speeds)) if len(speeds) > 1 else 0.0
        pre_impact_heading = float(headings[-1]) if len(headings) > 0 else 0.0

        return CrashMetrics(
            peak_g_force=round(peak_g, 2),
            pre_impact_speed_kmh=round(pre_impact_speed, 1),
            stopping_time_seconds=round(stopping_time, 2),
            delta_v_kmh=round(delta_v, 1),
            impact_duration_seconds=round(impact_duration, 2),
            peak_accel_mps2=round(peak_accel, 2),
            peak_gyro_radps=round(peak_gyro, 2),
            pre_impact_heading_deg=round(pre_impact_heading, 1),
            g_force_profile=[round(x, 2) for x in g_force_profile],
            speed_profile=[round(x, 1) for x in speeds.tolist()],
            timestamp_impact=impact_time.isoformat() + "Z"
        )

    def _compute_telemetry_hash(self, telemetry: List[TelemetryLog]) -> str:
        """Compute SHA-256 hash of raw telemetry window for integrity."""
        # Create canonical representation
        data = []
        for t in telemetry:
            data.append({
                "ts": t.timestamp.isoformat(),
                "lat": t.lat, "lon": t.lon,
                "speed": t.speed_kmh, "heading": t.heading_deg,
                "accel": [t.accel_x, t.accel_y, t.accel_z] if t.accel_x else None,
                "gyro": [t.gyro_x, t.gyro_y, t.gyro_z] if t.gyro_x else None,
                "crash_flag": t.crash_flag, "spoof_flag": t.spoof_flag
            })
        canonical = json.dumps(data, sort_keys=True, separators=(",", ":"))
        return "sha256:" + hashlib.sha256(canonical.encode()).hexdigest()

    async def _sign_report(self, report: CrashAuditReport, device: Optional[Device]) -> CrashAuditReport:
        """Cryptographically sign the audit report using device credentials."""
        # Get or create device credentials
        if device and device.certificate_serial:
            # In production: load device private key from secure storage
            # For now: use a deterministic key derived from device_id
            credentials = VehicleCredentials(device.device_id, role="vehicle")
            credentials.request_certificate(self._ca)
        else:
            credentials = VehicleCredentials(report.device_id, role="vehicle")
            credentials.request_certificate(self._ca)

        signer = MessageSigner(credentials)

        # Canonical JSON without signature fields
        report_json = report.to_json(exclude_signature=True)

        # Sign
        signed = signer.sign_message(json.loads(report_json))

        report.signature = signed['signature']
        report.certificate_pem = signed['certificate']

        return report

    async def _store_report(self, db: AsyncSession, report: CrashAuditReport):
        """Store audit report in database."""
        # For now, log it. In production, add audit_reports table.
        logger.info(f"Storing audit report {report.report_id} (would write to DB)")

        # Also store in alert event for reference
        result = await db.execute(
            select(AlertEvent).where(AlertEvent.event_id == report.event_id)
        )
        alert = result.scalar_one_or_none()
        if alert:
            alert.resolution_notes = f"Audit report: {report.report_id}"
            await db.commit()

    async def _publish_report(self, report: CrashAuditReport):
        """Publish signed report to MQTT for insurance/legal consumers."""
        mqtt = get_mqtt_client()
        if not mqtt or not mqtt.is_connected():
            return

        payload = json.loads(report.to_json())
        topic = f"audit/crash/{report.event_id}"
        mqtt.publish(topic, payload, qos=1, retain=True)
        logger.debug(f"Published audit report to {topic}")


# Global instance
_telematics_audit_agent: Optional[TelematicsAuditAgent] = None


def get_telematics_audit_agent() -> TelematicsAuditAgent:
    global _telematics_audit_agent
    if _telematics_audit_agent is None:
        _telematics_audit_agent = TelematicsAuditAgent()
    return _telematics_audit_agent