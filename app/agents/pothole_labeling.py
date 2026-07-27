"""
Pothole Auto-Labeling Agent - Self-Healing ML Pipeline
Nightly batch job (02:00).
- Queries DB for False Positive crash flags (environmental noise)
- Clusters GPS points using PostGIS ST_ClusterDBSCAN (radius < 10m)
- Auto-labels as "Negative Class: Indian Road Anomaly"
- Exports CSV for TFLite Model 1 retraining
"""
import asyncio
import csv
import logging
import os
from dataclasses import dataclass, asdict
from datetime import datetime, timedelta
from pathlib import Path
from typing import List, Optional, Dict, Any

from sqlalchemy import select, and_, func, text
from sqlalchemy.ext.asyncio import AsyncSession

from app.db.database import AsyncSessionLocal
from app.models.database_models import AlertEvent, TelemetryLog
from app.core.config import settings
from app.mqtt.client import get_mqtt_client, TopicRouter

logger = logging.getLogger(__name__)


@dataclass
class PotholeCluster:
    """A clustered false positive location (pothole/road anomaly)."""
    cluster_id: int
    centroid_lat: float
    centroid_lon: float
    radius_m: float
    fp_count: int
    first_seen: datetime
    last_seen: datetime
    avg_speed_kmh: float
    label: str = "Negative Class: Indian Road Anomaly"
    confidence: float = 0.9
    # For retraining
    event_ids: List[str] = None

    def __post_init__(self):
        if self.event_ids is None:
            self.event_ids = []

    def to_csv_row(self) -> Dict[str, Any]:
        """Convert to CSV row for model retraining."""
        return {
            "lat": round(self.centroid_lat, 7),
            "lon": round(self.centroid_lon, 7),
            "label": self.label,
            "confidence": self.confidence,
            "cluster_id": self.cluster_id,
            "fp_count": self.fp_count,
            "radius_m": round(self.radius_m, 1),
            "avg_speed_kmh": round(self.avg_speed_kmh, 1),
            "first_seen": self.first_seen.isoformat(),
            "last_seen": self.last_seen.isoformat(),
            "event_ids": ";".join(self.event_ids)
        }


class PotholeLabelingAgent:
    """
    Nightly batch agent that:
    1. Finds false positive crash alerts from the last N days
    2. Clusters their GPS locations using PostGIS DBSCAN
    3. Labels clusters as "Indian Road Anomaly" (negative class)
    4. Exports CSV for Model 1 (Crash Detector) retraining
    5. Triggers retraining pipeline via MQTT
    """

    def __init__(
        self,
        cluster_eps_meters: float = 10.0,       # DBSCAN epsilon: 10m clusters
        min_points: int = 3,                     # Min points per cluster
        lookback_days: int = 30,                 # How far back to scan
        min_fp_per_cluster: int = 2,             # Filter: at least 2 FPs per cluster
        max_cluster_radius_m: float = 25.0,      # Filter: ignore large clusters (road segments)
        output_dir: str = "./data/processed/pothole_labels",
        schedule_hour: int = 2,                  # Run at 02:00
        schedule_minute: int = 0
    ):
        self.cluster_eps = cluster_eps_meters / 1000.0  # PostGIS uses km
        self.min_points = min_points
        self.lookback_days = lookback_days
        self.min_fp_per_cluster = min_fp_per_cluster
        self.max_cluster_radius_m = max_cluster_radius_m
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.schedule_hour = schedule_hour
        self.schedule_minute = schedule_minute

        self.running = False
        self._scheduler_task: Optional[asyncio.Task] = None
        self._last_run_date: Optional[datetime] = None

    async def start(self):
        if self.running:
            return
        self.running = True
        self._scheduler_task = asyncio.create_task(self._scheduler_loop())
        logger.info(f"PotholeLabelingAgent started (daily at {self.schedule_hour:02d}:{self.schedule_minute:02d})")

    async def stop(self):
        self.running = False
        if self._scheduler_task:
            self._scheduler_task.cancel()
            try:
                await self._scheduler_task
            except asyncio.CancelledError:
                pass
        logger.info("PotholeLabelingAgent stopped")

    async def _scheduler_loop(self):
        """Run daily at scheduled time."""
        while self.running:
            now = datetime.utcnow()
            next_run = now.replace(hour=self.schedule_hour, minute=self.schedule_minute, second=0, microsecond=0)
            if next_run <= now:
                next_run += timedelta(days=1)

            wait_seconds = (next_run - now).total_seconds()
            logger.debug(f"PotholeLabelingAgent next run in {wait_seconds/3600:.1f} hours")

            try:
                await asyncio.sleep(wait_seconds)
                if self.running:
                    await self.run_nightly()
            except asyncio.CancelledError:
                break
            except Exception as e:
                logger.error(f"PotholeLabelingAgent scheduler error: {e}")
                await asyncio.sleep(60)  # Wait before retry

    async def run_nightly(self):
        """Main nightly job - can also be triggered manually."""
        if self._last_run_date and self._last_run_date.date() == datetime.utcnow().date():
            logger.warning("Nightly job already run today, skipping")
            return

        logger.info("=== Starting Pothole Auto-Labeling Nightly Job ===")
        start_time = datetime.utcnow()

        try:
            clusters = await self._find_and_cluster_false_positives()

            if clusters:
                csv_path = await self._export_csv(clusters)
                await self._trigger_retraining(csv_path, clusters)
                logger.info(f"Nightly job complete: {len(clusters)} clusters, CSV: {csv_path}")
            else:
                logger.info("No qualifying false positive clusters found")

            self._last_run_date = datetime.utcnow()
            elapsed = (datetime.utcnow() - start_time).total_seconds()
            logger.info(f"Nightly job finished in {elapsed:.1f}s")

        except Exception as e:
            logger.error(f"Nightly job failed: {e}")
            raise

    async def _find_and_cluster_false_positives(self) -> List[PotholeCluster]:
        """Query false positives and cluster with PostGIS."""
        async with AsyncSessionLocal() as db:
            # Step 1: Get false positive crash locations with telemetry
            fp_query = text("""
                WITH fp_events AS (
                    SELECT
                        ae.event_id,
                        ae.device_id,
                        ae.timestamp as alert_time,
                        ae.lat,
                        ae.lon,
                        tl.speed_kmh,
                        tl.heading_deg,
                        tl.timestamp as tel_time
                    FROM ers.alert_events ae
                    JOIN ers.telemetry_logs tl ON tl.device_id = ae.device_id
                    WHERE ae.is_false_positive = true
                      AND ae.model_1_crash_flag = true
                      AND ae.timestamp >= :cutoff
                      AND tl.crash_flag = true
                      AND tl.timestamp BETWEEN ae.timestamp - interval '5 seconds' AND ae.timestamp + interval '5 seconds'
                )
                SELECT * FROM fp_events
                ORDER BY alert_time DESC
            """)

            cutoff = datetime.utcnow() - timedelta(days=self.lookback_days)
            result = await db.execute(fp_query, {"cutoff": cutoff})
            fp_points = [dict(row._mapping) for row in result.all()]

            if len(fp_points) < self.min_points:
                logger.info(f"Only {len(fp_points)} false positives found, need {self.min_points}")
                return []

            logger.info(f"Found {len(fp_points)} false positive crash events")

            # Step 2: Create temp table and run ST_ClusterDBSCAN
            return await self._cluster_with_postgis(db, fp_points)

    async def _cluster_with_postgis(self, db: AsyncSession, fp_points: List[Dict]) -> List[PotholeCluster]:
        """Run PostGIS DBSCAN clustering on false positive points."""
        if not fp_points:
            return []

        # Insert into temp table
        insert_values = []
        for p in fp_points:
            insert_values.append(
                f"('{p['event_id']}', '{p['device_id']}', '{p['alert_time'].isoformat()}', "
                f"{p['lat']}, {p['lon']}, {p.get('speed_kmh', 0)})"
            )

        insert_sql = f"""
            CREATE TEMP TABLE temp_fp_points AS
            SELECT * FROM (VALUES {', '.join(insert_values)})
            AS v(event_id, device_id, alert_time, lat, lon, speed_kmh)
        """
        await db.execute(text(insert_sql))

        # Add geometry column
        await db.execute(text("""
            ALTER TABLE temp_fp_points
            ADD COLUMN geom geography(POINT, 4326);
            UPDATE temp_fp_points
            SET geom = ST_SetSRID(ST_MakePoint(lon, lat), 4326)::geography;
        """))

        # Run DBSCAN clustering
        cluster_sql = f"""
            WITH clustered AS (
                SELECT
                    *,
                    ST_ClusterDBSCAN(geom, eps => {self.cluster_eps}, minpoints => {self.min_points}) OVER () AS cluster_id
                FROM temp_fp_points
            )
            SELECT
                cluster_id,
                ST_Y(ST_Centroid(ST_Collect(geom))) as centroid_lat,
                ST_X(ST_Centroid(ST_Collect(geom))) as centroid_lon,
                COUNT(*) as fp_count,
                MAX(ST_Distance(geom, ST_Centroid(ST_Collect(geom)))) as max_radius_m,
                MIN(alert_time) as first_seen,
                MAX(alert_time) as last_seen,
                AVG(speed_kmh) as avg_speed_kmh,
                ARRAY_AGG(event_id) as event_ids
            FROM clustered
            WHERE cluster_id IS NOT NULL
            GROUP BY cluster_id
            HAVING COUNT(*) >= {self.min_fp_per_cluster}
            ORDER BY COUNT(*) DESC
        """

        result = await db.execute(text(cluster_sql))
        rows = result.all()

        clusters = []
        for row in rows:
            radius = float(row.max_radius_m) if row.max_radius_m else 0
            if radius > self.max_cluster_radius_m:
                logger.debug(f"Skipping cluster {row.cluster_id}: radius {radius:.1f}m > {self.max_cluster_radius_m}m")
                continue

            cluster = PotholeCluster(
                cluster_id=row.cluster_id,
                centroid_lat=float(row.centroid_lat),
                centroid_lon=float(row.centroid_lon),
                radius_m=radius,
                fp_count=row.fp_count,
                first_seen=row.first_seen,
                last_seen=row.last_seen,
                avg_speed_kmh=float(row.avg_speed_kmh) if row.avg_speed_kmh else 0,
                event_ids=list(row.event_ids) if row.event_ids else []
            )
            clusters.append(cluster)

        logger.info(f"PostGIS clustering found {len(clusters)} valid clusters")
        return clusters

    async def _export_csv(self, clusters: List[PotholeCluster]) -> Path:
        """Export clusters to CSV for Model 1 retraining."""
        timestamp = datetime.utcnow().strftime("%Y%m%d_%H%M%S")
        csv_path = self.output_dir / f"pothole_labels_{timestamp}.csv"

        # Write CSV
        fieldnames = [
            "lat", "lon", "label", "confidence", "cluster_id",
            "fp_count", "radius_m", "avg_speed_kmh",
            "first_seen", "last_seen", "event_ids"
        ]

        with open(csv_path, 'w', newline='') as f:
            writer = csv.DictWriter(f, fieldnames=fieldnames)
            writer.writeheader()
            for cluster in clusters:
                writer.writerow(cluster.to_csv_row())

        # Also create a manifest file with metadata
        manifest_path = self.output_dir / f"manifest_{timestamp}.json"
        import json
        manifest = {
            "generated_at": datetime.utcnow().isoformat() + "Z",
            "clusters_count": len(clusters),
            "total_fps": sum(c.fp_count for c in clusters),
            "lookback_days": self.lookback_days,
            "cluster_eps_m": self.cluster_eps * 1000,
            "min_points": self.min_points,
            "max_radius_m": self.max_cluster_radius_m,
            "csv_file": csv_path.name,
            "clusters": [asdict(c) for c in clusters]
        }
        with open(manifest_path, 'w') as f:
            json.dump(manifest, f, indent=2, default=str)

        logger.info(f"Exported {len(clusters)} clusters to {csv_path}")
        return csv_path

    async def _trigger_retraining(self, csv_path: Path, clusters: List[PotholeCluster]):
        """Trigger Model 1 retraining pipeline via MQTT."""
        mqtt = get_mqtt_client()
        if not mqtt or not mqtt.is_connected():
            logger.warning("MQTT not connected, skipping retraining trigger")
            return

        payload = {
            "event_type": "MODEL_RETRAINING_TRIGGER",
            "model": "crash_detector",
            "trigger": "pothole_auto_labeling",
            "csv_path": str(csv_path),
            "clusters_count": len(clusters),
            "total_negative_samples": sum(c.fp_count for c in clusters),
            "timestamp": datetime.utcnow().isoformat() + "Z",
            "source_agent": "pothole_labeling",
            "parameters": {
                "cluster_eps_m": self.cluster_eps * 1000,
                "min_points": self.min_points,
                "lookback_days": self.lookback_days
            }
        }

        mqtt.publish(TopicRouter.system_status("model_training"), payload, qos=1)
        logger.info(f"Published retraining trigger for {len(clusters)} clusters")

    async def run_manual(self) -> List[PotholeCluster]:
        """Manual trigger for testing."""
        logger.info("Manual trigger: running pothole labeling job")
        return await self._find_and_cluster_false_positives()


# Global instance
_pothole_agent: Optional[PotholeLabelingAgent] = None


def get_pothole_agent() -> PotholeLabelingAgent:
    global _pothole_agent
    if _pothole_agent is None:
        _pothole_agent = PotholeLabelingAgent()
    return _pothole_agent