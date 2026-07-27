# Emergency Route Sync - Core Configuration
from functools import lru_cache
from pydantic_settings import BaseSettings
from pydantic import Field
from typing import Optional


class Settings(BaseSettings):
    # Application
    APP_NAME: str = "Emergency Route Sync"
    APP_VERSION: str = "1.6.0"
    ENVIRONMENT: str = "development"
    DEBUG: bool = True
    LOG_LEVEL: str = "INFO"

    # Database
    DATABASE_URL: str = Field(
        default="postgresql+asyncpg://ers_user:ers_password@localhost:5432/emergency_route_sync",
        description="PostgreSQL async connection string"
    )
    DATABASE_POOL_SIZE: int = 10
    DATABASE_MAX_OVERFLOW: int = 20

    # MQTT
    MQTT_BROKER_HOST: str = "localhost"
    MQTT_BROKER_PORT: int = 1883
    MQTT_USERNAME: Optional[str] = None
    MQTT_PASSWORD: Optional[str] = None
    MQTT_CLIENT_ID: str = "ers-backend"
    MQTT_KEEPALIVE: int = 60

    # MQTT Topics (per spec)
    MQTT_TELEMETRY_TOPIC: str = "device/{device_id}/telemetry"
    MQTT_ALERT_TOPIC: str = "alerts/{geohash}"
    MQTT_COMMAND_TOPIC: str = "device/{device_id}/command"

    # Geospatial
    DEFAULT_CITY: str = "Hyderabad, India"
    DEFAULT_CENTER_LAT: float = 17.3850
    DEFAULT_CENTER_LON: float = 78.4867
    ALERT_RADIUS_KM: float = 2.0
    HOSPITAL_SEARCH_RADIUS_KM: float = 10.0

    # Trust Scorer (Path B thresholds)
    TRUST_SCORE_THRESHOLD: float = 0.7
    HEADING_DEVIATION_THRESHOLD: float = 30.0  # degrees
    MIN_EMERGENCY_SPEED_KMH: float = 60.0
    TRUST_DECAY_THRESHOLD: float = 0.1

    # Arbitration
    ARBITRATION_AGING_FACTOR: float = 1.0  # points per second
    STARVATION_TIMEOUT_SECONDS: int = 60
    FALSE_POSITIVE_WINDOW_SECONDS: int = 60
    MAX_FALSE_POSITIVES_30_DAYS: int = 3

    # Device Status
    DEVICE_DEGRADED_THRESHOLD: int = 3  # false positives in 30 days

    # PKI
    CA_CERT_PATH: str = "./pki/ca.crt"
    CA_KEY_PATH: str = "./pki/ca.key"

    # Model Paths
    CRASH_DETECTOR_MODEL_PATH: str = "./models/crash_detector/saved_model"
    MISBEHAVIOR_DETECTOR_MODEL_PATH: str = "./models/misbehavior_detector/saved_model"
    SOS_SCORER_MODEL_PATH: str = "./models/sos_scorer/saved_model"

    # Agent Settings
    # Corridor Dynamics Agent
    CORRIDOR_AGENT_INTERVAL_SECONDS: int = 2
    CORRIDOR_MIN_RADIUS_M: int = 300
    CORRIDOR_MAX_RADIUS_M: int = 3000

    # Telematics Audit Agent
    TELEMATICS_AUDIT_WINDOW_SECONDS: int = 60
    TELEMATICS_AUDIT_SAMPLE_RATE_HZ: int = 50

    # Pothole Labeling Agent
    POTHOLE_CLUSTER_EPS_METERS: float = 10.0
    POTHOLE_CLUSTER_MIN_POINTS: int = 3
    POTHOLE_LOOKBACK_DAYS: int = 30
    POTHOLE_OUTPUT_DIR: str = "./data/processed/pothole_labels"

    # Hospital Webhook
    HOSPITAL_WEBHOOK_URL: Optional[str] = None

    class Config:
        env_file = ".env"
        env_file_encoding = "utf-8"
        case_sensitive = True


@lru_cache()
def get_settings() -> Settings:
    return Settings()

# Export for convenience
settings = get_settings()