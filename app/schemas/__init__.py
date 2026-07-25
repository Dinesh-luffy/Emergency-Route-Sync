"""
Pydantic schemas for API requests/responses.
"""
from datetime import datetime
from typing import Optional, List, Dict, Any
from pydantic import BaseModel, Field
from enum import Enum


class DeviceStatus(str, Enum):
    ACTIVE = "ACTIVE"
    INACTIVE = "INACTIVE"
    DEGRADED = "DEGRADED"
    REVOKED = "REVOKED"
    MAINTENANCE = "MAINTENANCE"


class AlertType(str, Enum):
    CRASH = "CRASH"
    MEDICAL_SOS = "MEDICAL_SOS"
    AMBULANCE_DISPATCH = "AMBULANCE_DISPATCH"
    MECHANICAL_FAILURE = "MECHANICAL_FAILURE"
    SPOOF_ATTEMPT = "SPOOF_ATTEMPT"


class AlertStatus(str, Enum):
    PENDING = "PENDING"
    VERIFIED = "VERIFIED"
    BROADCAST = "BROADCAST"
    SUPPRESSED = "SUPPRESSED"
    FALSE_POSITIVE = "FALSE_POSITIVE"
    RESOLVED = "RESOLVED"


class PriorityTier(int, Enum):
    TIER_1_AMBULANCE = 1
    TIER_2_CIVILIAN_CRASH = 2
    TIER_3_CIVILIAN_SOS = 3
    TIER_4_DRIVER_SOS = 4
    TIER_5_MECHANICAL = 5


# Device schemas
class DeviceBase(BaseModel):
    device_id: str
    fleet_id: Optional[int] = None
    vehicle_id: Optional[str] = None
    certificate_serial: Optional[str] = None
    status: DeviceStatus = DeviceStatus.INACTIVE
    trust_score: float = 0.5
    is_path_a_enabled: bool = True


class DeviceCreate(DeviceBase):
    pass


class DeviceUpdate(BaseModel):
    status: Optional[DeviceStatus] = None
    trust_score: Optional[float] = None
    is_path_a_enabled: Optional[bool] = None
    metadata_json: Optional[Dict[str, Any]] = None


class DeviceResponse(DeviceBase):
    id: int
    last_seen_at: Optional[datetime] = None
    created_at: datetime
    updated_at: Optional[datetime] = None

    class Config:
        from_attributes = True


# Fleet schemas
class FleetBase(BaseModel):
    name: str
    organization: Optional[str] = None
    contact_email: Optional[str] = None
    contact_phone: Optional[str] = None


class FleetCreate(FleetBase):
    pass


class FleetResponse(FleetBase):
    id: int
    is_active: bool
    created_at: datetime
    updated_at: Optional[datetime] = None

    class Config:
        from_attributes = True


# Hospital schemas
class HospitalBase(BaseModel):
    external_id: Optional[str] = None
    name: str
    address: Optional[str] = None
    phone: Optional[str] = None
    hospital_type: Optional[str] = None
    lat: float
    lon: float
    has_er: bool = True
    has_trauma_center: bool = False
    has_cardiac_unit: bool = False
    has_maternity: bool = False
    accepts_ambulance: bool = True


class HospitalCreate(HospitalBase):
    pass


class HospitalResponse(HospitalBase):
    id: int
    is_active: bool
    created_at: datetime
    updated_at: Optional[datetime] = None

    class Config:
        from_attributes = True


# Telemetry schemas
class TelemetryBase(BaseModel):
    device_id: int
    timestamp: datetime
    lat: float
    lon: float
    speed_kmh: float
    heading_deg: float
    altitude_m: Optional[float] = None
    accel_x: Optional[float] = None
    accel_y: Optional[float] = None
    accel_z: Optional[float] = None
    gyro_x: Optional[float] = None
    gyro_y: Optional[float] = None
    gyro_z: Optional[float] = None
    crash_flag: bool = False
    spoof_flag: bool = False
    sos_active: bool = False
    sos_features_json: Optional[Dict[str, Any]] = None
    raw_payload_json: Optional[Dict[str, Any]] = None


class TelemetryCreate(TelemetryBase):
    pass


class TelemetryResponse(TelemetryBase):
    id: int
    created_at: datetime

    class Config:
        from_attributes = True


# Alert schemas
class AlertBase(BaseModel):
    event_id: str
    device_id: int
    target_hospital_id: Optional[int] = None
    alert_type: AlertType
    arbitration_tier: Optional[PriorityTier] = None
    status: AlertStatus = AlertStatus.PENDING
    trust_score: Optional[float] = None
    heading_to_hospital_deg: Optional[float] = None
    kinematic_urgency_score: Optional[float] = None
    final_confidence_score: Optional[float] = None
    model_1_crash_flag: bool = False
    model_2_spoof_flag: bool = False
    lat: float
    lon: float
    geohash: Optional[str] = None
    route_json: Optional[Dict[str, Any]] = None
    direction: Optional[str] = None
    eta_seconds: Optional[float] = None
    severity: Optional[float] = None
    arbitration_score: Optional[float] = None
    wait_time_seconds: float = 0.0
    is_granted: bool = False
    is_false_positive: bool = False
    raw_data_json: Optional[Dict[str, Any]] = None


class AlertCreate(AlertBase):
    pass


class AlertResponse(AlertBase):
    id: int
    timestamp: datetime
    granted_at: Optional[datetime] = None
    resolved_at: Optional[datetime] = None
    created_at: datetime
    updated_at: Optional[datetime] = None

    class Config:
        from_attributes = True


# Trust Score schemas
class TrustScoreFactors(BaseModel):
    registration: Optional[str] = None
    account_age: Optional[str] = None
    genuine_sos: Optional[str] = None
    false_sos: Optional[str] = None
    unconfirmed: Optional[str] = None
    hospital_arrival: Optional[str] = None
    frequency: Optional[str] = None


class TrustScoreResponse(BaseModel):
    trust_score: float
    level: str  # high, medium, low, untrusted
    factors: TrustScoreFactors
    sos_count_30d: int
    sos_count_90d: int


# Arbitration schemas
class EmergencyRequestCreate(BaseModel):
    request_id: str
    vehicle_id: str
    tier: PriorityTier
    timestamp: float
    confidence: float
    route: List[str]
    direction: str
    eta: float
    severity: float = 0.0
    is_sos_request: bool = False


class ArbitrationDecision(BaseModel):
    granted: List[str]  # vehicle_ids
    delayed: List[str]
    suppressed: List[str]
    primary_direction: Optional[str]
    timestamp: float


# Circuit Breaker schemas
class CircuitBreakerStatus(BaseModel):
    device_id: str
    state: str  # NORMAL, MONITORING, DEGRADED
    false_positive_count_30d: int
    path_a_enabled: bool
    monitoring_since: Optional[float] = None
    pending_crash: bool


class DeviceResetRequest(BaseModel):
    operator_id: str


# MQTT/Telemetry ingestion schemas
class TelemetryIngest(BaseModel):
    device_id: str
    timestamp: float
    lat: float
    lon: float
    speed_kmh: float
    heading_deg: float
    imu_data: Optional[List[List[float]]] = None
    model_1_crash_flag: bool = False
    model_2_spoof_flag: bool = False
    sos_active: bool = False
    sos_features: Optional[Dict[str, Any]] = None
    device_status: str = "ACTIVE"


class SOSFeatures(BaseModel):
    trust_score: float = 0.5
    heading_to_hospital_deg: float = 180.0
    kinematic_urgency_score: float = 0.0
    speed_kmh: float = 0.0
    speed_vs_traffic_ratio: float = 1.0
    aggressive_driving_score: float = 0.0
    heart_rate: Optional[float] = None
    hrv_rmssd: Optional[float] = None
    skin_conductance: Optional[float] = None
    registration_match: bool = False
    claimed_condition: Optional[str] = None


class TrustScoreResult(BaseModel):
    path: str
    final_score: float
    is_genuine: bool
    instant_broadcast: bool
    suppressed: bool
    arbitration_required: bool
    suppression_reason: Optional[str] = None
    components: Dict[str, float]
    details: Dict[str, Any]


# Health/Status
class HealthResponse(BaseModel):
    status: str
    timestamp: float
    version: str
    mqtt_connected: bool
    services: Dict[str, str]


class ServiceStatus(BaseModel):
    service: str
    status: str
    details: Optional[Dict[str, Any]] = None