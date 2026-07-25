# Emergency Route Sync - Database Models
from datetime import datetime
from enum import Enum as PyEnum
from typing import Optional, List
from sqlalchemy import (
    Column, Integer, String, Float, Boolean, DateTime, ForeignKey, Index, Text, Enum, JSON, func
)
from sqlalchemy.orm import relationship, declared_attr
from geoalchemy2 import Geometry, Geography
from geoalchemy2.functions import ST_DWithin, ST_Distance
from app.db.database import Base


class DeviceStatus(str, PyEnum):
    ACTIVE = "ACTIVE"
    INACTIVE = "INACTIVE"
    DEGRADED = "DEGRADED"
    REVOKED = "REVOKED"
    MAINTENANCE = "MAINTENANCE"


class AlertType(str, PyEnum):
    CRASH = "CRASH"
    MEDICAL_SOS = "MEDICAL_SOS"
    AMBULANCE_DISPATCH = "AMBULANCE_DISPATCH"
    MECHANICAL_FAILURE = "MECHANICAL_FAILURE"
    SPOOF_ATTEMPT = "SPOOF_ATTEMPT"


class AlertStatus(str, PyEnum):
    PENDING = "PENDING"
    VERIFIED = "VERIFIED"
    BROADCAST = "BROADCAST"
    SUPPRESSED = "SUPPRESSED"
    FALSE_POSITIVE = "FALSE_POSITIVE"
    RESOLVED = "RESOLVED"


class ArbitrationTier(int, PyEnum):
    TIER_1_AMBULANCE = 1
    TIER_2_CIVILIAN_CRASH = 2
    TIER_3_CIVILIAN_SOS = 3
    TIER_4_DRIVER_SOS = 4
    TIER_5_MECHANICAL = 5


class Fleet(Base):
    __tablename__ = "fleets"
    __table_args__ = {"schema": "ers"}

    id = Column(Integer, primary_key=True, index=True)
    name = Column(String(100), nullable=False, unique=True, index=True)
    organization = Column(String(200))
    contact_email = Column(String(200))
    contact_phone = Column(String(50))
    is_active = Column(Boolean, default=True)
    created_at = Column(DateTime(timezone=True), server_default=func.now())
    updated_at = Column(DateTime(timezone=True), onupdate=func.now())

    # Relationships
    devices = relationship("Device", back_populates="fleet", lazy="dynamic")


class Device(Base):
    __tablename__ = "devices"
    __table_args__ = (
        Index("ix_devices_fleet_id", "fleet_id"),
        Index("ix_devices_status", "status"),
        Index("ix_devices_last_seen", "last_seen_at"),
        {"schema": "ers"}
    )

    id = Column(Integer, primary_key=True, index=True)
    device_id = Column(String(64), nullable=False, unique=True, index=True)
    fleet_id = Column(Integer, ForeignKey("ers.fleets.id"), nullable=True, index=True)
    vehicle_id = Column(String(64), nullable=True, index=True)  # License plate or VIN

    # Certificate info
    certificate_serial = Column(String(128), nullable=True, unique=True)
    certificate_issued_at = Column(DateTime(timezone=True), nullable=True)
    certificate_expires_at = Column(DateTime(timezone=True), nullable=True)

    # Status
    status = Column(Enum(DeviceStatus), default=DeviceStatus.INACTIVE, nullable=False, index=True)
    last_seen_at = Column(DateTime(timezone=True), nullable=True, index=True)

    # Trust & circuit breaker
    trust_score = Column(Float, default=0.5, nullable=False)
    false_positive_count = Column(Integer, default=0, nullable=False)
    false_positive_window_start = Column(DateTime(timezone=True), nullable=True)
    is_path_a_enabled = Column(Boolean, default=True, nullable=False)

    # Metadata
    metadata_json = Column(JSON, nullable=True)
    created_at = Column(DateTime(timezone=True), server_default=func.now())
    updated_at = Column(DateTime(timezone=True), onupdate=func.now())

    # Relationships
    fleet = relationship("Fleet", back_populates="devices")
    telemetry = relationship("TelemetryLog", back_populates="device", lazy="dynamic")
    alerts = relationship("AlertEvent", back_populates="device", lazy="dynamic")


class Hospital(Base):
    __tablename__ = "hospitals"
    __table_args__ = (
        Index("ix_hospitals_location", "location", postgresql_using="gist"),
        Index("ix_hospitals_is_active", "is_active"),
        {"schema": "ers"}
    )

    id = Column(Integer, primary_key=True, index=True)
    external_id = Column(String(64), nullable=True, unique=True)  # OSM ID
    name = Column(String(200), nullable=False)
    address = Column(Text, nullable=True)
    phone = Column(String(50), nullable=True)
    hospital_type = Column(String(50), nullable=True)  # general, trauma, cardiac, maternity, etc.

    # PostGIS geography point (SRID 4326 = WGS84)
    location = Column(Geography(geometry_type='POINT', srid=4326), nullable=False, index=True)

    # Capabilities
    has_er = Column(Boolean, default=True)
    has_trauma_center = Column(Boolean, default=False)
    has_cardiac_unit = Column(Boolean, default=False)
    has_maternity = Column(Boolean, default=False)
    accepts_ambulance = Column(Boolean, default=True)

    is_active = Column(Boolean, default=True, nullable=False)
    created_at = Column(DateTime(timezone=True), server_default=func.now())
    updated_at = Column(DateTime(timezone=True), onupdate=func.now())

    # Relationships
    alert_destinations = relationship("AlertEvent", back_populates="target_hospital", lazy="dynamic")


class TelemetryLog(Base):
    __tablename__ = "telemetry_logs"
    __table_args__ = (
        Index("ix_telemetry_device_time", "device_id", "timestamp"),
        Index("ix_telemetry_timestamp", "timestamp"),
        Index("ix_telemetry_location", "location", postgresql_using="gist"),
        {"schema": "ers"}
    )

    id = Column(Integer, primary_key=True, index=True)
    device_id = Column(Integer, ForeignKey("ers.devices.id"), nullable=False, index=True)
    timestamp = Column(DateTime(timezone=True), nullable=False, index=True)

    # GPS
    location = Column(Geography(geometry_type='POINT', srid=4326), nullable=False)
    lat = Column(Float, nullable=False)
    lon = Column(Float, nullable=False)
    speed_kmh = Column(Float, nullable=False)
    heading_deg = Column(Float, nullable=False)
    altitude_m = Column(Float, nullable=True)

    # IMU
    accel_x = Column(Float, nullable=True)
    accel_y = Column(Float, nullable=True)
    accel_z = Column(Float, nullable=True)
    gyro_x = Column(Float, nullable=True)
    gyro_y = Column(Float, nullable=True)
    gyro_z = Column(Float, nullable=True)

    # Flags
    crash_flag = Column(Boolean, default=False, nullable=False)
    spoof_flag = Column(Boolean, default=False, nullable=False)
    sos_active = Column(Boolean, default=False, nullable=False)

    # SOS features (if active)
    sos_features_json = Column(JSON, nullable=True)

    # Raw payload for debugging
    raw_payload_json = Column(JSON, nullable=True)

    created_at = Column(DateTime(timezone=True), server_default=func.now())

    # Relationships
    device = relationship("Device", back_populates="telemetry")


class AlertEvent(Base):
    __tablename__ = "alert_events"
    __table_args__ = (
        Index("ix_alert_device_time", "device_id", "timestamp"),
        Index("ix_alert_status", "status"),
        Index("ix_alert_type", "alert_type"),
        Index("ix_alert_tier", "arbitration_tier"),
        Index("ix_alert_location", "location", postgresql_using="gist"),
        Index("ix_alert_geohash", "geohash"),
        {"schema": "ers"}
    )

    id = Column(Integer, primary_key=True, index=True)
    event_id = Column(String(64), nullable=False, unique=True, index=True)
    device_id = Column(Integer, ForeignKey("ers.devices.id"), nullable=False, index=True)
    target_hospital_id = Column(Integer, ForeignKey("ers.hospitals.id"), nullable=True, index=True)
    timestamp = Column(DateTime(timezone=True), nullable=False, index=True)

    # Alert classification
    alert_type = Column(Enum(AlertType), nullable=False, index=True)
    arbitration_tier = Column(Enum(ArbitrationTier), nullable=True, index=True)
    status = Column(Enum(AlertStatus), default=AlertStatus.PENDING, nullable=False, index=True)

    # Scoring
    trust_score = Column(Float, nullable=True)
    heading_to_hospital_deg = Column(Float, nullable=True)
    kinematic_urgency_score = Column(Float, nullable=True)
    final_confidence_score = Column(Float, nullable=True)
    model_1_crash_flag = Column(Boolean, default=False, nullable=False)
    model_2_spoof_flag = Column(Boolean, default=False, nullable=False)

    # Geospatial
    location = Column(Geography(geometry_type='POINT', srid=4326), nullable=False)
    lat = Column(Float, nullable=False)
    lon = Column(Float, nullable=False)
    geohash = Column(String(12), nullable=True, index=True)  # For MQTT topic routing

    # Routing
    route_json = Column(JSON, nullable=True)  # List of road segment IDs
    direction = Column(String(10), nullable=True)
    eta_seconds = Column(Float, nullable=True)
    severity = Column(Float, nullable=True)  # 0-10 for ambulances

    # Arbitration
    arbitration_score = Column(Float, nullable=True)
    wait_time_seconds = Column(Float, default=0.0, nullable=False)
    is_granted = Column(Boolean, default=False, nullable=False)
    granted_at = Column(DateTime(timezone=True), nullable=True)

    # Circuit breaker
    is_false_positive = Column(Boolean, default=False, nullable=False)
    false_positive_reason = Column(Text, nullable=True)

    # Resolution
    resolved_at = Column(DateTime(timezone=True), nullable=True)
    resolution_notes = Column(Text, nullable=True)

    # Raw data for audit
    raw_data_json = Column(JSON, nullable=True)

    created_at = Column(DateTime(timezone=True), server_default=func.now())
    updated_at = Column(DateTime(timezone=True), onupdate=func.now())

    # Relationships
    device = relationship("Device", back_populates="alerts")
    target_hospital = relationship("Hospital", back_populates="alert_destinations")


class DeviceTrustHistory(Base):
    __tablename__ = "device_trust_history"
    __table_args__ = (
        Index("ix_trust_device_time", "device_id", "timestamp"),
        {"schema": "ers"}
    )

    id = Column(Integer, primary_key=True, index=True)
    device_id = Column(Integer, ForeignKey("ers.devices.id"), nullable=False, index=True)
    timestamp = Column(DateTime(timezone=True), nullable=False, index=True)

    # Trust score at this point
    trust_score = Column(Float, nullable=False)
    previous_score = Column(Float, nullable=True)
    change_reason = Column(String(100), nullable=False)  # GENUINE_SOS, FALSE_POSITIVE, DECAY, MANUAL_RESET

    # Context
    alert_event_id = Column(Integer, ForeignKey("ers.alert_events.id"), nullable=True)
    metadata_json = Column(JSON, nullable=True)

    created_at = Column(DateTime(timezone=True), server_default=func.now())


class ArbitrationLog(Base):
    __tablename__ = "arbitration_logs"
    __table_args__ = (
        Index("ix_arbitration_time", "timestamp"),
        Index("ix_arbitration_request_id", "request_id"),
        {"schema": "ers"}
    )

    id = Column(Integer, primary_key=True, index=True)
    request_id = Column(String(64), nullable=False, index=True)
    timestamp = Column(DateTime(timezone=True), nullable=False, index=True)

    # Request details
    vehicle_id = Column(String(64), nullable=False)
    tier = Column(Integer, nullable=False)
    confidence = Column(Float, nullable=False)
    direction = Column(String(10), nullable=True)
    route_json = Column(JSON, nullable=True)

    # Decision
    decision = Column(String(20), nullable=False)  # GRANTED, DELAYED, REJECTED
    priority_score = Column(Float, nullable=False)
    aging_bonus = Column(Float, default=0.0, nullable=False)
    conflicting_requests_json = Column(JSON, nullable=True)  # Other request IDs

    # Timing
    wait_time_seconds = Column(Float, default=0.0, nullable=False)

    created_at = Column(DateTime(timezone=True), server_default=func.now())