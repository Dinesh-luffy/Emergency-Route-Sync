"""
Authentication module for Emergency Route Sync.
Provides JWT and API Key authentication for device ingestion endpoints.
"""
import hashlib
import hmac
import secrets
import time
from datetime import datetime, timedelta
from typing import Optional, Dict, Any

from fastapi import HTTPException, Security, Depends
from fastapi.security import APIKeyHeader, HTTPBearer, HTTPAuthorizationCredentials
from jose import jwt, JWTError
from pydantic import BaseModel

from app.core.config import settings


# Security schemes
API_KEY_HEADER = APIKeyHeader(name="X-API-Key", auto_error=False)
HTTP_BEARER = HTTPBearer(auto_error=False)

# JWT settings
JWT_SECRET = getattr(settings, 'JWT_SECRET', 'change-this-in-production-use-strong-secret')
JWT_ALGORITHM = "HS256"
JWT_EXPIRY_HOURS = 24

# API Key prefix
API_KEY_PREFIX = "ers_"


class DeviceCredentials(BaseModel):
    """Device authentication credentials."""
    device_id: str
    api_key: Optional[str] = None
    jwt_token: Optional[str] = None


class TokenData(BaseModel):
    """JWT token payload."""
    device_id: str
    exp: int
    iat: int
    permissions: list = []


class DeviceAuth(BaseModel):
    """Authenticated device information."""
    device_id: str
    permissions: list
    auth_method: str  # "api_key" or "jwt"


def generate_api_key(device_id: str) -> str:
    """Generate a secure API key for a device."""
    random_part = secrets.token_urlsafe(32)
    return f"{API_KEY_PREFIX}{device_id}_{random_part}"


def hash_api_key(api_key: str) -> str:
    """Hash API key for storage."""
    return hashlib.sha256(api_key.encode()).hexdigest()


def verify_api_key(provided_key: str, stored_hash: str) -> bool:
    """Verify API key against stored hash."""
    return hmac.compare_digest(hash_api_key(provided_key), stored_hash)


def create_jwt_token(device_id: str, permissions: list = None, expires_hours: int = JWT_EXPIRY_HOURS) -> str:
    """Create JWT token for device."""
    now = int(time.time())
    payload = {
        "device_id": device_id,
        "iat": now,
        "exp": now + (expires_hours * 3600),
        "permissions": permissions or ["ingest:telemetry"],
    }
    return jwt.encode(payload, JWT_SECRET, algorithm=JWT_ALGORITHM)


def decode_jwt_token(token: str) -> Optional[TokenData]:
    """Decode and validate JWT token."""
    try:
        payload = jwt.decode(token, JWT_SECRET, algorithms=[JWT_ALGORITHM])
        return TokenData(**payload)
    except JWTError:
        return None


# In-memory device registry (replace with database in production)
# Format: {device_id: {api_key_hash, permissions, created_at, last_seen}}
_device_registry: Dict[str, Dict[str, Any]] = {}


def register_device(device_id: str, permissions: list = None) -> str:
    """Register a new device and return its API key."""
    api_key = generate_api_key(device_id)
    _device_registry[device_id] = {
        "api_key_hash": hash_api_key(api_key),
        "permissions": permissions or ["ingest:telemetry"],
        "created_at": time.time(),
        "last_seen": None,
    }
    return api_key


def get_device(device_id: str) -> Optional[Dict[str, Any]]:
    """Get device info from registry."""
    return _device_registry.get(device_id)


def update_device_last_seen(device_id: str):
    """Update device last seen timestamp."""
    if device_id in _device_registry:
        _device_registry[device_id]["last_seen"] = time.time()


def has_permission(device_id: str, permission: str) -> bool:
    """Check if device has a specific permission."""
    device = _device_registry.get(device_id)
    if not device:
        return False
    return permission in device.get("permissions", [])


async def authenticate_device(
    api_key: Optional[str] = Security(API_KEY_HEADER),
    credentials: Optional[HTTPAuthorizationCredentials] = Security(HTTP_BEARER),
) -> DeviceAuth:
    """
    Authenticate device via API Key (X-API-Key header) or JWT (Authorization: Bearer).
    """
    device_id = None
    auth_method = None
    permissions = []

    # Try API Key first
    if api_key:
        for device_id, info in _device_registry.items():
            if verify_api_key(api_key, info["api_key_hash"]):
                auth_method = "api_key"
                permissions = info.get("permissions", [])
                update_device_last_seen(device_id)
                break

    # Try JWT Bearer token
    if not device_id and credentials:
        token_data = decode_jwt_token(credentials.credentials)
        if token_data:
            device_id = token_data.device_id
            auth_method = "jwt"
            permissions = token_data.permissions
            update_device_last_seen(device_id)

    if not device_id:
        raise HTTPException(
            status_code=401,
            detail="Invalid authentication credentials",
            headers={"WWW-Authenticate": "Bearer, ApiKey"},
        )

    return DeviceAuth(
        device_id=device_id,
        permissions=permissions,
        auth_method=auth_method,
    )


async def require_permission(
    permission: str,
    auth: DeviceAuth = Depends(authenticate_device),
) -> DeviceAuth:
    """Dependency to require a specific permission."""
    if permission not in auth.permissions:
        raise HTTPException(
            status_code=403,
            detail=f"Permission '{permission}' required",
        )
    return auth


# Convenience dependencies
async def require_ingest_permission(auth: DeviceAuth = Depends(require_permission("ingest:telemetry"))) -> DeviceAuth:
    return auth


# Utility functions
def get_all_devices() -> Dict[str, Dict]:
    """Get all registered devices (admin only)."""
    return {
        device_id: {
            "permissions": info["permissions"],
            "created_at": datetime.fromtimestamp(info["created_at"]).isoformat(),
            "last_seen": datetime.fromtimestamp(info["last_seen"]).isoformat() if info["last_seen"] else None,
        }
        for device_id, info in _device_registry.items()
    }


def revoke_device(device_id: str) -> bool:
    """Revoke device access."""
    if device_id in _device_registry:
        del _device_registry[device_id]
        return True
    return False


# Pre-register demo devices on module load
def _register_demo_devices():
    """Register demo devices for development."""
    demo_devices = [
        ("VEH-A", ["ingest:telemetry"]),
        ("VEH-B", ["ingest:telemetry"]),
        ("VEH-C", ["ingest:telemetry"]),
        ("VEH-D", ["ingest:telemetry"]),
        ("AMB-001", ["ingest:telemetry", "admin:alert"]),
        ("RSU-001", ["ingest:telemetry", "admin:arbitration"]),
    ]
    for device_id, perms in demo_devices:
        if device_id not in _device_registry:
            register_device(device_id, perms)


_register_demo_devices()