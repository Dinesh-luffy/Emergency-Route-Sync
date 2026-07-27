"""
Authentication & Authorization for Emergency Route Sync.

Provides JWT-based API key authentication for device telemetry ingestion.
"""
import hashlib
import hmac
import logging
import time
from dataclasses import dataclass
from typing import Optional

from fastapi import Depends, HTTPException, Header, Request
from fastapi.security import APIKeyHeader
from jose import JWTError, jwt

from app.core.config import settings

logger = logging.getLogger(__name__)

# API Key header
API_KEY_HEADER = APIKeyHeader(name="X-API-Key", auto_error=False)

# JWT settings
JWT_SECRET = getattr(settings, "JWT_SECRET", "emergency-route-sync-secret-change-in-production")
JWT_ALGORITHM = "HS256"
JWT_EXPIRATION_HOURS = 24


@dataclass
class DeviceAuth:
    """Authenticated device information."""
    device_id: str
    api_key: str
    fleet_id: Optional[int] = None
    permissions: list = None

    def __post_init__(self):
        if self.permissions is None:
            self.permissions = ["ingest:telemetry"]


class AuthService:
    """
    Service for managing device authentication.

    In production, this would connect to a database of registered devices.
    For now, it uses a simple in-memory store with JWT tokens.
    """

    def __init__(self):
        self.devices = {}  # device_id -> {api_key_hash, fleet_id, permissions}

    def register_device(
        self,
        device_id: str,
        api_key: Optional[str] = None,
        fleet_id: Optional[int] = None,
        permissions: list = None,
    ) -> dict:
        """
        Register a new device and generate API key.

        Returns:
            dict with device_id, api_key, and jwt_token
        """
        if device_id in self.devices:
            raise HTTPException(409, f"Device {device_id} already registered")

        if not api_key:
            api_key = self._generate_api_key()

        api_key_hash = self._hash_api_key(api_key)

        self.devices[device_id] = {
            "api_key_hash": api_key_hash,
            "fleet_id": fleet_id,
            "permissions": permissions or ["ingest:telemetry"],
            "created_at": time.time(),
        }

        # Generate JWT token
        token = self._create_jwt(device_id, fleet_id)

        return {
            "device_id": device_id,
            "api_key": api_key,
            "jwt_token": token,
        }

    def verify_api_key(self, device_id: str, api_key: str) -> bool:
        """Verify API key for a device."""
        if device_id not in self.devices:
            return False
        expected_hash = self.devices[device_id]["api_key_hash"]
        return hmac.compare_digest(self._hash_api_key(api_key), expected_hash)

    def verify_jwt(self, token: str) -> Optional[DeviceAuth]:
        """Verify JWT token and return DeviceAuth."""
        try:
            payload = jwt.decode(token, JWT_SECRET, algorithms=[JWT_ALGORITHM])
            device_id = payload.get("sub")
            if device_id and device_id in self.devices:
                device_info = self.devices[device_id]
                return DeviceAuth(
                    device_id=device_id,
                    api_key="",
                    fleet_id=device_info.get("fleet_id"),
                    permissions=device_info.get("permissions", ["ingest:telemetry"]),
                )
        except JWTError:
            pass
        return None

    def get_device(self, device_id: str) -> Optional[dict]:
        """Get device info."""
        return self.devices.get(device_id)

    def revoke_device(self, device_id: str) -> bool:
        """Revoke device access."""
        if device_id in self.devices:
            del self.devices[device_id]
            return True
        return False

    def _generate_api_key(self) -> str:
        """Generate a secure API key."""
        return "ers_" + hashlib.sha256(f"{time.time()}{device_id}".encode()).hexdigest()[:32]

    def _hash_api_key(self, api_key: str) -> str:
        """Hash API key for storage."""
        return hashlib.sha256(api_key.encode()).hexdigest()

    def _create_jwt(self, device_id: str, fleet_id: Optional[int] = None) -> str:
        """Create JWT token for device."""
        payload = {
            "sub": device_id,
            "fleet_id": fleet_id,
            "iat": int(time.time()),
            "exp": int(time.time()) + JWT_EXPIRATION_HOURS * 3600,
        }
        return jwt.encode(payload, JWT_SECRET, algorithm=JWT_ALGORITHM)


# Global auth service instance
_auth_service: Optional[AuthService] = None


def get_auth_service() -> AuthService:
    """Get global auth service instance."""
    global _auth_service
    if _auth_service is None:
        _auth_service = AuthService()
    return _auth_service


async def require_ingest_permission(
    request: Request,
    api_key: Optional[str] = Depends(API_KEY_HEADER),
    authorization: Optional[str] = Header(None),
) -> DeviceAuth:
    """
    Dependency to require ingest:telemetry permission.

    Accepts authentication via:
    1. X-API-Key header
    2. Authorization: Bearer <jwt_token> header
    """
    auth_service = get_auth_service()
    device_id = None

    # Try JWT first
    if authorization and authorization.startswith("Bearer "):
        token = authorization[7:]
        auth = auth_service.verify_jwt(token)
        if auth:
            return auth

    # Try API Key
    if api_key:
        # Extract device_id from request body or query params
        # For simplicity, we'll check all devices (in production, use a lookup)
        for dev_id, dev_info in auth_service.devices.items():
            if hmac.compare_digest(
                auth_service._hash_api_key(api_key),
                dev_info["api_key_hash"]
            ):
                return DeviceAuth(
                    device_id=dev_id,
                    api_key=api_key,
                    fleet_id=dev_info.get("fleet_id"),
                    permissions=dev_info.get("permissions", ["ingest:telemetry"]),
                )

    # No valid auth found
    raise HTTPException(
        status_code=401,
        detail="Invalid authentication. Provide X-API-Key or Authorization: Bearer <token>",
        headers={"WWW-Authenticate": "Bearer"},
    )


async def require_admin_permission(
    request: Request,
    authorization: Optional[str] = Header(None),
) -> DeviceAuth:
    """Dependency to require admin permission (for management endpoints)."""
    auth_service = get_auth_service()

    if authorization and authorization.startswith("Bearer "):
        token = authorization[7:]
        auth = auth_service.verify_jwt(token)
        if auth and "admin" in auth.permissions:
            return auth

    raise HTTPException(403, "Admin permission required")


# For backwards compatibility with existing code
def get_current_device(
    request: Request,
    api_key: Optional[str] = Depends(API_KEY_HEADER),
    authorization: Optional[str] = Header(None),
) -> DeviceAuth:
    """Legacy function - use require_ingest_permission instead."""
    return require_ingest_permission(request, api_key, authorization)


# Initialize with some default devices for testing
def init_default_devices():
    """Initialize default devices for testing."""
    auth_service = get_auth_service()

    # Only add if not already present
    if "TEST-001" not in auth_service.devices:
        auth_service.register_device("TEST-001", fleet_id=1)

    if "AMB-001" not in auth_service.devices:
        auth_service.register_device("AMB-001", fleet_id=1, permissions=["ingest:telemetry", "alert:broadcast"])

    if "RSU-001" not in auth_service.devices:
        auth_service.register_device("RSU-001", fleet_id=1, permissions=["ingest:telemetry", "corridor:manage"])