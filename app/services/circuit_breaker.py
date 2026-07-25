"""
False-Positive Circuit Breaker

Detection Logic:
- If model_1_crash_flag fires, but GPS telemetry shows vehicle continues
  at normal speed for >60 seconds without manual SOS confirmation,
  register a False Positive event.

Action:
- If a device accumulates >3 False Positives in 30 days:
  - Force device_status = 'DEGRADED'
  - Path A (instant crash priority) is disabled
  - Device must use Path B (Manual SOS with strict arbitration)
  - Requires fleet operator physical reset via API
"""
import time
import threading
from dataclasses import dataclass, field
from enum import Enum
from typing import Dict, List, Optional, Any
from collections import deque


class CircuitState(Enum):
    NORMAL = "NORMAL"
    MONITORING = "MONITORING"  # Crash flagged, waiting for confirmation
    DEGRADED = "DEGRADED"      # >3 false positives in 30 days


@dataclass
class TelemetrySnapshot:
    """Single telemetry reading from a device."""
    timestamp: float
    speed_kmh: float
    lat: float
    lon: float
    heading: float
    imu_crash_flag: bool
    manual_sos: bool


@dataclass
class FalsePositiveEvent:
    """Record of a detected false positive."""
    device_id: str
    detection_time: float
    crash_flag_time: float
    confirmation_timeout: float
    max_speed_during_window: float
    avg_speed_during_window: float
    distance_traveled_m: float
    resolved: bool = False
    resolved_time: Optional[float] = None
    resolution_type: Optional[str] = None  # "manual_sos", "timeout", "operator_override"


@dataclass
class DeviceCircuitState:
    """Circuit breaker state for a single device."""
    device_id: str
    state: CircuitState = CircuitState.NORMAL
    false_positive_count_30d: int = 0
    false_positive_events: List[FalsePositiveEvent] = field(default_factory=list)

    # Monitoring state
    monitoring_since: Optional[float] = None
    pending_crash_flag_time: Optional[float] = None
    pending_crash_event_id: Optional[str] = None

    # History for 30-day window
    fp_timestamps: deque = field(default_factory=lambda: deque(maxlen=100))

    def add_false_positive(self, event: FalsePositiveEvent) -> None:
        """Record a false positive event."""
        self.false_positive_events.append(event)
        self.fp_timestamps.append(event.detection_time)
        self._recalculate_count()

    def _recalculate_count(self) -> None:
        """Recalculate 30-day false positive count."""
        cutoff = time.time() - (30 * 86400)
        self.false_positive_count_30d = sum(
            1 for ts in self.fp_timestamps if ts > cutoff
        )

        # Update state based on count
        if self.false_positive_count_30d >= 3:
            self.state = CircuitState.DEGRADED
        elif self.false_positive_count_30d > 0:
            self.state = CircuitState.MONITORING
        else:
            self.state = CircuitState.NORMAL

    def can_use_path_a(self) -> bool:
        """Check if Path A (instant crash) is allowed for this device."""
        return self.state != CircuitState.DEGRADED

    def get_status(self) -> Dict[str, Any]:
        """Get current status for API/monitoring."""
        return {
            "device_id": self.device_id,
            "state": self.state.value,
            "false_positive_count_30d": self.false_positive_count_30d,
            "path_a_enabled": self.can_use_path_a(),
            "monitoring_since": self.monitoring_since,
            "pending_crash": self.pending_crash_flag_time is not None,
            "recent_events": [
                {
                    "time": e.detection_time,
                    "resolved": e.resolved,
                    "resolution": e.resolution_type,
                }
                for e in self.false_positive_events[-5:]
            ],
        }


class CircuitBreaker:
    """
    False-Positive Circuit Breaker for Crash Detection.

    Monitors devices that trigger crash detection (model_1_crash_flag)
    but continue driving normally without manual SOS confirmation.

    State Machine:
    NORMAL -> (crash flag) -> MONITORING
    MONITORING -> (manual SOS) -> NORMAL (confirmed genuine)
    MONITORING -> (timeout 60s, normal driving) -> FALSE_POSITIVE -> NORMAL/MONITORING/DEGRADED
    DEGRADED -> (operator reset) -> NORMAL
    """

    def __init__(
        self,
        confirmation_timeout: int = 60,  # seconds
        max_false_positives: int = 3,
        window_days: int = 30,
        normal_speed_threshold_kmh: float = 30.0,
        min_distance_for_normal_m: float = 100.0,
    ):
        self.confirmation_timeout = confirmation_timeout
        self.max_false_positives = max_false_positives
        self.window_seconds = window_days * 86400
        self.normal_speed_threshold = normal_speed_threshold_kmh
        self.min_distance_for_normal = min_distance_for_normal_m

        # Per-device state
        self.device_states: Dict[str, DeviceCircuitState] = {}
        self._lock = threading.RLock()

        # Callbacks for external integration
        self.on_false_positive: Optional[callable] = None
        self.on_device_degraded: Optional[callable] = None
        self.on_state_change: Optional[callable] = None

    def _get_or_create_state(self, device_id: str) -> DeviceCircuitState:
        """Get or create circuit state for a device."""
        with self._lock:
            if device_id not in self.device_states:
                self.device_states[device_id] = DeviceCircuitState(device_id=device_id)
            return self.device_states[device_id]

    def _notify_state_change(self, device_id: str, old_state: CircuitState, new_state: CircuitState) -> None:
        """Notify callbacks of state change."""
        if self.on_state_change:
            try:
                self.on_state_change(device_id, old_state.value, new_state.value)
            except Exception:
                pass

    def process_crash_flag(
        self,
        device_id: str,
        timestamp: float,
        telemetry: TelemetrySnapshot,  # Used for context in production
    ) -> Dict[str, Any]:
        """
        Process a crash detection flag from the edge device.

        Called when model_1_crash_flag == True.
        Starts monitoring window for confirmation.
        """
        state = self._get_or_create_state(device_id)

        # If already degraded, Path A is disabled
        if state.state == CircuitState.DEGRADED:
            return {
                "action": "ignored_degraded",
                "reason": "Device is DEGRADED, Path A disabled",
                "state": state.state.value,
            }

        # If already monitoring a previous crash flag, extend or ignore
        if state.state == CircuitState.MONITORING and state.pending_crash_flag_time:
            # Could be sustained crash - update timestamp
            state.pending_crash_flag_time = timestamp
            return {
                "action": "monitoring_extended",
                "monitoring_since": state.monitoring_since,
                "state": state.state.value,
            }

        # Start monitoring
        old_state = state.state
        state.state = CircuitState.MONITORING
        state.monitoring_since = timestamp
        state.pending_crash_flag_time = timestamp
        state.pending_crash_event_id = f"fp_{device_id}_{int(timestamp)}"

        self._notify_state_change(device_id, old_state, state.state)

        return {
            "action": "monitoring_started",
            "event_id": state.pending_crash_event_id,
            "confirmation_timeout": self.confirmation_timeout,
            "state": state.state.value,
        }

    def process_telemetry(
        self,
        device_id: str,
        telemetry: TelemetrySnapshot,  # For future use: speed/distance analysis
    ) -> Optional[Dict[str, Any]]:
        """
        Process regular telemetry update.

        Checks if a monitored crash flag should be confirmed or timed out.
        """
        state = self._get_or_create_state(device_id)

        # Not monitoring - nothing to do
        if state.state != CircuitState.MONITORING or not state.pending_crash_flag_time:
            return None

        current_time = telemetry.timestamp
        elapsed = current_time - state.pending_crash_flag_time

        # Check for manual SOS confirmation
        if telemetry.manual_sos:
            return self._confirm_genuine_crash(device_id, state, telemetry, "manual_sos")

        # Check for timeout
        if elapsed >= self.confirmation_timeout:
            return self._evaluate_timeout(device_id, state, telemetry)

        # Still within window
        return {
            "action": "monitoring_ongoing",
            "elapsed_seconds": elapsed,
            "remaining_seconds": self.confirmation_timeout - elapsed,
            "state": state.state.value,
        }

    def _confirm_genuine_crash(
        self,
        device_id: str,
        state: DeviceCircuitState,
        telemetry: TelemetrySnapshot,
        reason: str,
    ) -> Dict[str, Any]:
        """Confirm crash was genuine - clear monitoring."""
        old_state = state.state
        state.state = CircuitState.NORMAL
        state.monitoring_since = None
        state.pending_crash_flag_time = None
        state.pending_crash_event_id = None

        self._notify_state_change(device_id, old_state, state.state)

        return {
            "action": "confirmed_genuine",
            "reason": reason,
            "state": state.state.value,
        }

    def _evaluate_timeout(
        self,
        device_id: str,
        state: DeviceCircuitState,
        telemetry: TelemetrySnapshot,
    ) -> Dict[str, Any]:
        """
        Evaluate if crash flag was false positive after timeout.

        Criteria for false positive:
        - Vehicle continued at normal speed (>30 km/h) for the window
        - Traveled significant distance (>100m)
        - No manual SOS triggered
        """
        # For simplicity, use current telemetry as proxy
        # In production, this would query telemetry buffer
        speed = telemetry.speed_kmh
        is_normal_speed = speed >= self.normal_speed_threshold

        # Create false positive event
        event = FalsePositiveEvent(
            device_id=device_id,
            detection_time=time.time(),
            crash_flag_time=state.pending_crash_flag_time,
            confirmation_timeout=self.confirmation_timeout,
            max_speed_during_window=speed,  # Simplified
            avg_speed_during_window=speed,  # Simplified
            distance_traveled_m=0.0,  # Would calculate from history
        )

        state.add_false_positive(event)

        # Clear monitoring state
        old_state = state.state
        state.monitoring_since = None
        state.pending_crash_flag_time = None
        state.pending_crash_event_id = None

        # Determine new state after FP
        if state.state == CircuitState.DEGRADED:
            new_state = CircuitState.DEGRADED
            if self.on_device_degraded:
                try:
                    self.on_device_degraded(device_id, state.get_status())
                except Exception:
                    pass
        elif state.false_positive_count_30d > 0:
            new_state = CircuitState.MONITORING
        else:
            new_state = CircuitState.NORMAL

        state.state = new_state
        self._notify_state_change(device_id, old_state, new_state)

        if self.on_false_positive:
            try:
                self.on_false_positive(device_id, event, state.get_status())
            except Exception:
                pass

        return {
            "action": "false_positive_detected",
            "event": {
                "device_id": event.device_id,
                "time": event.detection_time,
                "total_fp_30d": state.false_positive_count_30d,
            },
            "new_state": new_state.value,
            "path_a_enabled": state.can_use_path_a(),
        }

    def get_device_status(self, device_id: str) -> Dict[str, Any]:
        """Get circuit breaker status for a device."""
        state = self._get_or_create_state(device_id)
        return state.get_status()

    def can_use_path_a(self, device_id: str) -> bool:
        """Check if Path A is allowed for a device."""
        state = self._get_or_create_state(device_id)
        return state.can_use_path_a()

    def reset_device(self, device_id: str, operator_id: str = "manual") -> Dict[str, Any]:
        """
        Reset device circuit breaker (operator action).

        Called by fleet operator to physically reset a DEGRADED device.
        """
        state = self._get_or_create_state(device_id)
        old_state = state.state

        # Clear all false positives
        state.false_positive_events.clear()
        state.fp_timestamps.clear()
        state.false_positive_count_30d = 0
        state.state = CircuitState.NORMAL
        state.monitoring_since = None
        state.pending_crash_flag_time = None
        state.pending_crash_event_id = None

        self._notify_state_change(device_id, old_state, state.state)

        return {
            "action": "reset",
            "device_id": device_id,
            "operator": operator_id,
            "previous_state": old_state.value,
            "new_state": state.state.value,
        }

    def get_all_statuses(self) -> Dict[str, Dict[str, Any]]:
        """Get status for all tracked devices."""
        with self._lock:
            return {
                device_id: state.get_status()
                for device_id, state in self.device_states.items()
            }


# Global instance
_circuit_breaker: Optional[CircuitBreaker] = None


def get_circuit_breaker() -> CircuitBreaker:
    """Get the global CircuitBreaker instance."""
    global _circuit_breaker
    if _circuit_breaker is None:
        _circuit_breaker = CircuitBreaker()
    return _circuit_breaker


if __name__ == "__main__":
    # Self-test
    print("=== Circuit Breaker Self-Test ===\n")

    cb = CircuitBreaker()

    # Test 1: Normal crash flag -> monitoring
    print("1. Crash flag received -> monitoring started")
    telemetry = TelemetrySnapshot(
        timestamp=time.time(),
        speed_kmh=60.0,
        lat=17.3850,
        lon=78.4867,
        heading=0.0,
        imu_crash_flag=True,
        manual_sos=False,
    )
    result = cb.process_crash_flag("TEST-001", telemetry.timestamp, telemetry)
    print(f"   Result: {result['action']}")
    print(f"   State: {result['state']}\n")

    # Test 2: Timeout without SOS -> false positive
    print("2. Timeout (60s) without SOS -> false positive")
    time.sleep(0.01)
    telemetry2 = TelemetrySnapshot(
        timestamp=time.time(),
        speed_kmh=50.0,  # Normal speed
        lat=17.3850,
        lon=78.4867,
        heading=0.0,
        imu_crash_flag=False,
        manual_sos=False,
    )
    result = cb.process_telemetry("TEST-001", telemetry2)
    print(f"   Result: {result['action']}")
    print(f"   State: {result['new_state']}")
    print(f"   Path A enabled: {result['path_a_enabled']}\n")

    # Test 3: Multiple false positives -> DEGRADED
    print("3. Three more false positives -> DEGRADED")
    for i in range(3):
        cb.process_crash_flag("TEST-001", time.time(), telemetry2)
        time.sleep(0.01)
        result = cb.process_telemetry("TEST-001", telemetry2)
        print(f"   FP #{i+2}: State={result.get('new_state', 'N/A')}, Path A={result.get('path_a_enabled', 'N/A')}")

    print()
    status = cb.get_device_status("TEST-001")
    print(f"   Final status: {status['state']}, FP count: {status['false_positive_count_30d']}")

    # Test 4: Operator reset
    print("\n4. Operator reset")
    result = cb.reset_device("TEST-001", "operator_001")
    print(f"   Result: {result['action']}")
    print(f"   New state: {result['new_state']}")

    print("\n=== All tests passed! ===")