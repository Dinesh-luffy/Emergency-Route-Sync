"""
Arbitration & Aging Engine

Deterministic algorithm inspired by OS process scheduling (Multilevel Feedback Queue).
Handles concurrent emergencies in the same geospatial area.

Key Features:
- Priority tiers (1=Ambulance, 2=Crash, 3=SOS, 4=Driver SOS, 5=Mechanical)
- Aging Mechanism: Stuck requests gain priority over time to prevent starvation
- Anti-Troll Penalty: Suppressed SOS -> trust_score penalty
- Spatial-Temporal Conflict Resolution
"""
import time
import threading
from dataclasses import dataclass, field
from enum import IntEnum, Enum
from typing import Dict, List, Optional, Set, Tuple, Any
from collections import defaultdict

from app.core.config import settings


class PriorityTier(IntEnum):
    """Emergency priority tiers (lower number = higher priority)."""
    TIER_1_AMBULANCE = 1          # Ambulance, verified dispatch, critical patient
    TIER_2_CIVILIAN_CRASH = 2     # Civilian crash/rollover (sensor-confirmed)
    TIER_3_CIVILIAN_SOS = 3       # Civilian medical SOS (registered/verified)
    TIER_4_DRIVER_SOS = 4         # Driver SOS button alone (no verification)
    TIER_5_MECHANICAL = 5         # Mechanical failure (brake/tire pressure)


class RequestState(Enum):
    PENDING = "PENDING"
    GRANTED = "GRANTED"
    DELAYED = "DELAYED"
    SUPPRESSED = "SUPPRESSED"
    EXPIRED = "EXPIRED"


@dataclass
class EmergencyRequest:
    """
    Represents an emergency corridor request from a vehicle.

    Attributes match the spec:
    - request_id: Unique identifier
    - vehicle_id: ID of requesting vehicle
    - tier: PriorityTier (1-5)
    - timestamp: Request creation time (epoch)
    - confidence: Confidence score (0.0-1.0) from ML models or verified source
    - route: List of road segment IDs representing requested path
    - direction: Heading/approach corridor (e.g., "N", "NE", "E")
    - eta: Estimated time to arrival at intersection (seconds)
    - severity: Triage severity (0.0-10.0) mainly for ambulances
    """
    request_id: str
    vehicle_id: str
    tier: PriorityTier
    timestamp: float
    confidence: float
    route: List[str]
    direction: str
    eta: float
    severity: float = 0.0

    # Internal state
    state: RequestState = RequestState.PENDING
    wait_time_seconds: float = 0.0
    granted_at: Optional[float] = None
    suppressed_reason: Optional[str] = None

    # Aging
    aging_factor: float = 1.0  # Points per second

    # Anti-troll tracking
    is_sos_request: bool = False
    sos_suppressed: bool = False

    def get_base_priority(self) -> int:
        """Get base priority points from tier (Tier 1 = 10000, Tier 5 = 2000)."""
        return (6 - int(self.tier)) * 2000

    def get_confidence_bonus(self) -> float:
        """Confidence bonus up to 1000 points."""
        return self.confidence * 1000.0

    def get_severity_bonus(self) -> float:
        """Severity bonus for Tier 1 only (up to 500 points)."""
        if self.tier == PriorityTier.TIER_1_AMBULANCE:
            return self.severity * 50.0
        return 0.0

    def get_aging_bonus(self) -> float:
        """Aging bonus based on wait time."""
        return self.wait_time_seconds * self.aging_factor

    def get_priority_score(self) -> float:
        """
        Calculate dynamic priority score.

        Formula:
        - Base tier points: Tier 1=10000, Tier 2=8000, Tier 3=6000, Tier 4=4000, Tier 5=2000
        - Confidence bonus: up to 1000 points (1000 * confidence)
        - Severity bonus (Tier 1 only): up to 500 points (50 * severity)
        - Aging bonus: wait_time_seconds * aging_factor
        """
        return (
            self.get_base_priority()
            + self.get_confidence_bonus()
            + self.get_severity_bonus()
            + self.get_aging_bonus()
        )

    def __lt__(self, other: "EmergencyRequest") -> bool:
        """Compare by priority score (higher first), then timestamp (earlier first)."""
        if not isinstance(other, EmergencyRequest):
            return NotImplemented
        my_score = self.get_priority_score()
        other_score = other.get_priority_score()
        if my_score != other_score:
            return my_score > other_score  # Higher score first
        return self.timestamp < other.timestamp  # Earlier timestamp first

    def __repr__(self) -> str:
        return (
            f"EmergencyRequest("
            f"id={self.request_id[:8]}, "
            f"veh={self.vehicle_id}, "
            f"tier={self.tier.name}, "
            f"score={self.get_priority_score():.1f}, "
            f"wait={self.wait_time_seconds:.1f}s, "
            f"state={self.state.value}"
            f")"
        )


@dataclass
class ArbitrationResult:
    """Result of arbitration for a set of requests."""
    granted: List[EmergencyRequest]
    delayed: List[EmergencyRequest]
    suppressed: List[EmergencyRequest]
    primary_direction: Optional[str]
    decision_timestamp: float = field(default_factory=time.time)


class ConflictResolver:
    """
    Resolves spatial-temporal conflicts between corridor requests.

    Two requests are compatible if:
    1. No shared road segments/junctions (no spatial overlap), OR
    2. Shared segments but compatible directions (e.g., both North, or N+S)
    """

    def __init__(self, compatibility_map: Optional[Dict[str, Set[str]]] = None):
        # Standard intersection directional compatibility
        self.compatibility_map = compatibility_map or {
            "N": {"N", "S"},
            "S": {"N", "S"},
            "E": {"E", "W"},
            "W": {"E", "W"},
            "NE": {"NE", "SW"},
            "NW": {"NW", "SE"},
            "SE": {"SE", "NW"},
            "SW": {"SW", "NE"},
        }

    def are_compatible(self, req1: EmergencyRequest, req2: EmergencyRequest) -> bool:
        """Check if two requests can be served simultaneously."""
        # 1. Spatial overlap check
        shared_segments = set(req1.route).intersection(set(req2.route))
        if not shared_segments:
            return True  # No spatial overlap -> compatible

        # 2. Direction compatibility check
        dir1 = req1.direction.upper()
        dir2 = req2.direction.upper()

        if dir1 == dir2:
            return True  # Same direction -> merge into one green wave

        compat_dirs = self.compatibility_map.get(dir1, {dir1})
        return dir2 in compat_dirs

    def find_conflicts(self, requests: List[EmergencyRequest]) -> List[Tuple[EmergencyRequest, EmergencyRequest]]:
        """Find all pairwise conflicts in a list of requests."""
        conflicts = []
        for i, req1 in enumerate(requests):
            for req2 in requests[i+1:]:
                if not self.are_compatible(req1, req2):
                    conflicts.append((req1, req2))
        return conflicts


class AgingScheduler:
    """
    Manages aging for emergency requests to prevent starvation.

    Implements a Multilevel Feedback Queue-inspired approach:
    - Lower priority requests accumulate wait time
    - Wait time translates to priority score bonus
    - Eventually lower-tier requests can preempt if they wait long enough
    """

    def __init__(
        self,
        aging_factor: float = 1.0,
        max_wait_before_boost: float = 30.0,
        starvation_threshold: float = 60.0,
    ):
        self.aging_factor = aging_factor
        self.max_wait_before_boost = max_wait_before_boost
        self.starvation_threshold = starvation_threshold

    def update_wait_times(self, requests: List[EmergencyRequest], dt: float) -> None:
        """Increment wait time for all pending/delayed requests."""
        for req in requests:
            if req.state in (RequestState.PENDING, RequestState.DELAYED):
                req.wait_time_seconds += dt

    def get_starved_requests(self, requests: List[EmergencyRequest]) -> List[EmergencyRequest]:
        """Get requests that have been waiting longer than starvation threshold."""
        return [
            r for r in requests
            if r.state in (RequestState.PENDING, RequestState.DELAYED)
            and r.wait_time_seconds >= self.starvation_threshold
        ]

    def get_sorted_requests(self, requests: List[EmergencyRequest]) -> List[EmergencyRequest]:
        """Sort requests by priority score (includes aging)."""
        return sorted(requests, reverse=True)


class ArbitrationEngine:
    """
    Main arbitration engine for emergency corridor allocation.

    Features:
    - Deterministic priority-based scheduling
    - Aging to prevent starvation of lower-priority requests
    - Spatial-temporal conflict resolution
    - Anti-troll penalty integration
    - Audit trail for all decisions
    """

    def __init__(
        self,
        aging_factor: float = None,
        starvation_timeout: int = None,
        anti_troll_penalty: float = 0.15,
    ):
        self.aging_factor = aging_factor or settings.ARBITRATION_AGING_FACTOR
        self.starvation_timeout = starvation_timeout or settings.STARVATION_TIMEOUT_SECONDS
        self.anti_troll_penalty = anti_troll_penalty

        self.conflict_resolver = ConflictResolver()
        self.aging_scheduler = AgingScheduler(aging_factor=self.aging_factor)

        # Active requests by vehicle_id
        self.active_requests: Dict[str, EmergencyRequest] = {}

        # History for audit
        self.decision_history: List[ArbitrationResult] = []
        self.max_history = 1000

        # Lock for thread safety
        self._lock = threading.RLock()

        # Starvation tracking
        self._last_arbitration_time = time.time()

    def add_request(self, request: EmergencyRequest) -> None:
        """Add or update an emergency request."""
        with self._lock:
            self.active_requests[request.vehicle_id] = request

    def remove_request(self, vehicle_id: str, reason: str = "resolved") -> Optional[EmergencyRequest]:
        """Remove a request (e.g., emergency resolved)."""
        with self._lock:
            req = self.active_requests.pop(vehicle_id, None)
            if req:
                req.state = RequestState.EXPIRED
                req.suppressed_reason = reason
            return req

    def suppress_request(self, vehicle_id: str, reason: str) -> Optional[EmergencyRequest]:
        """Explicitly suppress a request (e.g., spoof detected)."""
        with self._lock:
            req = self.active_requests.get(vehicle_id)
            if req:
                req.state = RequestState.SUPPRESSED
                req.suppressed_reason = reason
                # Apply anti-troll penalty if SOS
                if req.is_sos_request:
                    req.sos_suppressed = True
            return req

    def step(self, dt: float = 1.0) -> ArbitrationResult:
        """
        Run one arbitration step.

        Args:
            dt: Time elapsed since last step (seconds)

        Returns:
            ArbitrationResult with granted/delayed/suppressed lists
        """
        with self._lock:
            current_time = time.time()
            actual_dt = current_time - self._last_arbitration_time
            self._last_arbitration_time = current_time

            # Get all pending requests
            pending_requests = [
                r for r in self.active_requests.values()
                if r.state in (RequestState.PENDING, RequestState.DELAYED)
            ]

            if not pending_requests:
                # No active requests - clear any emergency override
                return ArbitrationResult(
                    granted=[],
                    delayed=[],
                    suppressed=[],
                    primary_direction=None,
                )

            # 1. Update aging
            self.aging_scheduler.update_wait_times(pending_requests, actual_dt)

            # 2. Sort by priority (includes aging)
            sorted_requests = self.aging_scheduler.get_sorted_requests(pending_requests)

            # 3. Greedy conflict resolution
            granted = []
            delayed = []

            for req in sorted_requests:
                # Check compatibility with already granted requests
                is_compatible = True
                for g_req in granted:
                    if not self.conflict_resolver.are_compatible(req, g_req):
                        is_compatible = False
                        break

                if is_compatible:
                    req.state = RequestState.GRANTED
                    req.granted_at = current_time
                    granted.append(req)
                else:
                    req.state = RequestState.DELAYED
                    delayed.append(req)

            # 4. Determine primary direction (highest priority granted)
            primary_direction = granted[0].direction if granted else None

            # 5. Build result
            result = ArbitrationResult(
                granted=granted,
                delayed=delayed,
                suppressed=[],  # Suppressed handled separately
                primary_direction=primary_direction,
            )

            # 6. Store in history
            self.decision_history.append(result)
            if len(self.decision_history) > self.max_history:
                self.decision_history.pop(0)

            return result

    def apply_anti_troll_penalty(
        self,
        vehicle_id: str,
        trust_tracker: Any,
    ) -> bool:
        """
        Apply anti-troll penalty when SOS is suppressed without corroboration.

        Called when:
        - SOS request is suppressed (score < 0.7)
        - No corroboration within 60 seconds
        """
        with self._lock:
            req = self.active_requests.get(vehicle_id)
            if not req or not req.is_sos_request:
                return False

            if req.sos_suppressed:
                return False  # Already penalized

            # Mark as suppressed
            req.sos_suppressed = True
            req.state = RequestState.SUPPRESSED
            req.suppressed_reason = "anti_troll_penalty"

            # Apply penalty to trust score via trust tracker
            if trust_tracker and hasattr(trust_tracker, 'apply_penalty'):
                trust_tracker.apply_penalty(vehicle_id, self.anti_troll_penalty)

            return True

    def get_active_requests(self) -> List[EmergencyRequest]:
        """Get all currently active requests."""
        with self._lock:
            return list(self.active_requests.values())

    def get_request(self, vehicle_id: str) -> Optional[EmergencyRequest]:
        """Get a specific request by vehicle ID."""
        with self._lock:
            return self.active_requests.get(vehicle_id)

    def get_status_summary(self) -> Dict[str, Any]:
        """Get summary of arbitration state."""
        with self._lock:
            pending = sum(1 for r in self.active_requests.values()
                         if r.state in (RequestState.PENDING, RequestState.DELAYED))
            granted = sum(1 for r in self.active_requests.values()
                         if r.state == RequestState.GRANTED)

            return {
                "total_active": len(self.active_requests),
                "pending": pending,
                "granted": granted,
                "primary_direction": self.decision_history[-1].primary_direction if self.decision_history else None,
                "last_arbitration": self._last_arbitration_time,
            }


# Global instance
_arbitration_engine: Optional[ArbitrationEngine] = None


def get_arbitration_engine() -> ArbitrationEngine:
    """Get the global ArbitrationEngine instance."""
    global _arbitration_engine
    if _arbitration_engine is None:
        _arbitration_engine = ArbitrationEngine()
    return _arbitration_engine


if __name__ == "__main__":
    # Quick self-test
    print("=== Arbitration Engine Self-Test ===\n")

    engine = ArbitrationEngine(aging_factor=10.0)  # Fast aging for demo

    # Create test requests
    now = time.time()

    # Ambulance (Tier 1)
    amb = EmergencyRequest(
        request_id="req_amb_001",
        vehicle_id="AMB-001",
        tier=PriorityTier.TIER_1_AMBULANCE,
        timestamp=now,
        confidence=1.0,
        route=["seg_1", "seg_2", "intersection_main"],
        direction="N",
        eta=5.0,
        severity=8.0,
    )

    # Crash (Tier 2)
    crash = EmergencyRequest(
        request_id="req_crash_001",
        vehicle_id="CAR-002",
        tier=PriorityTier.TIER_2_CIVILIAN_CRASH,
        timestamp=now + 1,
        confidence=0.95,
        route=["seg_3", "seg_4", "intersection_main"],
        direction="E",
        eta=10.0,
    )

    # SOS (Tier 3)
    sos = EmergencyRequest(
        request_id="req_sos_001",
        vehicle_id="CAR-003",
        tier=PriorityTier.TIER_3_CIVILIAN_SOS,
        timestamp=now + 2,
        confidence=0.75,
        route=["seg_5", "intersection_main"],
        direction="S",
        eta=15.0,
    )
    sos.is_sos_request = True

    # Add all
    engine.add_request(amb)
    engine.add_request(crash)
    engine.add_request(sos)

    print("Initial state:")
    for r in engine.get_active_requests():
        print(f"  {r}")

    print("\n--- Arbitration Step 1 ---")
    result = engine.step(dt=0)
    print(f"Granted: {[r.vehicle_id for r in result.granted]}")
    print(f"Delayed: {[r.vehicle_id for r in result.delayed]}")
    print(f"Primary: {result.primary_direction}")

    # Simulate aging - wait 35 seconds (past starvation threshold)
    print("\n--- Simulating 35s wait (aging) ---")
    time.sleep(0.1)  # Small sleep to advance time
    result = engine.step(dt=35.0)
    print(f"Granted: {[r.vehicle_id for r in result.granted]}")
    print(f"Delayed: {[r.vehicle_id for r in result.delayed]}")

    for r in engine.get_active_requests():
        print(f"  {r} (score={r.get_priority_score():.1f})")

    print("\nTest complete!")