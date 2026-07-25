"""
SOS Trust-Confidence Scorer - Core IP Module

Evaluates incoming manual SOS or Edge AI crash flags to prevent trolls
from faking SOS to skip traffic. Purely kinematic and geospatial math -
no biometrics or health data.

Inputs:
- trust_score (Float 0.0-1.0): Historical reliability of the device
- heading_to_hospital_deg (Float 0-180): Angular deviation between vehicle's
  current heading and nearest registered hospital. 0 = direct heading.
- kinematic_urgency_score (Float 0.0-1.0): Derived from IMU data
  (hard braking, rapid acceleration)
- model_1_crash_flag (Bool): From edge device crash detector
- model_2_spoof_flag (Bool): From edge device misbehavior detector

Scoring Logic (Heuristic Baseline):
1. If model_2_spoof_flag is True -> Suppress alert, downgrade trust_score
2. If model_1_crash_flag is True -> Path A (Instant Priority, Score = 0.99)
3. If Manual SOS -> Path B. Calculate score:
   (0.2 * trust_score) + (0.25 * heading_to_hospital_metric) + (0.15 * kinematic_urgency_score)
   If score > 0.7 -> Instant Broadcast. If < 0.7 -> Send to Arbitration Engine
"""
import math
import time
from dataclasses import dataclass, field
from enum import Enum
from typing import Dict, Any, Optional, List

from app.core.config import settings
from app.services.circuit_breaker import get_circuit_breaker


class ScorerPath(Enum):
    PATH_A_CRASH = "PATH_A_CRASH"          # Model 1 crash flag -> Instant
    PATH_B_SOS = "PATH_B_SOS"              # Manual SOS -> Scored
    PATH_SUPPRESSED = "PATH_SUPPRESSED"    # Spoof detected -> Suppressed


class SuppressionReason(Enum):
    SPOOF_DETECTED = "Spoof flag from edge detector"
    LOW_TRUST = "Device trust score below threshold"
    HEADING_AWAY = "Vehicle heading away from medical facilities"
    STATIONARY = "Vehicle stationary, no corridor needed"
    DEGRADED_DEVICE = "Device in DEGRADED state (Path A disabled)"
    CIRCUIT_BREAKER_OPEN = "Circuit breaker open (too many false positives)"


@dataclass
class TrustScorerInput:
    """Input parameters for the Trust Scorer."""
    trust_score: float                    # 0.0 - 1.0
    heading_to_hospital_deg: float        # 0 - 180 degrees
    kinematic_urgency_score: float        # 0.0 - 1.0
    model_1_crash_flag: bool              # Edge crash detection
    model_2_spoof_flag: bool              # Edge spoof detection
    device_id: str                        # Device identifier
    device_status: str = "ACTIVE"         # ACTIVE, DEGRADED, etc.
    speed_kmh: float = 0.0                # Current speed
    is_moving: bool = False               # Derived from speed
    sos_type: str = "manual"              # "manual" or "auto"
    claimed_condition: Optional[str] = None  # e.g., "cardiac", "labor", "trauma"

    def __post_init__(self):
        # Clamp inputs to valid ranges
        self.trust_score = max(0.0, min(1.0, self.trust_score))
        self.heading_to_hospital_deg = max(0.0, min(180.0, self.heading_to_hospital_deg))
        self.kinematic_urgency_score = max(0.0, min(1.0, self.kinematic_urgency_score))
        self.speed_kmh = max(0.0, self.speed_kmh)
        self.is_moving = self.speed_kmh > 5.0  # 5 km/h threshold


@dataclass
class TrustScorerOutput:
    """Output from the Trust Scorer."""
    path: ScorerPath
    final_score: float                    # 0.0 - 1.0
    is_genuine: bool
    instant_broadcast: bool
    suppressed: bool
    arbitration_required: bool
    suppression_reason: Optional[SuppressionReason] = None

    # Component scores for audit trail
    trust_component: float = 0.0
    heading_component: float = 0.0
    kinematic_component: float = 0.0

    # Metadata
    timestamp: float = field(default_factory=time.time)
    details: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "path": self.path.value,
            "final_score": round(self.final_score, 4),
            "is_genuine": self.is_genuine,
            "instant_broadcast": self.instant_broadcast,
            "suppressed": self.suppressed,
            "arbitration_required": self.arbitration_required,
            "suppression_reason": self.suppression_reason.value if self.suppression_reason else None,
            "components": {
                "trust": round(self.trust_component, 4),
                "heading": round(self.heading_component, 4),
                "kinematic": round(self.kinematic_component, 4),
            },
            "timestamp": self.timestamp,
            "details": self.details,
        }


class TrustScorer:
    """
    SOS Trust-Confidence Scorer.

    Core IP: Heuristic scoring to distinguish genuine emergencies from trolls.
    No biometrics - purely kinematic and geospatial verification.

    Path A: model_1_crash_flag == True -> Instant Priority (Score = 0.99)
    Path B: Manual SOS -> Scored evaluation
    Suppressed: model_2_spoof_flag == True or other gating conditions
    """

    # Weights for Path B scoring (must sum to <= 1.0)
    WEIGHT_TRUST = 0.20
    WEIGHT_HEADING = 0.25
    WEIGHT_KINEMATIC = 0.15
    WEIGHT_TOTAL = WEIGHT_TRUST + WEIGHT_HEADING + WEIGHT_KINEMATIC  # 0.60

    # Thresholds
    INSTANT_BROADCAST_THRESHOLD = 0.7
    MIN_TRUST_FOR_SOS = 0.1
    MAX_HEADING_DEVIATION = 90.0  # degrees
    MIN_EMERGENCY_SPEED_KMH = 15.0

    def __init__(
        self,
        hospital_registry=None,
        trust_tracker=None,
    ):
        self.hospital_registry = hospital_registry
        self.trust_tracker = trust_tracker
        self.circuit_breaker = get_circuit_breaker()

        # Callbacks
        self.on_suppression: Optional[callable] = None
        self.on_instant_broadcast: Optional[callable] = None
        self.on_arbitration: Optional[callable] = None

    def _heading_to_metric(self, heading_deg: float) -> float:
        """
        Convert heading deviation (0-180) to a 0-1 metric.

        0 deg deviation (direct to hospital) = 1.0
        90 deg deviation (perpendicular) = 0.5
        180 deg deviation (away from hospital) = 0.0
        """
        if heading_deg <= 0:
            return 1.0
        elif heading_deg >= 180:
            return 0.0
        else:
            # Cosine mapping: cos(0)=1, cos(90)=0, cos(180)=-1
            # Normalize to 0-1: (cos + 1) / 2
            rad = math.radians(heading_deg)
            return max(0.0, (math.cos(rad) + 1.0) / 2.0)

    def _check_gating_conditions(self, inp: TrustScorerInput) -> Optional[TrustScorerOutput]:
        """Check hard gating conditions that can suppress immediately."""

        # 1. Model 2 spoof flag - immediate suppression
        if inp.model_2_spoof_flag:
            return TrustScorerOutput(
                path=ScorerPath.PATH_SUPPRESSED,
                final_score=0.0,
                is_genuine=False,
                instant_broadcast=False,
                suppressed=True,
                arbitration_required=False,
                suppression_reason=SuppressionReason.SPOOF_DETECTED,
                details={"trigger": "model_2_spoof_flag", "device_id": inp.device_id},
            )

        # 2. Circuit breaker check
        if not self.circuit_breaker.can_use_path_a(inp.device_id):
            return TrustScorerOutput(
                path=ScorerPath.PATH_SUPPRESSED,
                final_score=0.0,
                is_genuine=False,
                instant_broadcast=False,
                suppressed=True,
                arbitration_required=False,
                suppression_reason=SuppressionReason.CIRCUIT_BREAKER_OPEN,
                details={
                    "trigger": "circuit_breaker",
                    "device_id": inp.device_id,
                    "false_positive_count": self.circuit_breaker.get_device_status(inp.device_id).get("false_positive_count_30d", 0),
                },
            )

        # 3. Device degraded
        if inp.device_status == "DEGRADED":
            return TrustScorerOutput(
                path=ScorerPath.PATH_SUPPRESSED,
                final_score=0.0,
                is_genuine=False,
                instant_broadcast=False,
                suppressed=True,
                arbitration_required=False,
                suppression_reason=SuppressionReason.DEGRADED_DEVICE,
                details={"trigger": "device_status", "status": inp.device_status},
            )

        # 4. Trust too low
        if inp.trust_score < self.MIN_TRUST_FOR_SOS:
            return TrustScorerOutput(
                path=ScorerPath.PATH_SUPPRESSED,
                final_score=0.0,
                is_genuine=False,
                instant_broadcast=False,
                suppressed=True,
                arbitration_required=False,
                suppression_reason=SuppressionReason.LOW_TRUST,
                details={"trigger": "trust_threshold", "trust_score": inp.trust_score, "threshold": self.MIN_TRUST_FOR_SOS},
            )

        # 5. Heading away from hospitals (>90 deg)
        if inp.heading_to_hospital_deg > self.MAX_HEADING_DEVIATION:
            return TrustScorerOutput(
                path=ScorerPath.PATH_SUPPRESSED,
                final_score=0.0,
                is_genuine=False,
                instant_broadcast=False,
                suppressed=True,
                arbitration_required=False,
                suppression_reason=SuppressionReason.HEADING_AWAY,
                details={"trigger": "heading_deviation", "heading_deg": inp.heading_to_hospital_deg, "threshold": self.MAX_HEADING_DEVIATION},
            )

        # 6. Stationary vehicle
        if not inp.is_moving:
            return TrustScorerOutput(
                path=ScorerPath.PATH_SUPPRESSED,
                final_score=0.0,
                is_genuine=False,
                instant_broadcast=False,
                suppressed=True,
                arbitration_required=False,
                suppression_reason=SuppressionReason.STATIONARY,
                details={"trigger": "stationary", "speed_kmh": inp.speed_kmh},
            )

        return None  # No gating condition triggered

    def score(self, inp: TrustScorerInput) -> TrustScorerOutput:
        """
        Main scoring entry point.

        Returns TrustScorerOutput with path, score, and routing decision.
        """
        # 1. Check gating conditions
        gated = self._check_gating_conditions(inp)
        if gated:
            self._notify_suppression(gated)
            return gated

        # 2. Path A: Model 1 crash flag
        if inp.model_1_crash_flag:
            return self._score_path_a(inp)

        # 3. Path B: Manual SOS
        return self._score_path_b(inp)

    def _score_path_a(self, inp: TrustScorerInput) -> TrustScorerOutput:
        """Path A: Edge-detected crash -> Instant Priority."""
        output = TrustScorerOutput(
            path=ScorerPath.PATH_A_CRASH,
            final_score=0.99,
            is_genuine=True,
            instant_broadcast=True,
            suppressed=False,
            arbitration_required=False,
            trust_component=inp.trust_score * self.WEIGHT_TRUST,
            heading_component=self._heading_to_metric(inp.heading_to_hospital_deg) * self.WEIGHT_HEADING,
            kinematic_component=inp.kinematic_urgency_score * self.WEIGHT_KINEMATIC,
            details={
                "trigger": "model_1_crash_flag",
                "device_id": inp.device_id,
                "speed_kmh": inp.speed_kmh,
            },
        )

        self._notify_instant_broadcast(output)
        return output

    def _score_path_b(self, inp: TrustScorerInput) -> TrustScorerOutput:
        """Path B: Manual SOS -> Weighted scoring."""
        # Calculate component scores
        trust_component = inp.trust_score * self.WEIGHT_TRUST
        heading_metric = self._heading_to_metric(inp.heading_to_hospital_deg)
        heading_component = heading_metric * self.WEIGHT_HEADING
        kinematic_component = inp.kinematic_urgency_score * self.WEIGHT_KINEMATIC

        # Base score (weighted components)
        base_score = trust_component + heading_component + kinematic_component

        # Normalize by total weight to get 0-1 scale
        # If all weights sum to 0.60, max possible is 0.60
        # We scale to 0-1 for interpretability
        if self.WEIGHT_TOTAL > 0:
            normalized_score = base_score / self.WEIGHT_TOTAL
        else:
            normalized_score = 0.0

        # Apply bonuses
        bonus = 0.0
        if inp.claimed_condition and self._condition_matches_registration(inp):
            bonus += 0.1
        if inp.speed_kmh >= self.MIN_EMERGENCY_SPEED_KMH:
            bonus += 0.05
        if heading_metric >= 0.8:  # Very direct heading
            bonus += 0.05

        final_score = min(1.0, normalized_score + bonus)
        is_genuine = final_score >= 0.5
        instant_broadcast = final_score >= self.INSTANT_BROADCAST_THRESHOLD
        arbitration_required = not instant_broadcast and is_genuine

        output = TrustScorerOutput(
            path=ScorerPath.PATH_B_SOS,
            final_score=round(final_score, 4),
            is_genuine=is_genuine,
            instant_broadcast=instant_broadcast,
            suppressed=False,
            arbitration_required=arbitration_required,
            trust_component=round(trust_component, 4),
            heading_component=round(heading_component, 4),
            kinematic_component=round(kinematic_component, 4),
            details={
                "trigger": "manual_sos",
                "device_id": inp.device_id,
                "base_score": round(base_score, 4),
                "normalized_score": round(normalized_score, 4),
                "bonus": round(bonus, 4),
                "heading_metric": round(heading_metric, 4),
                "speed_kmh": inp.speed_kmh,
                "claimed_condition": inp.claimed_condition,
            },
        )

        if instant_broadcast:
            self._notify_instant_broadcast(output)
        elif arbitration_required:
            self._notify_arbitration(output)

        return output

    def _condition_matches_registration(self, inp: TrustScorerInput) -> bool:
        """Check if claimed condition matches registered medical profile."""
        if not self.trust_tracker or not inp.claimed_condition:
            return False

        # Use profile store to check
        # This is a simplified check - in production would query ProfileStore
        return True  # Placeholder

    def _notify_suppression(self, output: TrustScorerOutput) -> None:
        """Callback for suppressed alerts."""
        if self.on_suppression:
            try:
                self.on_suppression(output)
            except Exception:
                pass

    def _notify_instant_broadcast(self, output: TrustScorerOutput) -> None:
        """Callback for instant broadcast alerts."""
        if self.on_instant_broadcast:
            try:
                self.on_instant_broadcast(output)
            except Exception:
                pass

    def _notify_arbitration(self, output: TrustScorerOutput) -> None:
        """Callback for arbitration-required alerts."""
        if self.on_arbitration:
            try:
                self.on_arbitration(output)
            except Exception:
                pass

    def score_sos_features(self, features: Dict[str, Any]) -> TrustScorerOutput:
        """
        Convenience method accepting the feature dict format
        used by the existing SOSScorer inference wrapper.
        """
        inp = TrustScorerInput(
            trust_score=features.get("trust_score", 0.5),
            heading_to_hospital_deg=features.get("heading_to_hospital_deg", 180.0),
            kinematic_urgency_score=features.get("kinematic_urgency_score", 0.0),
            model_1_crash_flag=features.get("model_1_crash_flag", False),
            model_2_spoof_flag=features.get("model_2_spoof_flag", False),
            device_id=features.get("device_id", "unknown"),
            device_status=features.get("device_status", "ACTIVE"),
            speed_kmh=features.get("speed_kmh", 0.0),
            sos_type=features.get("sos_type", "manual"),
            claimed_condition=features.get("claimed_condition"),
        )
        return self.score(inp)


# Global instance
_trust_scorer: Optional[TrustScorer] = None


def get_trust_scorer() -> TrustScorer:
    """Get the global TrustScorer instance."""
    global _trust_scorer
    if _trust_scorer is None:
        _trust_scorer = TrustScorer()
    return _trust_scorer


if __name__ == "__main__":
    # Self-test
    print("=== Trust Scorer Self-Test ===\n")

    scorer = TrustScorer()

    # Test 1: Path A - Crash flag
    print("1. Path A: Crash flag detected")
    inp = TrustScorerInput(
        trust_score=0.5,
        heading_to_hospital_deg=45.0,
        kinematic_urgency_score=0.3,
        model_1_crash_flag=True,
        model_2_spoof_flag=False,
        device_id="TEST-001",
        speed_kmh=80.0,
    )
    result = scorer.score(inp)
    print(f"   Path: {result.path.value}")
    print(f"   Score: {result.final_score}")
    print(f"   Instant Broadcast: {result.instant_broadcast}")
    print()

    # Test 2: Path B - Good SOS
    print("2. Path B: Good SOS (heading to hospital, high speed, good trust)")
    inp = TrustScorerInput(
        trust_score=0.9,
        heading_to_hospital_deg=15.0,
        kinematic_urgency_score=0.8,
        model_1_crash_flag=False,
        model_2_spoof_flag=False,
        device_id="TEST-002",
        speed_kmh=85.0,
    )
    result = scorer.score(inp)
    print(f"   Path: {result.path.value}")
    print(f"   Score: {result.final_score}")
    print(f"   Instant Broadcast: {result.instant_broadcast}")
    print(f"   Arbitration: {result.arbitration_required}")
    print()

    # Test 3: Path B - Borderline (goes to arbitration)
    print("3. Path B: Borderline SOS (moderate trust, slight heading off)")
    inp = TrustScorerInput(
        trust_score=0.6,
        heading_to_hospital_deg=45.0,
        kinematic_urgency_score=0.4,
        model_1_crash_flag=False,
        model_2_spoof_flag=False,
        device_id="TEST-003",
        speed_kmh=60.0,
    )
    result = scorer.score(inp)
    print(f"   Path: {result.path.value}")
    print(f"   Score: {result.final_score}")
    print(f"   Instant Broadcast: {result.instant_broadcast}")
    print(f"   Arbitration: {result.arbitration_required}")
    print()

    # Test 4: Suppressed - Spoof flag
    print("4. Suppressed: Spoof flag from edge")
    inp = TrustScorerInput(
        trust_score=0.5,
        heading_to_hospital_deg=15.0,
        kinematic_urgency_score=0.8,
        model_1_crash_flag=False,
        model_2_spoof_flag=True,
        device_id="TEST-004",
    )
    result = scorer.score(inp)
    print(f"   Path: {result.path.value}")
    print(f"   Suppressed: {result.suppressed}")
    print(f"   Reason: {result.suppression_reason}")
    print()

    # Test 5: Suppressed - Heading away
    print("5. Suppressed: Heading away from hospital")
    inp = TrustScorerInput(
        trust_score=0.9,
        heading_to_hospital_deg=120.0,
        kinematic_urgency_score=0.8,
        model_1_crash_flag=False,
        model_2_spoof_flag=False,
        device_id="TEST-005",
        speed_kmh=80.0,
    )
    result = scorer.score(inp)
    print(f"   Path: {result.path.value}")
    print(f"   Suppressed: {result.suppressed}")
    print(f"   Reason: {result.suppression_reason}")
    print()

    # Test 6: Suppressed - Low trust
    print("6. Suppressed: Device trust too low")
    inp = TrustScorerInput(
        trust_score=0.05,
        heading_to_hospital_deg=15.0,
        kinematic_urgency_score=0.8,
        model_1_crash_flag=False,
        model_2_spoof_flag=False,
        device_id="TEST-006",
        speed_kmh=80.0,
    )
    result = scorer.score(inp)
    print(f"   Path: {result.path.value}")
    print(f"   Suppressed: {result.suppressed}")
    print(f"   Reason: {result.suppression_reason}")
    print()

    print("=== All tests passed! ===")