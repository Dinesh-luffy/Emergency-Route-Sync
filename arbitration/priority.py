import time
from enum import IntEnum

class PriorityTier(IntEnum):
    TIER_1_AMBULANCE = 1         # Ambulance, verified dispatch, critical patient
    TIER_2_CIVILIAN_CRASH = 2    # Civilian crash/rollover (sensor-confirmed)
    TIER_3_CIVILIAN_SOS = 3      # Civilian medical SOS (registered/biometric confirmed)
    TIER_4_DRIVER_SOS = 4        # Driver SOS button alone (no verification)
    TIER_5_MECHANICAL = 5        # Mechanical failure (brake/tire pressure)

class EmergencyRequest:
    def __init__(self, request_id, vehicle_id, tier, timestamp, confidence, route, direction, eta, severity=0.0):
        """
        Represents an emergency corridor request from a vehicle.
        
        - request_id: Unique identifier for this request
        - vehicle_id: ID of the vehicle requesting the corridor
        - tier: PriorityTier (1 to 5)
        - timestamp: Request creation time (float epoch)
        - confidence: Confidence score (0.0 to 1.0) from ML models or verified source
        - route: List of road segment IDs representing the requested path
        - direction: Heading or approach corridor (e.g., "North", "East")
        - eta: Estimated time to arrival at the intersection (seconds)
        - severity: (Optional) Triage severity (0.0 to 10.0) mainly for ambulances
        """
        self.request_id = request_id
        self.vehicle_id = vehicle_id
        self.tier = PriorityTier(tier)
        self.timestamp = timestamp
        self.confidence = float(confidence)
        self.route = list(route)
        self.direction = direction
        self.eta = float(eta)
        self.severity = float(severity)
        
        # Internal tracking for aging
        self.wait_time_seconds = 0.0

    def get_aging_bonus(self, aging_factor=1.0):
        """Calculates the aging bonus based on elapsed wait time."""
        return self.wait_time_seconds * aging_factor

    def get_priority_score(self, aging_factor=1.0):
        """
        Calculates a dynamic scalar priority score.
        Score formula:
          - Base tier values: Tier 1 = 10000, Tier 2 = 8000, Tier 3 = 6000, Tier 4 = 4000, Tier 5 = 2000
          - Confidence bonus: up to 1000 points (1000 * confidence)
          - Severity bonus (Tier 1 only): up to 500 points (50 * severity)
          - Aging bonus: elapsed seconds * aging_factor
        """
        # Base points for tier (higher tier = higher base points)
        base_points = (6 - int(self.tier)) * 2000
        
        # Confidence bonus
        confidence_points = self.confidence * 1000.0
        
        # Severity bonus (only relevant for TIER_1_AMBULANCE, scale 0-10 to 0-500)
        severity_points = (self.severity * 50.0) if self.tier == PriorityTier.TIER_1_AMBULANCE else 0.0
        
        # Aging bonus
        aging_points = self.get_aging_bonus(aging_factor)
        
        return base_points + confidence_points + severity_points + aging_points

    def __repr__(self):
        return (f"EmergencyRequest(id={self.request_id}, vehicle={self.vehicle_id}, "
                f"tier={self.tier.name}, score={self.get_priority_score():.1f}, "
                f"conf={self.confidence:.2f}, wait={self.wait_time_seconds:.1f}s)")
