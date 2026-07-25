"""
trust_score.py — Historical Trust Score Tracker

Each vehicle accumulates a trust score based on SOS history.
Genuine emergencies (confirmed hospital arrival) boost trust.
False/unconfirmed SOS events degrade trust over time.

This feeds directly into Model #3 (SOS Scorer) as the `trust_score` feature.
"""

import time
import math
from registration.profile_store import ProfileStore


class TrustScoreTracker:
    """
    Computes and tracks per-vehicle trust scores.
    
    Score range: [0.0, 1.0]
    - New vehicles start at 0.5 (neutral)
    - Confirmed genuine SOS → +boost (capped at 1.0)
    - Unconfirmed/false SOS → penalty (floor at 0.0)
    - Trust decays toward 0.5 over time (regression to mean)
    
    Factors considered:
    - Account age (newer = lower baseline)
    - SOS frequency (too many = suspicious)
    - Confirmed hospital arrivals
    - False positive history
    """

    # Scoring parameters
    BASE_TRUST = 0.5
    GENUINE_SOS_BOOST = 0.08
    FALSE_SOS_PENALTY = 0.20
    UNCONFIRMED_PENALTY = 0.05
    DECAY_RATE = 0.01  # Per-day decay toward BASE_TRUST
    MIN_TRUST = 0.0
    MAX_TRUST = 1.0
    
    # Account age bonuses (days → bonus)
    AGE_THRESHOLDS = [
        (365, 0.10),   # 1+ year: +0.10
        (180, 0.07),   # 6+ months: +0.07
        (90, 0.04),    # 3+ months: +0.04
        (30, 0.02),    # 1+ month: +0.02
        (0, 0.0),      # New account: no bonus
    ]

    # SOS frequency penalty (per 30 days)
    FREQUENCY_THRESHOLDS = [
        (5, 0.15),  # 5+ SOS in 30d: -0.15
        (3, 0.08),  # 3-4 SOS in 30d: -0.08
        (2, 0.03),  # 2 SOS in 30d: -0.03
        (0, 0.0),   # 0-1 SOS in 30d: no penalty
    ]

    def __init__(self, profile_store=None):
        self.profile_store = profile_store or ProfileStore()
        # In-memory cache for computed scores (vehicle_id → score)
        self._cache = {}

    def compute_trust_score(self, vehicle_id):
        """
        Compute the current trust score for a vehicle.
        
        Returns:
            dict with:
                - trust_score: float [0.0, 1.0]
                - factors: dict of contributing factor breakdown
                - level: str ("high", "medium", "low", "untrusted")
        """
        profile = self.profile_store.get_profile(vehicle_id)
        history = self.profile_store.get_sos_history(vehicle_id, days=90)

        score = self.BASE_TRUST
        factors = {}

        # 1. Registration bonus
        if profile and profile.get('is_active'):
            reg_bonus = 0.05
            score += reg_bonus
            factors['registration'] = f"+{reg_bonus:.2f} (active registration)"
        else:
            factors['registration'] = "+0.00 (no active registration)"

        # 2. Account age bonus
        if profile and profile.get('created_at'):
            age_days = (time.time() - profile['created_at']) / 86400
            age_bonus = 0.0
            for threshold, bonus in self.AGE_THRESHOLDS:
                if age_days >= threshold:
                    age_bonus = bonus
                    break
            score += age_bonus
            factors['account_age'] = f"+{age_bonus:.2f} ({age_days:.0f} days old)"
        else:
            factors['account_age'] = "+0.00 (unknown age)"

        # 3. SOS history analysis
        genuine_count = sum(1 for h in history if h.get('was_genuine') == 1)
        false_count = sum(1 for h in history if h.get('was_genuine') == 0)
        unconfirmed_count = sum(1 for h in history if h.get('was_genuine') is None)
        hospital_confirmed = sum(1 for h in history if h.get('arrived_at_hospital') == 1)

        # Genuine SOS boosts
        genuine_bonus = min(genuine_count * self.GENUINE_SOS_BOOST, 0.25)
        score += genuine_bonus
        factors['genuine_sos'] = f"+{genuine_bonus:.2f} ({genuine_count} confirmed genuine)"

        # False SOS penalties
        false_penalty = min(false_count * self.FALSE_SOS_PENALTY, 0.5)
        score -= false_penalty
        factors['false_sos'] = f"-{false_penalty:.2f} ({false_count} false SOS)"

        # Unconfirmed penalty
        unconfirmed_penalty = min(unconfirmed_count * self.UNCONFIRMED_PENALTY, 0.2)
        score -= unconfirmed_penalty
        factors['unconfirmed'] = f"-{unconfirmed_penalty:.2f} ({unconfirmed_count} unconfirmed)"

        # Hospital arrival bonus
        hospital_bonus = min(hospital_confirmed * 0.05, 0.15)
        score += hospital_bonus
        factors['hospital_arrival'] = f"+{hospital_bonus:.2f} ({hospital_confirmed} hospital arrivals)"

        # 4. SOS frequency penalty (last 30 days)
        recent_count = self.profile_store.get_sos_count(vehicle_id, days=30)
        freq_penalty = 0.0
        for threshold, penalty in self.FREQUENCY_THRESHOLDS:
            if recent_count >= threshold:
                freq_penalty = penalty
                break
        score -= freq_penalty
        factors['frequency'] = f"-{freq_penalty:.2f} ({recent_count} SOS in 30d)"

        # Clamp score
        score = max(self.MIN_TRUST, min(self.MAX_TRUST, score))

        # Determine trust level
        if score >= 0.7:
            level = "high"
        elif score >= 0.4:
            level = "medium"
        elif score >= 0.2:
            level = "low"
        else:
            level = "untrusted"

        result = {
            "trust_score": round(score, 4),
            "level": level,
            "factors": factors,
            "sos_count_30d": recent_count,
            "sos_count_90d": len(history),
        }

        # Cache the result
        self._cache[vehicle_id] = result
        return result

    def get_trust_score_value(self, vehicle_id):
        """
        Quick method returning just the float trust score.
        Used by the SOS Scorer inference as the `trust_score` feature.
        """
        result = self.compute_trust_score(vehicle_id)
        return result["trust_score"]

    def get_cached_score(self, vehicle_id):
        """Get the last computed score from cache (avoids DB hit)."""
        if vehicle_id in self._cache:
            return self._cache[vehicle_id]["trust_score"]
        return self.BASE_TRUST  # Default for unknown vehicles

    def update_after_sos(self, vehicle_id, was_genuine, arrived_at_hospital=False,
                         hospital_name=None, sos_type="general"):
        """
        Call this after an SOS event is resolved to update the trust record.
        
        Args:
            vehicle_id: Vehicle that triggered SOS
            was_genuine: True/False/None (confirmed, denied, unresolved)
            arrived_at_hospital: Whether vehicle actually went to a hospital
            hospital_name: Which hospital (if any)
            sos_type: Type of emergency claimed
        """
        self.profile_store.record_sos_event(
            vehicle_id=vehicle_id,
            sos_type=sos_type,
            was_genuine=1 if was_genuine else (0 if was_genuine is False else None),
            arrived_at_hospital=1 if arrived_at_hospital else 0,
            hospital_name=hospital_name
        )
        # Invalidate cache
        self._cache.pop(vehicle_id, None)

    def get_all_scores(self):
        """Return trust scores for all registered vehicles."""
        profiles = self.profile_store.list_active_profiles()
        results = {}
        for p in profiles:
            vid = p['vehicle_id']
            results[vid] = self.compute_trust_score(vid)
        return results
