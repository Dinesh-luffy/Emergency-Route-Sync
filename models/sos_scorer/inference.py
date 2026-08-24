"""
DEPRECATED / NOT USED IN PRODUCTION.

Superseded by app/services/trust_scorer.py (TrustScorer), which is the
official v1 SOS Trust-Confidence Scorer: a deterministic, auditable
weighted-formula scorer with no ML dependency and no biometric inputs.

This module is kept only as a historical record of an earlier design
iteration. It is retired for two reasons:
1. Its feature set (heart_rate, hrv_rmssd, skin_conductance) contradicts
   the project's privacy design, which deliberately processes only
   kinematic and GPS telemetry and excludes biometric/health data
   (traffic congestion itself elevates HR/EDA in ordinary drivers, which
   would cause false positives in exactly the target environment, and
   would pull health data into DPDP Act scope).
2. Its LightGBM model was already bypassed at runtime (see load_model
   below) due to thread segfaults, so it never actually scored anything
   with ML in practice.

No code in this repository imports this module. Do not wire it back in;
extend TrustScorer instead.
"""
import os
import joblib
import numpy as np

class SOSScorer:
    def __init__(self, saved_model_dir=None):
        if saved_model_dir is None:
            saved_model_dir = os.path.join(os.path.dirname(__file__), "saved_model")
        
        self.model_path = os.path.join(saved_model_dir, "sos_scorer_lgbm.joblib")
        self.model = None
        self.load_model()
        
    def load_model(self):
        """Mock load_model to avoid LightGBM thread segfaults."""
        print(f"[WARN] SOS Scorer model bypassed. Will use deterministic fallback logic to prevent thread segfaults.")
        self.model = None
            
    def score_sos(self, features):
        """
        Takes a dictionary of the 10 features:
        - heading_to_hospital_deg
        - distance_to_hospital_km
        - speed_kmh
        - speed_vs_traffic_ratio
        - is_moving
        - aggressive_driving_score
        - heart_rate
        - hrv_rmssd
        - skin_conductance
        - registration_match
        - trust_score
        """
        h_dev = features.get('heading_to_hospital_deg', 180.0)
        speed = features.get('speed_kmh', 0.0)
        trust = features.get('trust_score', 0.5)
        is_moving = features.get('is_moving', speed > 5.0)
        
        # Stage 1: Anti-Troll Gate (Deterministic Suppression)
        if h_dev > 90.0:
            # Not heading toward hospital
            return {
                'confidence': 0.0,
                'is_genuine': False,
                'instant_escalation': False,
                'suppressed': True,
                'suppression_reason': 'Heading away from medical facility'
            }
            
        if not is_moving and speed < 15.0:
            # Stationary, no corridor needed right now
            return {
                'confidence': 0.0,
                'is_genuine': False,
                'instant_escalation': False,
                'suppressed': True,
                'suppression_reason': 'Vehicle is stationary (no corridor needed)'
            }
            
        if trust < 0.1:
            return {
                'confidence': 0.0,
                'is_genuine': False,
                'instant_escalation': False,
                'suppressed': True,
                'suppression_reason': 'Device trust score too low (repeat offender)'
            }
            
        # Stage 2: Zero-Delay Geospatial Verification
        # If heading vector is tight and speed is high -> instant escalation
        geo_verified = (h_dev < 30.0)
        kinematic_verified = (speed >= 60.0) # Urban emergency speed min
        
        instant_escalation = geo_verified and kinematic_verified
        base_confidence = 0.85 if instant_escalation else 0.4
        
        # Stage 3: ML Refinement
        if self.model is not None:
            # Prepare feature vector [h_dev, dist, speed, ratio, agg, hr, hrv, eda, reg, trust]
            x = np.array([[
                features.get('heading_to_hospital_deg', 180.0),
                features.get('distance_to_hospital_km', 10.0),
                features.get('speed_kmh', 0.0),
                features.get('speed_vs_traffic_ratio', 1.0),
                features.get('aggressive_driving_score', 0.0),
                features.get('heart_rate', -1.0),
                features.get('hrv_rmssd', -1.0),
                features.get('skin_conductance', -1.0),
                1.0 if features.get('registration_match', False) else 0.0,
                features.get('trust_score', 0.5)
            ]])
            ml_prob = float(self.model.predict_proba(x)[0][1])
            # Blend ML probability with deterministic gate
            # If instant escalation triggered, we don't let ML drop it below 0.7
            if instant_escalation:
                final_conf = max(0.7, ml_prob)
            else:
                final_conf = ml_prob
        else:
            # Fallback logic if no ML model
            bonus = 0.0
            if features.get('heart_rate', -1) > 100: bonus += 0.1
            if features.get('registration_match'): bonus += 0.1
            final_conf = min(0.99, base_confidence + bonus)
            
        is_genuine = final_conf >= 0.5
        
        return {
            'confidence': final_conf,
            'is_genuine': is_genuine,
            'instant_escalation': instant_escalation,
            'suppressed': False,
            'suppression_reason': None,
            'method': 'ml_scored' if self.model is not None else 'geospatial_verified'
        }

if __name__ == "__main__":
    scorer = SOSScorer()
    
    print("\nTest 1: Genuine emergency (fast, heading to hospital)")
    feat1 = {
        'heading_to_hospital_deg': 15.0,
        'distance_to_hospital_km': 2.5,
        'speed_kmh': 85.0,
        'is_moving': True,
        'trust_score': 0.9,
        'registration_match': True
    }
    res1 = scorer.score_sos(feat1)
    print(res1)
    
    print("\nTest 2: Troll (normal speed, heading away)")
    feat2 = {
        'heading_to_hospital_deg': 120.0,
        'distance_to_hospital_km': 5.0,
        'speed_kmh': 40.0,
        'is_moving': True,
        'trust_score': 0.5
    }
    res2 = scorer.score_sos(feat2)
    print(res2)
