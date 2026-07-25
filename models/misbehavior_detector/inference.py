import os
import numpy as np
import joblib

class MisbehaviorDetector:
    def __init__(self, saved_model_dir=None):
        """
        Inference wrapper for the Misbehavior Detector models.
        Loads the trained Isolation Forest (unsupervised), Random Forest (supervised), 
        and Scaler models. Maintains state (history) per sender to calculate velocity 
        and position derivatives in real-time.
        
        - saved_model_dir: Path to the directory containing the model files.
                           Defaults to the relative 'saved_model' directory.
        """
        if saved_model_dir is None:
            # Default to the 'saved_model' folder relative to this script
            saved_model_dir = os.path.join(os.path.dirname(__file__), "saved_model")
            
        self.saved_model_dir = saved_model_dir
        
        # Paths to model artifacts
        self.rf_path = os.path.join(saved_model_dir, "misbehavior_rf.joblib")
        self.iforest_path = os.path.join(saved_model_dir, "misbehavior_iforest.joblib")
        self.scaler_path = os.path.join(saved_model_dir, "misbehavior_scaler.joblib")
        
        # Initialize placeholders
        self.rf_model = None
        self.iforest_model = None
        self.scaler = None
        
        # Kinematic constant bounds
        self.MAX_POSSIBLE_SPEED = 45.0  # m/s (~162 km/h)
        self.MAX_POSSIBLE_ACCEL = 10.0  # m/s^2 (extreme acceleration/deceleration)
        
        # Stateful tracker for senders: {sender_id: {'time': t, 'pos_x': x, 'pos_y': y, 'speed': s}}
        self.sender_history = {}
        
        self.load_models()

    def load_models(self):
        """Loads the Random Forest, Isolation Forest, and Scaler models."""
        print(f"Loading misbehavior detector models from: {self.saved_model_dir}")
        
        # Load Random Forest (Supervised)
        if os.path.exists(self.rf_path):
            try:
                self.rf_model = joblib.load(self.rf_path)
                print("[OK] Supervised Random Forest model loaded successfully.")
            except Exception as e:
                print(f"[ERR] Failed to load Random Forest model: {e}")
        else:
            print(f"[WARN] Random Forest model not found at {self.rf_path}")
            
        # Load Isolation Forest (Unsupervised)
        if os.path.exists(self.iforest_path):
            try:
                self.iforest_model = joblib.load(self.iforest_path)
                print("[OK] Unsupervised Isolation Forest model loaded successfully.")
            except Exception as e:
                print(f"[ERR] Failed to load Isolation Forest model: {e}")
        else:
            print(f"[WARN] Isolation Forest model not found at {self.iforest_path}")
            
        # Load Scaler
        if os.path.exists(self.scaler_path):
            try:
                self.scaler = joblib.load(self.scaler_path)
                print("[OK] StandardScaler loaded successfully.")
            except Exception as e:
                print(f"[ERR] Failed to load Scaler: {e}")
        else:
            print(f"[WARN] Scaler file not found at {self.scaler_path}")

    def clear_history(self, sender_id=None):
        """Clears kinematic tracking history for a specific sender, or all senders if sender_id is None."""
        if sender_id is not None:
            if sender_id in self.sender_history:
                del self.sender_history[sender_id]
        else:
            self.sender_history.clear()

    def process_message(self, msg):
        """
        Processes an incoming V2X message, extracts features, updates sender history,
        runs plausibility rules, and outputs predictions from the models.
        
        - msg: dict containing:
          - 'sender': unique sender identifier
          - 'time': timestamp (float/int)
          - 'pos_x': reported X position (float)
          - 'pos_y': reported Y position (float)
          - 'speed': reported scalar speed (float)
          - 'speed_x': (optional) reported X velocity component
          - 'speed_y': (optional) reported Y velocity component
          
        Returns a dictionary containing:
          - 'sender': sender ID
          - 'is_misbehavior': bool, combined rule + model decision
          - 'rules_score': count of rule violations (0-3)
          - 'rule_teleport': bool
          - 'rule_overspeed': bool
          - 'rule_overaccel': bool
          - 'rf_confidence': float, probability of attack from Supervised RF
          - 'iforest_anomaly': bool, True if Isolation Forest flags as anomaly
          - 'features': dict of extracted features used for inference
        """
        sender_id = msg['sender']
        t = msg['time']
        x = msg['pos_x']
        y = msg['pos_y']
        
        # Get scalar speed (calculate if not explicitly provided but components exist)
        speed = msg.get('speed')
        if speed is None:
            if 'speed_x' in msg and 'speed_y' in msg:
                speed = np.sqrt(msg['speed_x']**2 + msg['speed_y']**2)
            else:
                speed = 0.0
                
        # Initialize features
        delta_pos = 0.0
        delta_speed = 0.0
        accel = 0.0
        
        # Check if we have history for this sender
        if sender_id in self.sender_history:
            prev = self.sender_history[sender_id]
            dt = t - prev['time']
            if dt <= 0:
                dt = 0.1  # Avoid division by zero
                
            dx = x - prev['pos_x']
            dy = y - prev['pos_y']
            dist = np.sqrt(dx**2 + dy**2)
            
            dspeed = speed - prev['speed']
            calc_accel = dspeed / dt
            
            delta_pos = dist
            delta_speed = abs(dspeed)
            accel = calc_accel
            
        # Update history
        self.sender_history[sender_id] = {
            'time': t,
            'pos_x': x,
            'pos_y': y,
            'speed': speed
        }
        
        # 1. Plausibility Rules (Layer 1 Check)
        # We need dt to evaluate teleportation. If first message, dt is effectively undefined.
        # But we can check speed and accel bounds.
        has_history = (sender_id in self.sender_history) and ('prev' in locals())
        dt_val = t - prev['time'] if has_history else 1.0
        is_teleport = 1 if (delta_pos > (dt_val * self.MAX_POSSIBLE_SPEED) and has_history) else 0
        is_overspeed = 1 if speed > self.MAX_POSSIBLE_SPEED else 0
        is_overaccel = 1 if (abs(accel) > self.MAX_POSSIBLE_ACCEL and has_history) else 0
        
        rules_score = is_teleport + is_overspeed + is_overaccel
        
        # Features array corresponding to: ['speed', 'delta_pos', 'delta_speed', 'accel', 'rules_score']
        feature_vector = np.array([speed, delta_pos, delta_speed, accel, float(rules_score)]).reshape(1, -1)
        
        # Model predictions
        rf_confidence = 0.0
        rf_pred = 0
        iforest_anomaly = False
        
        # Scale features if scaler is loaded
        if self.scaler is not None:
            try:
                feature_vector_scaled = self.scaler.transform(feature_vector)
                
                # Predict Random Forest
                if self.rf_model is not None:
                    rf_confidence = float(self.rf_model.predict_proba(feature_vector_scaled)[0][1])
                    rf_pred = int(self.rf_model.predict(feature_vector_scaled)[0])
                    
                # Predict Isolation Forest
                if self.iforest_model is not None:
                    iforest_preds_raw = self.iforest_model.predict(feature_vector_scaled)[0]
                    # -1 is anomaly, 1 is normal
                    iforest_anomaly = (iforest_preds_raw == -1)
            except Exception as e:
                print(f"[ERR] Inference model execution failed: {e}")
                
        # Combined decision:
        # If rules flag an obvious violation (rules_score >= 1), or RF is confident (> 0.5),
        # or Isolation Forest flags it and RF has moderate suspicion (> 0.3)
        is_misbehavior = False
        if rules_score >= 1:
            is_misbehavior = True
        elif rf_pred == 1:
            is_misbehavior = True
        elif iforest_anomaly and rf_confidence > 0.3:
            is_misbehavior = True
            
        return {
            'sender': sender_id,
            'is_misbehavior': is_misbehavior,
            'rules_score': rules_score,
            'rule_teleport': bool(is_teleport),
            'rule_overspeed': bool(is_overspeed),
            'rule_overaccel': bool(is_overaccel),
            'rf_confidence': rf_confidence,
            'iforest_anomaly': iforest_anomaly,
            'features': {
                'speed': speed,
                'delta_pos': delta_pos,
                'delta_speed': delta_speed,
                'accel': accel,
                'rules_score': rules_score
            }
        }

# =====================================================================
# SELF-TEST CODE
# =====================================================================
if __name__ == "__main__":
    print("=== Running Misbehavior Detector Self-Test ===")
    
    # Instantiate detector
    detector = MisbehaviorDetector()
    
    # 1. Normal driving messages from sender 101 (20 m/s moving along X axis, dt=0.1s)
    # At 20 m/s, vehicle covers 2.0 meters every 0.1s.
    msgs_normal = [
        {'sender': 101, 'time': 0.1, 'pos_x': 100.0, 'pos_y': 200.0, 'speed': 20.0},
        {'sender': 101, 'time': 0.2, 'pos_x': 102.0, 'pos_y': 200.0, 'speed': 20.0},
        {'sender': 101, 'time': 0.3, 'pos_x': 104.0, 'pos_y': 200.0, 'speed': 20.1},
        {'sender': 101, 'time': 0.4, 'pos_x': 106.0, 'pos_y': 200.0, 'speed': 20.0},
    ]
    
    print("\n--- Test 1: Normal V2X Stream ---")
    for m in msgs_normal:
        res = detector.process_message(m)
        print(f"Time {m['time']:.1f}: Speed={m['speed']} m/s. Misbehavior: {res['is_misbehavior']} (RF Conf: {res['rf_confidence']:.3f}, Rules Score: {res['rules_score']}, IForest: {'Anomaly' if res['iforest_anomaly'] else 'Normal'})")
        
    # 2. Overspeed attack (sender 102 reporting impossible speed)
    print("\n--- Test 2: Overspeed Attack ---")
    msg_overspeed = {'sender': 102, 'time': 0.1, 'pos_x': 500.0, 'pos_y': 500.0, 'speed': 85.0} # 85m/s = 306 km/h
    res_overspeed = detector.process_message(msg_overspeed)
    print(f"Sender 102: Speed={msg_overspeed['speed']} m/s. Misbehavior: {res_overspeed['is_misbehavior']} (Rules: {res_overspeed['rules_score']}, Overspeed flag: {res_overspeed['rule_overspeed']})")
    
    # 3. GPS Teleportation/Jump attack (sender 101 suddenly reports coordinates 50m away in 0.1s)
    # 50m in 0.1s = 500 m/s (1800 km/h)
    print("\n--- Test 3: GPS Teleportation Attack ---")
    msg_teleport = {'sender': 101, 'time': 0.5, 'pos_x': 156.0, 'pos_y': 200.0, 'speed': 20.0} 
    res_teleport = detector.process_message(msg_teleport)
    print(f"Sender 101: Jumped 50m. Misbehavior: {res_teleport['is_misbehavior']} (Rules: {res_teleport['rules_score']}, Teleport flag: {res_teleport['rule_teleport']})")
    
    # 4. Sudden Deceleration/Extreme brake attack (sender 101 reports speed drop of 30 m/s in 0.1s)
    print("\n--- Test 4: Extreme Acceleration/Deceleration Attack ---")
    # Reset sender 101 to normal first
    detector.clear_history(101)
    detector.process_message({'sender': 101, 'time': 0.1, 'pos_x': 100.0, 'pos_y': 200.0, 'speed': 35.0})
    msg_decel = {'sender': 101, 'time': 0.2, 'pos_x': 103.5, 'pos_y': 200.0, 'speed': 5.0} 
    res_decel = detector.process_message(msg_decel)
    print(f"Sender 101: Speed dropped 30 m/s in 0.1s. Misbehavior: {res_decel['is_misbehavior']} (Rules: {res_decel['rules_score']}, Overaccel flag: {res_decel['rule_overaccel']})")
    
    print("\nSelf-test finished. Note: If models and scaler files are not loaded, predictions default to rule-based fallback.")

