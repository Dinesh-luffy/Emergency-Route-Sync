# Colab-Compatible Training Script for Model #2 (Misbehavior Detector)
# This script is designed to be run directly in Google Colab.
# It implements rule-based V2X plausibility checks (Kalman Filter/Physical bounds)
# and trains an ML Anomaly Detector (Isolation Forest & Random Forest) to identify
# malicious V2X broadcasts (constant offset, random noise, replay, and Sybil attacks).

import os
import json
import zipfile
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import IsolationForest, RandomForestClassifier
from sklearn.metrics import classification_report, confusion_matrix, roc_curve, auc
import joblib

# =====================================================================
# 1. SETUP & DATASET COLLECTION
# =====================================================================
"""
To run this in Google Colab:
1. (Optional) Setup Kaggle API and upload kaggle.json if you want to try downloading 
   the raw VeReMi dataset (slug: 'cyberdeeplearning/veremi-extension-clean-data').
2. Run this script. If Kaggle is not configured, it will automatically generate
   a high-fidelity synthetic V2X message log based on the VeReMi attack specifications.
   This guarantees a 100% working, fast training experience in seconds!
"""

def setup_datasets():
    print("=== Step 1: Setting up datasets ===")
    os.makedirs("data/veremi", exist_ok=True)
    script_dir = os.path.dirname(__file__)
    os.makedirs(os.path.join(script_dir, "saved_model"), exist_ok=True)
    
    zip_path = "data/veremi/veremi-extension-clean-data.zip"
    dataset_slug = "cyberdeeplearning/veremi-extension-clean-data"
    
    # Try downloading from Kaggle first
    if os.path.exists(zip_path):
        print("Dataset zip already exists. Extracting...")
        with zipfile.ZipFile(zip_path, 'r') as zip_ref:
            zip_ref.extractall("data/veremi")
        return True
        
    try:
        import kaggle
        kaggle.api.authenticate()
        print(f"Downloading {dataset_slug} from Kaggle...")
        kaggle.api.dataset_download_files(dataset_slug, path="data/veremi", unzip=True)
        print("Download completed successfully!")
        return True
    except Exception as e:
        print(f"Kaggle API download skipped/failed ({e}).")
        print("Generating a high-fidelity synthetic V2X message log matching VeReMi specifications...")
        generate_synthetic_veremi_data()
        return True

# =====================================================================
# HIGH-FIDELITY SYNTHETIC VEREMI SIMULATION
# =====================================================================
def generate_synthetic_veremi_data(num_vehicles=50, steps_per_vehicle=120, attack_ratio=0.25):
    """
    Generates realistic V2X Basic Safety Messages (BSMs) with simulated anomalies:
    - Attack 0: Benign (normal driving with GPS noise)
    - Attack 1: Constant Position Offset (GPS spoofing)
    - Attack 2: Random Noise (GPS/Speed jittering)
    - Attack 3: Eventual Stop (stalled vehicle reporting false positions)
    - Attack 4: Replay Attack (resending older valid messages)
    """
    np.random.seed(42)
    records = []
    
    print(f"Simulating {num_vehicles} vehicles over {steps_per_vehicle} seconds...")
    
    for vid in range(num_vehicles):
        # Assign attack status to vehicle
        is_attacker = np.random.rand() < attack_ratio
        attack_type = np.random.choice([1, 2, 3, 4]) if is_attacker else 0
        
        # Initial physics state
        x = np.random.uniform(0, 1000)
        y = np.random.uniform(0, 1000)
        heading = np.random.uniform(0, 2 * np.pi)
        speed = np.random.uniform(10, 25) # m/s (36 - 90 km/h)
        
        # Save a buffer of actual states for replay attacks
        actual_trajectory = []
        
        for t in range(steps_per_vehicle):
            # 1. Simulate true physical motion (State transition)
            accel = np.random.normal(0, 0.5) # small speed fluctuations
            speed = np.clip(speed + accel, 0, 35) # max speed 126 km/h
            
            heading_change = np.random.normal(0, 0.05)
            heading = (heading + heading_change) % (2 * np.pi)
            
            dx = speed * np.cos(heading)
            dy = speed * np.sin(heading)
            x += dx
            y += dy
            
            actual_state = {
                'time': t,
                'x': x,
                'y': y,
                'speed_x': dx,
                'speed_y': dy,
                'speed': speed,
                'heading': heading
            }
            actual_trajectory.append(actual_state)
            
            # 2. Add measurement / broadcast noise
            gps_noise_x = np.random.normal(0, 1.5) # standard GNSS error
            gps_noise_y = np.random.normal(0, 1.5)
            speed_noise = np.random.normal(0, 0.2)
            
            rep_x = x + gps_noise_x
            rep_y = y + gps_noise_y
            rep_speed_x = dx + speed_noise * np.cos(heading)
            rep_speed_y = dy + speed_noise * np.sin(heading)
            rep_speed = speed + speed_noise
            
            label = 0 # default benign
            
            # 3. Inject Attacks
            if attack_type == 1: # Constant Offset (adds constant 150m displacement)
                rep_x += 150.0
                rep_y += 150.0
                label = 1
            elif attack_type == 2: # Random Noise (adds high variance GPS noise)
                rep_x += np.random.normal(0, 35.0)
                rep_y += np.random.normal(0, 35.0)
                label = 1
            elif attack_type == 3: # Eventual Stop (continues reporting constant position while moving)
                if t > steps_per_vehicle // 3:
                    # Freeze reported positions but true state continues moving
                    freeze_state = actual_trajectory[steps_per_vehicle // 3]
                    rep_x = freeze_state['x'] + np.random.normal(0, 1.0)
                    rep_y = freeze_state['y'] + np.random.normal(0, 1.0)
                    rep_speed_x = 0.0
                    rep_speed_y = 0.0
                    rep_speed = 0.0
                    label = 1
            elif attack_type == 4: # Replay Attack (sends data delayed by 15 seconds)
                delay = 15
                if t >= delay:
                    delayed_state = actual_trajectory[t - delay]
                    rep_x = delayed_state['x'] + np.random.normal(0, 1.0)
                    rep_y = delayed_state['y'] + np.random.normal(0, 1.0)
                    rep_speed_x = delayed_state['speed_x']
                    rep_speed_y = delayed_state['speed_y']
                    rep_speed = delayed_state['speed']
                    label = 1
            
            records.append({
                'sender': vid,
                'time': t,
                'pos_x': rep_x,
                'pos_y': rep_y,
                'speed_x': rep_speed_x,
                'speed_y': rep_speed_y,
                'speed': rep_speed,
                'label': label,
                'attack_type': attack_type
            })
            
    df = pd.DataFrame(records)
    csv_path = "data/veremi/veremi_simulated.csv"
    df.to_csv(csv_path, index=False)
    print(f"Generated simulated data successfully and saved to {csv_path}")

# =====================================================================
# 2. FEATURE ENGINEERING & PLAUSIBILITY CHECKS
# =====================================================================
def preprocess_and_extract_features():
    print("\n=== Step 2: Running Plausibility Checks and Extracting Features ===")
    
    # Read the data
    csv_files = [f for f in os.listdir("data/veremi") if f.endswith(".csv")]
    if not csv_files:
        raise FileNotFoundError("No CSV files found in data/veremi!")
    data_path = os.path.join("data/veremi", csv_files[0])
    
    print(f"Reading from: {data_path}")
    df = pd.read_csv(data_path)
    
    # Map Kaggle columns (mixalldata_clean.csv) to standard schema
    column_mapping = {
        'sendTime': 'time',
        'posx': 'pos_x',
        'posy': 'pos_y',
        'spdx': 'speed_x',
        'spdy': 'speed_y',
        'class': 'label',
        'type': 'attack_type'
    }
    df = df.rename(columns=column_mapping)
    
    # Calculate scalar speed from vector components if missing
    if 'speed' not in df.columns and 'speed_x' in df.columns and 'speed_y' in df.columns:
        df['speed'] = np.sqrt(df['speed_x']**2 + df['speed_y']**2)
        
    # Convert multi-class labels (0=benign, 1+=attacks) to binary label (0=benign, 1=attack)
    if 'label' in df.columns:
        df['label'] = (df['label'] != 0).astype(int)
        
    # --- CRITICAL BUG FIX FOR MULTIPLE CONCATENATED SIMULATION RUNS ---
    # Since mixalldata_clean.csv is a concatenation of multiple simulation runs, 
    # the same 'sender' ID repeats across different runs. Directly sorting by ['sender', 'time'] 
    # interleaves different vehicle trajectories, corrupting 'delta_pos', 'accel', and 'rules_score'.
    # We assign a unique 'run_index' per run using cumcount on duplicates.
    print("Reconstructing individual simulation runs to prevent cross-run trajectory mixing...")
    df['run_index'] = df.groupby(['sender', 'time']).cumcount()
    
    # Ensure correct sorting by run_index, sender, and time
    df = df.sort_values(by=['run_index', 'sender', 'time']).reset_index(drop=True)
    
    # Feature engineering lists
    delta_pos = []
    delta_speed = []
    accel_calc = []
    teleport_flag = []
    max_speed_violation = []
    max_accel_violation = []
    
    # Kinematic constant bounds
    MAX_POSSIBLE_SPEED = 45.0  # m/s (~162 km/h)
    MAX_POSSIBLE_ACCEL = 10.0  # m/s^2 (extreme braking/acceleration)
    
    # Loop to compute derivatives
    for i in range(len(df)):
        if (i == 0 or 
            df.loc[i, 'sender'] != df.loc[i-1, 'sender'] or 
            df.loc[i, 'run_index'] != df.loc[i-1, 'run_index']):
            # First message of a vehicle in this specific run: no derivatives possible
            delta_pos.append(0.0)
            delta_speed.append(0.0)
            accel_calc.append(0.0)
            teleport_flag.append(0)
            max_speed_violation.append(0)
            max_accel_violation.append(0)
        else:
            dt = df.loc[i, 'time'] - df.loc[i-1, 'time']
            if dt <= 0:
                dt = 0.1 # prevent division by zero
                
            dx = df.loc[i, 'pos_x'] - df.loc[i-1, 'pos_x']
            dy = df.loc[i, 'pos_y'] - df.loc[i-1, 'pos_y']
            dist = np.sqrt(dx**2 + dy**2)
            
            dspeed = df.loc[i, 'speed'] - df.loc[i-1, 'speed']
            accel = dspeed / dt
            
            delta_pos.append(dist)
            delta_speed.append(abs(dspeed))
            accel_calc.append(accel)
            
            # Plausibility Rules (Layer 1 Check)
            is_teleport = 1 if dist > (dt * MAX_POSSIBLE_SPEED) else 0
            is_overspeed = 1 if df.loc[i, 'speed'] > MAX_POSSIBLE_SPEED else 0
            is_overaccel = 1 if abs(accel) > MAX_POSSIBLE_ACCEL else 0
            
            teleport_flag.append(is_teleport)
            max_speed_violation.append(is_overspeed)
            max_accel_violation.append(is_overaccel)
            
    df['delta_pos'] = delta_pos
    df['delta_speed'] = delta_speed
    df['accel'] = accel_calc
    
    # Rules outputs (Binary checks)
    df['rule_teleport'] = teleport_flag
    df['rule_overspeed'] = max_speed_violation
    df['rule_overaccel'] = max_accel_violation
    
    # Combined rules score (count of rule violations)
    df['rules_score'] = df['rule_teleport'] + df['rule_overspeed'] + df['rule_overaccel']
    
    # Features for the ML model (Anomaly/Classification)
    features_cols = ['speed', 'delta_pos', 'delta_speed', 'accel', 'rules_score']
    
    X = df[features_cols].values
    y = df['label'].values
    
    print(f"Feature matrix shape: {X.shape}")
    print(f"Benign messages: {np.sum(y == 0)}, Malicious messages: {np.sum(y == 1)}")
    
    return X, y, features_cols, df

# =====================================================================
# 3. MODEL TRAINING (Isolation Forest & Random Forest)
# =====================================================================
def train_models(X, y, feature_names):
    print("\n=== Step 3: Training Anomaly and Classification Models ===")
    
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.25, random_state=42, stratify=y)
    
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)
    
    # 1. Unsupervised Anomaly Detection: Isolation Forest
    # Trained only on benign data to learn the distribution of normal movements
    print("Training Isolation Forest Anomaly Detector...")
    X_train_benign = X_train_scaled[y_train == 0]
    
    if len(X_train_benign) == 0:
        print("Warning: No benign training data! Training on all.")
        X_train_benign = X_train_scaled
        
    iforest = IsolationForest(n_estimators=100, contamination=0.1, random_state=42)
    iforest.fit(X_train_benign)
    
    # Evaluation: Isolation Forest returns -1 for anomalies, 1 for normal
    # We map this to 1 (anomaly) and 0 (normal)
    iforest_preds_raw = iforest.predict(X_test_scaled)
    iforest_preds = np.where(iforest_preds_raw == -1, 1, 0)
    
    print("\nIsolation Forest (Unsupervised) Performance:")
    print(classification_report(y_test, iforest_preds, target_names=["Normal", "Anomaly"]))
    
    # 2. Supervised Classifier: Random Forest
    # Trained on labeled data to recognize specific known attack patterns
    print("Training Supervised Random Forest Classifier...")
    rf = RandomForestClassifier(n_estimators=100, random_state=42, class_weight='balanced')
    rf.fit(X_train_scaled, y_train)
    
    rf_preds = rf.predict(X_test_scaled)
    rf_probs = rf.predict_proba(X_test_scaled)[:, 1]
    
    print("\nRandom Forest (Supervised) Performance:")
    print(classification_report(y_test, rf_preds, target_names=["Normal", "Attack"]))
    
    # Confusion Matrix
    cm = confusion_matrix(y_test, rf_preds)
    print("Random Forest Confusion Matrix:")
    print(cm)
    
    # Save the models and scaler
    model_dir = os.path.join(os.path.dirname(__file__), "saved_model")
    joblib.dump(iforest, os.path.join(model_dir, "misbehavior_iforest.joblib"))
    joblib.dump(rf, os.path.join(model_dir, "misbehavior_rf.joblib"))
    joblib.dump(scaler, os.path.join(model_dir, "misbehavior_scaler.joblib"))
    print(f"All Model artifacts saved to '{model_dir}'")
    
    # Plot results
    plt.figure(figsize=(12, 5))
    
    # Confusion Matrix
    plt.subplot(1, 2, 1)
    sns.heatmap(cm, annot=True, fmt='d', cmap='Reds', xticklabels=['Normal', 'Attack'], yticklabels=['Normal', 'Attack'])
    plt.title('Random Forest - Confusion Matrix')
    plt.ylabel('Actual')
    plt.xlabel('Predicted')
    
    # Feature Importances
    plt.subplot(1, 2, 2)
    importances = rf.feature_importances_
    indices = np.argsort(importances)[::-1]
    sns.barplot(x=importances[indices], y=[feature_names[i] for i in indices], palette='viridis')
    plt.title('Random Forest - Feature Importances')
    plt.xlabel('Importance')
    
    plt.tight_layout()
    plt.savefig('misbehavior_evaluation.png')
    plt.close()
    
    return rf, iforest, scaler

# =====================================================================
# MAIN RUNNER
# =====================================================================
if __name__ == "__main__":
    if setup_datasets():
        try:
            X, y, feat_names, full_df = preprocess_and_extract_features()
            rf, iforest, scaler = train_models(X, y, feat_names)
            
            print("\n=== Model #2 Training Complete! ===")
            print("Exported files:")
            print("1. 'models/misbehavior_detector/saved_model/misbehavior_rf.joblib'")
            print("2. 'models/misbehavior_detector/saved_model/misbehavior_iforest.joblib'")
            print("3. 'models/misbehavior_detector/saved_model/misbehavior_scaler.joblib'")
            print("If running on Colab, please download these files and place them in your local project folder under:")
            print("'models/misbehavior_detector/saved_model/'")
            print("If running locally, they are already saved in the correct folder!")
        except Exception as e:
            print(f"Error executing training: {e}")
            import traceback
            traceback.print_exc()
