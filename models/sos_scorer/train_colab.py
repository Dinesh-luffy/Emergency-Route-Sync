# DEPRECATED / NOT USED IN PRODUCTION.
# See models/sos_scorer/inference.py for why this path is retired:
# the deterministic TrustScorer (app/services/trust_scorer.py) is the
# official v1 SOS scorer, and this synthetic training data includes
# biometric fields (heart_rate, hrv_rmssd, skin_conductance) that
# contradict the project's no-biometrics privacy design. Kept for
# historical record only; do not retrain or wire this back in.
import os
import numpy as np
import pandas as pd
import joblib
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, roc_auc_score
import lightgbm as lgb

# 10 features:
# 1: heading_to_hospital_deg
# 2: distance_to_hospital_km
# 3: speed_kmh
# 4: speed_vs_traffic_ratio
# 5: aggressive_driving_score
# 6: heart_rate
# 7: hrv_rmssd
# 8: skin_conductance
# 9: registration_match (bool->float)
# 10: trust_score

def generate_synthetic_data(n_samples=5000):
    np.random.seed(42)
    
    # 40% Genuine Medical SOS
    n_gen = int(n_samples * 0.40)
    # 35% Trolls (fake SOS)
    n_troll = int(n_samples * 0.35)
    # 25% Edge Cases (stuck in traffic genuine, or highway driving wrong way)
    n_edge = n_samples - n_gen - n_troll
    
    # Genuine
    gen_heading = np.random.normal(12, 8, n_gen).clip(0, 180)
    gen_dist = np.random.exponential(3, n_gen).clip(0.1, 50)
    gen_speed = np.random.normal(75, 20, n_gen).clip(0, 150)
    gen_ratio = np.random.normal(1.5, 0.3, n_gen).clip(0.5, 3.0)
    gen_agg = np.random.normal(0.6, 0.15, n_gen).clip(0, 1)
    gen_hr = np.random.normal(110, 15, n_gen).clip(60, 200) # Stressed HR
    gen_hrv = np.random.normal(25, 10, n_gen).clip(5, 100)  # Low HRV (stressed)
    gen_eda = np.random.normal(5.0, 1.5, n_gen).clip(0, 15) # High EDA
    gen_reg = np.random.choice([1.0, 0.0], n_gen, p=[0.7, 0.3]) # Often registered
    gen_trust = np.random.beta(8, 2, n_gen)
    gen_y = np.ones(n_gen)
    
    # Troll
    troll_heading = np.random.uniform(45, 180, n_troll)
    troll_dist = np.random.uniform(1, 30, n_troll)
    troll_speed = np.random.normal(40, 12, n_troll).clip(0, 150)
    troll_ratio = np.random.normal(1.0, 0.2, n_troll).clip(0.5, 3.0)
    troll_agg = np.random.normal(0.2, 0.1, n_troll).clip(0, 1)
    troll_hr = np.random.normal(75, 10, n_troll).clip(60, 200) # Normal HR
    troll_hrv = np.random.normal(60, 15, n_troll).clip(5, 100) # Normal HRV
    troll_eda = np.random.normal(1.5, 0.5, n_troll).clip(0, 15) # Low EDA
    troll_reg = np.random.choice([1.0, 0.0], n_troll, p=[0.1, 0.9])
    troll_trust = np.random.uniform(0.1, 0.7, n_troll)
    troll_y = np.zeros(n_troll)
    
    # Edge Cases (mixed signals)
    # E.g. heading to hospital but stuck in traffic (speed=0-20), still genuine
    # OR heading away from hospital but fast (highway), not genuine
    edge_heading = np.concatenate([np.random.normal(10, 5, int(n_edge/2)).clip(0,180), 
                                   np.random.uniform(90, 180, n_edge - int(n_edge/2))])
    edge_speed = np.concatenate([np.random.normal(15, 10, int(n_edge/2)).clip(0,150),
                                 np.random.normal(100, 20, n_edge - int(n_edge/2)).clip(0,150)])
    edge_y = np.concatenate([np.ones(int(n_edge/2)), np.zeros(n_edge - int(n_edge/2))])
    
    edge_dist = np.random.uniform(1, 15, n_edge)
    edge_ratio = np.random.normal(1.0, 0.3, n_edge).clip(0.5, 3.0)
    edge_agg = np.random.uniform(0, 1, n_edge)
    edge_hr = np.random.normal(90, 20, n_edge).clip(60, 200)
    edge_hrv = np.random.normal(40, 20, n_edge).clip(5, 100)
    edge_eda = np.random.normal(3.0, 2.0, n_edge).clip(0, 15)
    edge_reg = np.random.choice([1.0, 0.0], n_edge, p=[0.3, 0.7])
    edge_trust = np.random.uniform(0.3, 0.9, n_edge)

    X = np.vstack([
        np.concatenate([gen_heading, troll_heading, edge_heading]),
        np.concatenate([gen_dist, troll_dist, edge_dist]),
        np.concatenate([gen_speed, troll_speed, edge_speed]),
        np.concatenate([gen_ratio, troll_ratio, edge_ratio]),
        np.concatenate([gen_agg, troll_agg, edge_agg]),
        np.concatenate([gen_hr, troll_hr, edge_hr]),
        np.concatenate([gen_hrv, troll_hrv, edge_hrv]),
        np.concatenate([gen_eda, troll_eda, edge_eda]),
        np.concatenate([gen_reg, troll_reg, edge_reg]),
        np.concatenate([gen_trust, troll_trust, edge_trust])
    ]).T
    y = np.concatenate([gen_y, troll_y, edge_y])
    
    # Optional missing biometrics: set HR, HRV, EDA to -1 for 30% of data to train robustly
    mask = np.random.rand(n_samples) < 0.3
    X[mask, 5:8] = -1.0
    
    return X, y

if __name__ == "__main__":
    print("Generating synthetic data for SOS Scorer v1.4...")
    X, y = generate_synthetic_data(10000)
    
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    
    print("Training LightGBM model...")
    # Using sklearn wrapper
    model = lgb.LGBMClassifier(
        n_estimators=100,
        learning_rate=0.05,
        max_depth=5,
        random_state=42,
        verbosity=-1
    )
    model.fit(X_train, y_train)
    
    preds = model.predict(X_test)
    probs = model.predict_proba(X_test)[:, 1]
    
    print("Evaluation:")
    print(classification_report(y_test, preds))
    print(f"ROC AUC Score: {roc_auc_score(y_test, probs):.4f}")
    
    # Save model
    save_dir = os.path.join(os.path.dirname(__file__), "saved_model")
    os.makedirs(save_dir, exist_ok=True)
    model_path = os.path.join(save_dir, "sos_scorer_lgbm.joblib")
    joblib.dump(model, model_path)
    print(f"Model saved to {model_path}")
