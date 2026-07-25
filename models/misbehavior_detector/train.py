"""
Model 2: Misbehavior/Spoofing Detection - TensorFlow Lite Training & Export Scaffolding

This script trains an ensemble (Isolation Forest + Random Forest) for detecting
V2X message spoofing/misbehavior and exports to TensorFlow Lite.

Inputs:
- Telemetry metadata from V2X messages (BSMs)
- Features: speed, position delta, speed delta, acceleration, rule violations
- Checks for GPS/IMU mismatch, physically impossible jumps

Datasets:
- VeReMi Extension / NextGen (standard V2X misbehavior benchmark)
- Generated on LuST scenario (consistent with our simulation)

Attack Types:
- Constant offset
- Random
- Eventual stop
- DoS
- Sybil
- Data replay
"""
import os
import json
import warnings
from pathlib import Path
from typing import Tuple, Dict, Any, List, Optional

import numpy as np
import pandas as pd
import joblib
from sklearn.ensemble import RandomForestClassifier, IsolationForest
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.metrics import classification_report, confusion_matrix, roc_auc_score
from sklearn.utils.class_weight import compute_class_weight

# TensorFlow / Keras
try:
    import tensorflow as tf
    from tensorflow import keras
    from tensorflow.keras import layers, models, callbacks
    HAS_TF = True
except ImportError:
    HAS_TF = False

# ONNX export
try:
    import onnx
    import onnxmltools
    from onnxmltools.convert import convert_sklearn
    from onnxmltools.convert.common.data_types import FloatTensorType
    HAS_ONNX = True
except ImportError:
    HAS_ONNX = False


# ============================================================================
# CONFIGURATION
# ============================================================================
class Config:
    # Features (from VeReMi + plausibility rules)
    FEATURE_COLS = [
        'speed',           # Reported speed (m/s)
        'delta_pos',       # Distance from previous position (m)
        'delta_speed',     # Speed change (m/s)
        'accel',           # Calculated acceleration (m/s^2)
        'rules_score',     # Number of plausibility rule violations (0-3)
    ]
    N_FEATURES = len(FEATURE_COLS)

    # Kinematic bounds (Layer 1 rules)
    MAX_SPEED = 45.0       # m/s (~162 km/h)
    MAX_ACCEL = 10.0       # m/s^2
    MAX_POS_JUMP = 50.0    # Max position change per 100ms (m)

    # Paths
    DATA_DIR = Path("./data/processed")
    MODEL_DIR = Path("./models/misbehavior_detector/saved_model")

    # Training
    RF_N_ESTIMATORS = 200
    RF_MAX_DEPTH = 15
    RF_CLASS_WEIGHT = "balanced"
    IFOREST_CONTAMINATION = 0.01
    IFOREST_N_ESTIMATORS = 200
    RANDOM_STATE = 42

    # TFLite
    TFLITE_OPTIMIZE = True


CONFIG = Config()


# ============================================================================
# PLAUSIBILITY RULES (Layer 1 - Runs before ML)
# ============================================================================
class PlausibilityRules:
    """Rule-based checks for obvious violations (no ML needed)."""

    def __init__(self, max_speed=45.0, max_accel=10.0, max_pos_jump=50.0):
        self.max_speed = max_speed
        self.max_accel = max_accel
        self.max_pos_jump = max_pos_jump

    def check_message(self, msg: Dict[str, Any], prev_msg: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
        """
        Run plausibility checks on a V2X message.

        Returns dict with rule violations.
        """
        violations = {
            'overspeed': False,
            'teleport': False,
            'overaccel': False,
            'rules_score': 0,
        }

        speed = msg.get('speed', 0.0)

        # 1. Overspeed check
        if speed > self.max_speed:
            violations['overspeed'] = True
            violations['rules_score'] += 1

        if prev_msg is not None:
            dt = msg.get('time', 0) - prev_msg.get('time', 0)
            if dt <= 0:
                dt = 0.1

            # 2. Teleportation check (GPS jump)
            dx = msg.get('pos_x', 0) - prev_msg.get('pos_x', 0)
            dy = msg.get('pos_y', 0) - prev_msg.get('pos_y', 0)
            dist = np.sqrt(dx**2 + dy**2)
            max_allowed = dt * self.max_speed

            if dist > max_allowed:
                violations['teleport'] = True
                violations['rules_score'] += 1

            # 3. Overacceleration check
            dspeed = speed - prev_msg.get('speed', 0)
            accel = dspeed / dt
            if abs(accel) > self.max_accel:
                violations['overaccel'] = True
                violations['rules_score'] += 1

        return violations


# ============================================================================
# DATA LOADING & PREPROCESSING
# ============================================================================
def load_veremi_data(data_path: Path) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Load VeReMi Extension dataset.

    Expected columns:
    sender, sendTime, pos_x, pos_y, speed_x, speed_y, class, attack_type

    class: 0 = benign, 1 = attack
    attack_type: constant, random, eventual_stop, dos, sybil, replay
    """
    print(f"Loading VeReMi data from {data_path}...")

    if data_path.suffix == ".csv":
        df = pd.read_csv(data_path)
    elif data_path.suffix == ".parquet":
        df = pd.read_parquet(data_path)
    else:
        raise ValueError(f"Unsupported format: {data_path.suffix}")

    # Verify required columns
    required = ['sender', 'sendTime', 'pos_x', 'pos_y', 'speed_x', 'speed_y', 'class']
    for col in required:
        if col not in df.columns:
            raise ValueError(f"Missing required column: {col}")

    # Sort by sender and time
    df = df.sort_values(['sender', 'sendTime']).reset_index(drop=True)

    # Compute scalar speed
    df['speed'] = np.sqrt(df['speed_x']**2 + df['speed_y']**2)

    # Feature engineering per sender
    all_features = []
    all_labels = []
    all_attack_types = []

    rules = PlausibilityRules()

    for sender_id, group in df.groupby('sender'):
        group = group.reset_index(drop=True)

        prev = None
        for _, row in group.iterrows():
            msg = row.to_dict()

            # Plausibility rules
            violations = rules.check_message(msg, prev)

            # Feature vector
            feat = [
                msg['speed'],
                violations.get('delta_pos', 0),
                violations.get('delta_speed', 0),
                violations.get('accel', 0),
                violations['rules_score'],
            ]

            all_features.append(feat)
            all_labels.append(row['class'])  # 0=benign, 1=attack
            all_attack_types.append(row.get('attack_type', 'benign'))

            prev = msg

    X = np.array(all_features)
    y = np.array(all_labels)
    attack_types = np.array(all_attack_types)

    print(f"Total samples: {len(X)}")
    print(f"Benign: {np.sum(y==0)}, Attacks: {np.sum(y==1)}")
    print(f"Attack types: {np.unique(attack_types[attack_types != 'benign'])}")

    return X, y, attack_types


def create_synthetic_benign_data(n_samples: int = 10000) -> Tuple[np.ndarray, np.ndarray]:
    """Generate synthetic benign driving data for Isolation Forest training."""
    np.random.seed(CONFIG.RANDOM_STATE)

    # Normal driving patterns
    speeds = np.random.normal(20, 5, n_samples)  # ~72 km/h mean
    speeds = np.clip(speeds, 0, 35)

    # Small position changes
    dt = 0.1
    delta_pos = speeds * dt + np.random.normal(0, 0.5, n_samples)

    # Smooth speed changes
    delta_speed = np.random.normal(0, 1.0, n_samples)
    accel = delta_speed / dt

    # No rule violations for benign
    rules_score = np.zeros(n_samples)

    X = np.column_stack([speeds, delta_pos, delta_speed, accel, rules_score])
    y = np.zeros(n_samples)  # All benign

    return X, y


# ============================================================================
# MODEL TRAINING
# ============================================================================
def train_supervised_rf(
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_val: np.ndarray,
    y_val: np.ndarray,
) -> Tuple[RandomForestClassifier, StandardScaler]:
    """Train supervised Random Forest on labeled VeReMi data."""
    print("\n=== Training Supervised Random Forest ===")

    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_val_scaled = scaler.transform(X_val)

    class_weights = compute_class_weight('balanced', classes=np.unique(y_train), y=y_train)
    class_weight_dict = {i: w for i, w in enumerate(class_weights)}

    rf = RandomForestClassifier(
        n_estimators=CONFIG.RF_N_ESTIMATORS,
        max_depth=CONFIG.RF_MAX_DEPTH,
        class_weight=class_weight_dict,
        random_state=CONFIG.RANDOM_STATE,
        n_jobs=-1,
        verbose=1,
    )

    rf.fit(X_train_scaled, y_train)

    val_pred = rf.predict(X_val_scaled)
    val_prob = rf.predict_proba(X_val_scaled)[:, 1]

    print("\nValidation Results (Supervised RF):")
    print(classification_report(y_val, val_pred))
    print(f"ROC-AUC: {roc_auc_score(y_val, val_prob):.4f}")

    return rf, scaler


def train_isolation_forest(X_train_benign: np.ndarray) -> Tuple[IsolationForest, StandardScaler]:
    """Train Isolation Forest on benign-only data for anomaly detection."""
    print("\n=== Training Isolation Forest (Unsupervised) ===")

    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train_benign)

    iforest = IsolationForest(
        n_estimators=CONFIG.IFOREST_N_ESTIMATORS,
        contamination=CONFIG.IFOREST_CONTAMINATION,
        random_state=CONFIG.RANDOM_STATE,
        n_jobs=-1,
        verbose=1,
    )

    iforest.fit(X_train_scaled)

    # Check anomaly scores on training data
    scores = iforest.decision_function(X_train_scaled)
    preds = iforest.predict(X_train_scaled)
    n_anomalies = np.sum(preds == -1)
    print(f"Anomalies detected in benign training data: {n_anomalies} ({n_anomalies/len(X_train_scaled)*100:.1f}%)")

    return iforest, scaler


# ============================================================================
# EXPORT
# ============================================================================
def export_models(
    rf: RandomForestClassifier,
    rf_scaler: StandardScaler,
    iforest: IsolationForest,
    iforest_scaler: StandardScaler,
    model_dir: Path,
):
    """Export all models to joblib, ONNX, and TFLite."""
    model_dir.mkdir(parents=True, exist_ok=True)

    # Joblib
    joblib.dump(rf, model_dir / "misbehavior_rf.joblib")
    joblib.dump(rf_scaler, model_dir / "misbehavior_scaler.joblib")
    joblib.dump(iforest, model_dir / "misbehavior_iforest.joblib")
    joblib.dump(iforest_scaler, model_dir / "misbehavior_iforest_scaler.joblib")
    print(f"Joblib models saved to {model_dir}")

    # ONNX for RF
    if HAS_ONNX:
        from sklearn.pipeline import Pipeline
        pipeline = Pipeline([('scaler', rf_scaler), ('rf', rf)])
        initial_type = [('float_input', FloatTensorType([None, CONFIG.N_FEATURES]))]
        onnx_model = convert_sklearn(pipeline, initial_types=initial_type, target_opset=12)
        onnxmltools.utils.save_model(onnx_model, str(model_dir / "misbehavior_rf.onnx"))
        print(f"ONNX RF saved to {model_dir}/misbehavior_rf.onnx")

    # TFLite for a simple neural net version (optional)
    if HAS_TF:
        print("Creating lightweight NN for TFLite export...")
        nn_model = keras.Sequential([
            layers.Input(shape=(CONFIG.N_FEATURES,)),
            layers.Dense(64, activation='relu'),
            layers.Dropout(0.2),
            layers.Dense(32, activation='relu'),
            layers.Dense(1, activation='sigmoid'),
        ])
        nn_model.compile(optimizer='adam', loss='binary_crossentropy', metrics=['accuracy', keras.metrics.AUC()])

        # Train quickly on scaled data
        # In production, train properly with validation
        nn_model.fit(rf_scaler.transform(X_train), y_train, epochs=20, batch_size=64, verbose=0)

        converter = tf.lite.TFLiteConverter.from_keras_model(nn_model)
        if CONFIG.TFLITE_OPTIMIZE:
            converter.optimizations = [tf.lite.Optimize.DEFAULT]
        tflite_model = converter.convert()

        (model_dir / "misbehavior_nn.tflite").write_bytes(tflite_model)
        print(f"TFLite NN saved to {model_dir}/misbehavior_nn.tflite")


# ============================================================================
# MAIN
# ============================================================================
def main():
    CONFIG.MODEL_DIR.mkdir(parents=True, exist_ok=True)

    # 1. Load VeReMi data
    veremi_path = CONFIG.DATA_DIR / "veremi" / "veremi_extension.csv"
    if veremi_path.exists():
        X, y, attack_types = load_veremi_data(veremi_path)
    else:
        print(f"VeReMi data not found at {veremi_path}")
        print("Expected: VeReMi Extension dataset from Kaggle/Zenodo")
        return

    # 2. Split by attack type for per-type evaluation
    # Train/test split preserving attack type distribution
    X_train, X_test, y_train, y_test, at_train, at_test = train_test_split(
        X, y, attack_types, test_size=0.2, stratify=y, random_state=CONFIG.RANDOM_STATE
    )
    X_train, X_val, y_train, y_val, _, _ = train_test_split(
        X_train, y_train, attack_types[:len(X_train)], test_size=0.15, stratify=y_train, random_state=CONFIG.RANDOM_STATE
    )

    print(f"Train: {len(X_train)}, Val: {len(X_val)}, Test: {len(X_test)}")

    # 3. Train supervised RF (on all labeled data)
    rf, rf_scaler = train_supervised_rf(X_train, y_train, X_val, y_val)

    # 4. Train Isolation Forest (on benign only)
    benign_mask = y_train == 0
    X_train_benign = X_train[benign_mask]
    iforest, iforest_scaler = train_isolation_forest(X_train_benign)

    # 5. Final evaluation on test set
    print("\n=== Final Test Evaluation ===")

    # RF
    X_test_scaled = rf_scaler.transform(X_test)
    rf_pred = rf.predict(X_test_scaled)
    rf_prob = rf.predict_proba(X_test_scaled)[:, 1]

    print("Supervised RF Test Results:")
    print(classification_report(y_test, rf_pred))
    print(f"ROC-AUC: {roc_auc_score(y_test, rf_prob):.4f}")

    # Per-attack-type metrics
    for at in np.unique(at_test):
        if at == 'benign':
            continue
        mask = at_test == at
        if np.sum(mask) > 0:
            at_pred = rf_pred[mask]
            at_true = y_test[mask]
            print(f"\n  {at}: Precision={np.sum((at_pred==1) & (at_true==1))/max(1,np.sum(at_pred==1)):.3f}, "
                  f"Recall={np.sum((at_pred==1) & (at_true==1))/max(1,np.sum(at_true==1)):.3f}")

    # Isolation Forest
    X_test_if = iforest_scaler.transform(X_test)
    if_pred = iforest.predict(X_test_if)
    if_pred_binary = (if_pred == -1).astype(int)  # -1=anomaly -> 1

    print("\nIsolation Forest Test Results:")
    print(classification_report(y_test, if_pred_binary))

    # Combined decision (rules + RF + IF)
    # In inference.py, we combine: rules OR RF OR (IF AND RF_suspicion)
    # Here just evaluate RF as primary

    # 6. Export
    export_models(rf, rf_scaler, iforest, iforest_scaler, CONFIG.MODEL_DIR)

    print("\n=== Training Complete ===")
    print(f"Models saved to: {CONFIG.MODEL_DIR}")


if __name__ == "__main__":
    main()