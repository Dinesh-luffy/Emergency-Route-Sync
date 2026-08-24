# Misbehavior Detector - Kaggle Notebook Training Guide

**For:** Training the V2X Misbehavior/Spoofing Detection model on Kaggle  
**Model:** Random Forest (supervised) + Isolation Forest (unsupervised)  
**Dataset:** VeReMi Extension (from Kaggle)  
**Target:** Emergency Route Sync v1.6 - Indian Roads V2N System

---

## 🎯 MODEL OVERVIEW

### What It Detects
This model identifies **malicious V2X messages** (Basic Safety Messages - BSMs) sent by vehicles. It catches 6 attack types:
| Attack Type | Description |
|-------------|-------------|
| **Constant** | Fixed offset added to position/speed |
| **Random** | Random noise injected |
| **Eventual Stop** | Vehicle appears to stop suddenly |
| **DoS** | Message flooding |
| **Sybil** | Fake identities |
| **Replay** | Old messages re-transmitted |

### Architecture (Two-Stage Ensemble)
```
Layer 1: Plausibility Rules (Hard-coded, runs first)
    ├─ Overspeed check (speed > 45 m/s ≈ 162 km/h)
    ├─ Teleportation check (position jump > 50m/100ms)
    └─ Overacceleration check (accel > 10 m/s²)

Layer 2: ML Ensemble (Runs if Layer 1 passes)
    ├─ Random Forest (Supervised) - Trained on labeled VeReMi
    └─ Isolation Forest (Unsupervised) - Trained on benign-only data

Final Decision: Rules OR RF OR (IF_anomaly AND RF_suspicion)
```

### Input Features (5 features per message)
```python
FEATURE_COLS = [
    'speed',        # Scalar speed (m/s) = sqrt(speed_x² + speed_y²)
    'delta_pos',    # Distance from previous position (m)
    'delta_speed',  # Speed change from previous (m/s)
    'accel',        # Calculated acceleration (m/s²)
    'rules_score',  # Number of plausibility violations (0-3)
]
```

### Output
- **Binary classification**: `0 = benign`, `1 = attack`
- **Per-attack-type metrics** for evaluation

---

## 📊 DATASET: KAGGLE VEREMI EXTENSION

### Download on Kaggle
```python
# In Kaggle notebook - Add dataset via "Add Data" → Search "VeReMi" or use:
# https://www.kaggle.com/datasets/... (search for VeReMi Extension)
```

### Column Mapping (CRITICAL - Kaggle columns differ from original)
| Original Script Expects | Kaggle VeReMi Has | Mapping |
|------------------------|-------------------|---------|
| `sender` | ❌ Missing | Create synthetic from contiguous blocks |
| `sendTime` | `rcvTime` | Rename |
| `pos_x` | `pos_0` | Rename |
| `pos_y` | `pos_1` | Rename |
| `speed_x` | `spd_0` | Rename |
| `speed_y` | `spd_1` | Rename |
| `class` (0/1) | Derived from `type` | Benign=0, Attack=1 |
| `attack_type` | `type` | Keep as-is |

**Before running: check the printed `Raw columns:` list for a real per-vehicle identity column** (`sender`, `senderPseudo`, `stationId`, `rcvId`, `vehicle_id`, `id`, etc.) rather than assuming one is absent. A previous run silently fell back to synthesizing sender IDs from contiguous `type` blocks, which — if the file isn't already grouped by vehicle — merges unrelated vehicles together and poisons every kinematic delta feature, producing a misbehavior detector with near-random (~0.52) ROC-AUC. The updated script below checks for common identity-column names first and prints diagnostics if it still has to fall back to synthesis — don't trust the trained model if those diagnostics warn about it.

### Attack Type Values in `type` Column
```
'benign' or 'normal'          → class=0 (benign)
'constant', 'random',         → class=1 (attack)
'eventual_stop', 'dos', 
'sybil', 'replay'
```

---

## 📓 COMPLETE KAGGLE NOTEBOOK CODE

Copy-paste this entire block into a **single Kaggle notebook cell** and run:

```python
# ============================================================================
# MISBEHAVIOR DETECTOR - KAGGLE TRAINING
# Emergency Route Sync v1.6
# ============================================================================
import os
import json
import warnings
import numpy as np
import pandas as pd
import joblib
from pathlib import Path
from typing import Tuple, Dict, Any, List, Optional
from sklearn.ensemble import RandomForestClassifier, IsolationForest
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, confusion_matrix, roc_auc_score
from sklearn.utils.class_weight import compute_class_weight

warnings.filterwarnings('ignore')

# ============================================================================
# CONFIG
# ============================================================================
class Config:
    FEATURE_COLS = ['speed', 'delta_pos', 'delta_speed', 'accel', 'rules_score']
    N_FEATURES = len(FEATURE_COLS)
    
    # Kinematic bounds (Layer 1 rules)
    MAX_SPEED = 45.0       # m/s (~162 km/h)
    MAX_ACCEL = 10.0       # m/s^2
    MAX_POS_JUMP = 50.0    # Max position change per 100ms (m)
    
    # Training
    RF_N_ESTIMATORS = 300
    RF_MAX_DEPTH = 20
    RF_CLASS_WEIGHT = "balanced"
    IFOREST_CONTAMINATION = 0.01
    IFOREST_N_ESTIMATORS = 300
    RANDOM_STATE = 42
    
    # Paths (Kaggle working directory)
    MODEL_DIR = Path("/kaggle/working/models/misbehavior_detector")
    DATA_PATH = Path("/kaggle/input/veremi-extension/veremi_extension.csv")  # Adjust if different

CONFIG = Config()
CONFIG.MODEL_DIR.mkdir(parents=True, exist_ok=True)

# ============================================================================
# PLAUSIBILITY RULES (Layer 1 - Exact match to production inference)
# ============================================================================
class PlausibilityRules:
    """Rule-based checks for obvious violations (runs before ML)."""
    
    def __init__(self, max_speed=45.0, max_accel=10.0, max_pos_jump=50.0):
        self.max_speed = max_speed
        self.max_accel = max_accel
        self.max_pos_jump = max_pos_jump

    def check_message(self, msg: Dict[str, Any], prev_msg: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
        """Run plausibility checks on a V2X message."""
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
                
            # Store for features
            violations['delta_pos'] = dist
            violations['delta_speed'] = dspeed
            violations['accel'] = accel
        
        return violations

# ============================================================================
# DATA LOADING - KAGGLE VEREMI COLUMN MAPPING
# ============================================================================
def load_kaggle_veremi(data_path: Path) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Load VeReMi Extension from Kaggle with column name mapping.
    
    Kaggle columns: type, rcvTime, pos_0, pos_1, pos_noise_0, pos_noise_1, 
                    spd_0, spd_1, spd_noise_0, spd_noise_1
    """
    print(f"Loading Kaggle VeReMi from {data_path}...")
    
    if data_path.suffix == ".csv":
        df = pd.read_csv(data_path)
    elif data_path.suffix == ".parquet":
        df = pd.read_parquet(data_path)
    else:
        raise ValueError(f"Unsupported format: {data_path.suffix}")
    
    print(f"Raw columns: {df.columns.tolist()}")
    print(f"Shape: {df.shape}")
    print(f"Type values: {df['type'].unique()[:15]}")
    
    # ---- COLUMN MAPPING ----
    col_map = {
        'rcvTime': 'sendTime',
        'pos_0': 'pos_x',
        'pos_1': 'pos_y',
        'spd_0': 'speed_x',
        'spd_1': 'speed_y',
    }
    df = df.rename(columns=col_map)
    
    # ---- CREATE CLASS FROM 'type' COLUMN ----
    if 'type' not in df.columns:
        raise ValueError("'type' column not found in Kaggle VeReMi")
    
    # Benign keywords (case-insensitive)
    benign_keywords = ['benign', 'normal', 'legitimate']
    df['class'] = df['type'].apply(
        lambda x: 0 if any(kw in str(x).lower() for kw in benign_keywords) else 1
    )
    df['attack_type'] = df['type']  # Keep original for per-type evaluation
    
    # ---- FIND A REAL IDENTITY COLUMN BEFORE FALLING BACK TO SYNTHETIC ----
    # A prior run of this pipeline produced a near-random misbehavior
    # detector (ROC-AUC ~0.52). The likely cause: synthesizing 'sender' by
    # grouping contiguous rows with the same 'type' silently merges DIFFERENT
    # vehicles into one fake sender whenever the file isn't already grouped
    # by vehicle, which poisons every kinematic delta feature (delta_pos,
    # delta_speed, accel) with garbage. Check for a real identity column
    # first - VeReMi Extension mirrors on Kaggle sometimes carry one under a
    # different name.
    identity_candidates = ['sender', 'senderPseudo', 'sender_pseudo', 'pseudonym',
                            'stationId', 'station_id', 'rcvId', 'vehicle_id', 'id']
    real_id_col = next((c for c in identity_candidates if c in df.columns and c != 'sender'), None)

    if 'sender' in df.columns:
        print("Using existing 'sender' column as vehicle identity (no synthesis needed).")
    elif real_id_col is not None:
        print(f"Found real identity column '{real_id_col}' - using it as 'sender' instead of synthesizing.")
        df['sender'] = df[real_id_col]
    else:
        print("[WARNING] No identity column found in", df.columns.tolist())
        print("[WARNING] Falling back to synthetic sender IDs from contiguous 'type' blocks.")
        print("[WARNING] This is UNSAFE if rows for different vehicles are interleaved rather than")
        print("[WARNING] grouped by vehicle in the raw file - verify with the diagnostic below before trusting results.")
        df['sender'] = (df['type'] != df['type'].shift()).cumsum()

        # Diagnostic: report synthetic block sizes so this can be sanity-checked
        # by eye instead of silently trusted. Real per-vehicle trajectories are
        # usually tens to hundreds of rows long; if most synthetic "senders"
        # are only 1-2 rows, the grouping is almost certainly wrong.
        block_sizes = df.groupby('sender').size()
        print(f"[DIAGNOSTIC] Synthetic sender count: {len(block_sizes)}")
        print(f"[DIAGNOSTIC] Block size (rows/sender) - min={block_sizes.min()}, "
              f"median={block_sizes.median():.1f}, max={block_sizes.max()}")
        tiny_frac = (block_sizes <= 2).mean()
        print(f"[DIAGNOSTIC] Fraction of synthetic senders with <=2 rows: {tiny_frac:.1%}")
        if tiny_frac > 0.3:
            print("[WARNING] >30% of synthetic senders have <=2 rows - this strongly suggests")
            print("[WARNING] the 'type' column is NOT vehicle-contiguous and delta features will be")
            print("[WARNING] mostly garbage. Do not trust the resulting model without fixing this.")

    # ---- VERIFY REQUIRED COLUMNS ----
    required = ['sender', 'sendTime', 'pos_x', 'pos_y', 'speed_x', 'speed_y', 'class']
    for col in required:
        if col not in df.columns:
            raise ValueError(f"Missing required column: {col}")
    
    # ---- SORT BY SENDER AND TIME ----
    df = df.sort_values(['sender', 'sendTime']).reset_index(drop=True)
    
    # ---- COMPUTE SCALAR SPEED ----
    df['speed'] = np.sqrt(df['speed_x']**2 + df['speed_y']**2)
    
    # ---- FEATURE ENGINEERING PER SENDER ----
    all_features = []
    all_labels = []
    all_attack_types = []
    
    rules = PlausibilityRules()
    
    for sender_id, group in df.groupby('sender'):
        group = group.reset_index(drop=True)
        prev = None
        
        for _, row in group.iterrows():
            msg = row.to_dict()
            violations = rules.check_message(msg, prev)
            
            # Feature vector (5 features)
            feat = [
                msg['speed'],
                violations.get('delta_pos', 0),
                violations.get('delta_speed', 0),
                violations.get('accel', 0),
                violations['rules_score'],
            ]
            
            all_features.append(feat)
            all_labels.append(row['class'])
            all_attack_types.append(row.get('attack_type', 'benign'))
            prev = msg
    
    X = np.array(all_features)
    y = np.array(all_labels)
    attack_types = np.array(all_attack_types)
    
    print(f"\nTotal samples: {len(X)}")
    print(f"Benign: {np.sum(y==0):,} ({np.mean(y==0)*100:.1f}%)")
    print(f"Attacks: {np.sum(y==1):,} ({np.mean(y==1)*100:.1f}%)")
    print(f"Attack types: {np.unique(attack_types[attack_types != 'benign'])}")
    
    return X, y, attack_types

# ============================================================================
# SYNTHETIC BENIGN DATA (for Isolation Forest - more benign variety)
# ============================================================================
def generate_synthetic_benign(n_samples: int = 50000) -> Tuple[np.ndarray, np.ndarray]:
    """Generate synthetic benign driving data for Isolation Forest training."""
    np.random.seed(CONFIG.RANDOM_STATE)
    
    # Normal driving patterns
    speeds = np.clip(np.random.normal(20, 5, n_samples), 0, 35)  # ~72 km/h mean
    dt = 0.1
    delta_pos = speeds * dt + np.random.normal(0, 0.3, n_samples)
    delta_speed = np.random.normal(0, 0.8, n_samples)
    accel = delta_speed / dt
    rules_score = np.zeros(n_samples)
    
    X = np.column_stack([speeds, delta_pos, delta_speed, accel, rules_score])
    y = np.zeros(n_samples)
    
    return X, y

# ============================================================================
# MODEL TRAINING
# ============================================================================
def train_supervised_rf(
    X_train: np.ndarray, y_train: np.ndarray,
    X_val: np.ndarray, y_val: np.ndarray,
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
    print(f"Anomalies in benign training data: {n_anomalies} ({n_anomalies/len(X_train_scaled)*100:.1f}%)")
    
    return iforest, scaler

# ============================================================================
# EXPORT MODELS (Production formats)
# ============================================================================
def export_models(
    rf: RandomForestClassifier,
    rf_scaler: StandardScaler,
    iforest: IsolationForest,
    iforest_scaler: StandardScaler,
    model_dir: Path,
):
    """Export all models to joblib (primary) and ONNX (optional)."""
    model_dir.mkdir(parents=True, exist_ok=True)
    
    # ---- JOBLIB (Primary - used by production inference.py) ----
    joblib.dump(rf, model_dir / "misbehavior_rf.joblib")
    joblib.dump(rf_scaler, model_dir / "misbehavior_scaler.joblib")
    joblib.dump(iforest, model_dir / "misbehavior_iforest.joblib")
    joblib.dump(iforest_scaler, model_dir / "misbehavior_iforest_scaler.joblib")
    print(f"\n✅ Joblib models saved to {model_dir}")
    
    # ---- ONNX (Optional - for edge deployment) ----
    try:
        import onnxmltools
        from onnxmltools.convert import convert_sklearn
        from onnxmltools.convert.common.data_types import FloatTensorType
        from sklearn.pipeline import Pipeline
        
        pipeline = Pipeline([('scaler', rf_scaler), ('rf', rf)])
        initial_type = [('float_input', FloatTensorType([None, CONFIG.N_FEATURES]))]
        onnx_model = convert_sklearn(pipeline, initial_types=initial_type, target_opset=12)
        onnxmltools.utils.save_model(onnx_model, str(model_dir / "misbehavior_rf.onnx"))
        print(f"✅ ONNX model saved to {model_dir}/misbehavior_rf.onnx")
    except ImportError:
        print("⚠️ ONNX tools not available - skipping ONNX export")
        print("   Install with: pip install onnxmltools onnx")

# ============================================================================
# MAIN PIPELINE
# ============================================================================
def main():
    print("="*60)
    print("MISBEHAVIOR DETECTOR TRAINING - KAGGLE NOTEBOOK")
    print("Emergency Route Sync v1.6")
    print("="*60)
    
    # 1. Load Kaggle VeReMi data
    X, y, attack_types = load_kaggle_veremi(CONFIG.DATA_PATH)
    
    # 2. Train/Test split (preserving attack type distribution)
    X_train, X_test, y_train, y_test, at_train, at_test = train_test_split(
        X, y, attack_types, test_size=0.2, stratify=y, random_state=CONFIG.RANDOM_STATE
    )
    X_train, X_val, y_train, y_val, _, _ = train_test_split(
        X_train, y_train, at_train, test_size=0.125, stratify=y_train, random_state=CONFIG.RANDOM_STATE
    )
    
    print(f"\nSplit sizes: Train={len(X_train)}, Val={len(X_val)}, Test={len(X_test)}")
    
    # 3. Train Supervised RF (on all labeled data)
    rf, rf_scaler = train_supervised_rf(X_train, y_train, X_val, y_val)
    
    # 4. Train Isolation Forest (on benign only + synthetic)
    benign_mask = y_train == 0
    X_train_benign = X_train[benign_mask]
    
    # Add synthetic benign for more variety
    X_synth, _ = generate_synthetic_benign(30000)
    X_train_benign = np.vstack([X_train_benign, X_synth])
    print(f"Benign training samples (real + synthetic): {len(X_train_benign)}")
    
    iforest, iforest_scaler = train_isolation_forest(X_train_benign)
    
    # 5. Final Evaluation on Test Set
    print("\n" + "="*60)
    print("FINAL TEST EVALUATION")
    print("="*60)
    
    # RF Evaluation
    X_test_rf = rf_scaler.transform(X_test)
    rf_pred = rf.predict(X_test_rf)
    rf_prob = rf.predict_proba(X_test_rf)[:, 1]
    
    print("\n--- Supervised RF Test Results ---")
    print(classification_report(y_test, rf_pred))
    print(f"ROC-AUC: {roc_auc_score(y_test, rf_prob):.4f}")
    print("Confusion Matrix:\n", confusion_matrix(y_test, rf_pred))
    
    # Per-attack-type metrics
    print("\n--- Per Attack Type (RF) ---")
    for at in np.unique(at_test):
        if at == 'benign':
            continue
        mask = at_test == at
        if np.sum(mask) > 10:
            at_pred = rf_pred[mask]
            at_true = y_test[mask]
            tp = np.sum((at_pred == 1) & (at_true == 1))
            fp = np.sum((at_pred == 1) & (at_true == 0))
            fn = np.sum((at_pred == 0) & (at_true == 1))
            prec = tp / max(1, tp + fp)
            rec = tp / max(1, tp + fn)
            print(f"  {at:20s}: Precision={prec:.3f}, Recall={rec:.3f}, Samples={np.sum(mask)}")
    
    # Isolation Forest Evaluation
    X_test_if = iforest_scaler.transform(X_test)
    if_pred = iforest.predict(X_test_if)
    if_binary = (if_pred == -1).astype(int)  # -1=anomaly → 1
    
    print("\n--- Isolation Forest Test Results ---")
    print(classification_report(y_test, if_binary))
    
    # Combined Decision (Production Logic)
    print("\n--- Combined Decision (Rules OR RF OR (IF & RF_suspicion)) ---")
    rules_score = X_test[:, 4]
    rules_flag = rules_score > 0
    
    # Production combination logic
    combined = rules_flag | (rf_pred == 1) | ((if_binary == 1) & (rf_prob > 0.5))
    print(classification_report(y_test, combined.astype(int)))
    print(f"Combined ROC-AUC: {roc_auc_score(y_test, np.maximum(rf_prob, if_binary)):.4f}")
    
    # 6. Export Models
    export_models(rf, rf_scaler, iforest, iforest_scaler, CONFIG.MODEL_DIR)
    
    # 7. Save feature names for inference
    feature_info = {
        "feature_names": CONFIG.FEATURE_COLS,
        "n_features": CONFIG.N_FEATURES,
        "kinematic_bounds": {
            "max_speed": CONFIG.MAX_SPEED,
            "max_accel": CONFIG.MAX_ACCEL,
            "max_pos_jump": CONFIG.MAX_POS_JUMP,
        },
        "thresholds": {
            "rf_threshold": 0.5,
            "if_contamination": CONFIG.IFOREST_CONTAMINATION,
        }
    }
    import json
    (CONFIG.MODEL_DIR / "feature_info.json").write_text(json.dumps(feature_info, indent=2))
    
    print("\n" + "="*60)
    print("TRAINING COMPLETE")
    print("="*60)
    print(f"Models saved to: {CONFIG.MODEL_DIR}")
    print("Files created:")
    for f in CONFIG.MODEL_DIR.iterdir():
        print(f"  {f.name} ({f.stat().st_size/1024:.1f} KB)")
    
    return rf, iforest, rf_scaler, iforest_scaler

if __name__ == "__main__":
    rf, iforest, rf_scaler, iforest_scaler = main()
```

---

## 📥 KAGGLE NOTEBOOK SETUP STEPS

### 1. Create New Notebook
- Go to kaggle.com → New Notebook
- Choose "Python 3" / "GPU" (optional but faster)

### 2. Add Dataset
- Click **"+ Add Data"** (top right)
- Search **"VeReMi"** or **"VeReMi Extension"**
- Click **Add** → Dataset appears at `/kaggle/input/veremi-extension/`

### 3. Verify Data Path
```python
# Run this first to find exact path
import os
for root, dirs, files in os.walk("/kaggle/input"):
    for f in files:
        if f.endswith('.csv'):
            print(os.path.join(root, f))
```

### 4. Update DATA_PATH in Config
```python
# In the Config class, change DATA_PATH to match your actual path:
DATA_PATH = Path("/kaggle/input/veremi-extension/veremi_extension.csv")
# Or whatever the actual path is
```

### 5. Run Training Cell
- Paste the entire code block above
- Run → Takes ~3-5 minutes on Kaggle CPU

### 6. Download Models
After training completes:
- Click **📁 Output** (right sidebar)
- Download the `models/` folder
- Or use: **File → Download** → Select `models/misbehavior_detector/`

---

## 📦 EXPECTED OUTPUT FILES

After training, you'll have these in `/kaggle/working/models/misbehavior_detector/`:

| File | Size | Purpose |
|------|------|---------|
| `misbehavior_rf.joblib` | ~10 MB | **Primary** - Supervised RF (production uses this) |
| `misbehavior_scaler.joblib` | ~1 KB | Scaler for RF features |
| `misbehavior_iforest.joblib` | ~1.3 MB | **Primary** - Isolation Forest |
| `misbehavior_iforest_scaler.joblib` | ~1 KB | Scaler for IF features |
| `misbehavior_rf.onnx` | ~5 MB | Optional - for edge/TFLite conversion |
| `feature_info.json` | ~1 KB | Feature names & thresholds for inference |

---

## 🔧 PRODUCTION INTEGRATION

### How Production Inference Uses These Models
```python
# From app/models/misbehavior_detector/inference.py (simplified)

# 1. Load models
rf = joblib.load("misbehavior_rf.joblib")
rf_scaler = joblib.load("misbehavior_scaler.joblib")
iforest = joblib.load("misbehavior_iforest.joblib")
if_scaler = joblib.load("misbehavior_iforest_scaler.joblib")

# 2. For each incoming V2X message, compute features
features = [speed, delta_pos, delta_speed, accel, rules_score]

# 3. Run plausibility rules first (Layer 1)
rules_violations = plausibility_rules.check_message(msg, prev_msg)
if rules_violations['rules_score'] > 0:
    return "ATTACK"  # Hard reject

# 4. Run ML ensemble (Layer 2)
X_rf = rf_scaler.transform([features])
rf_prob = rf.predict_proba(X_rf)[0][1]
rf_pred = rf.predict(X_rf)[0]

X_if = if_scaler.transform([features])
if_pred = iforest.predict(X_if)[0]  # -1 = anomaly
if_binary = 1 if if_pred == -1 else 0

# 5. Combined decision
is_attack = (rf_pred == 1) or (if_binary == 1 and rf_prob > 0.5)
```

### Required Files for Production Deployment
Copy these 4 files to your production `models/misbehavior_detector/saved_model/`:
```
misbehavior_rf.joblib
misbehavior_scaler.joblib
misbehavior_iforest.joblib
misbehavior_iforest_scaler.joblib
```

---

## ⚠️ COMMON ISSUES & FIXES

| Issue | Fix |
|-------|-----|
| `FileNotFoundError` for dataset | Check exact path with `os.walk("/kaggle/input")` |
| `KeyError: 'sender'` | Script auto-creates synthetic sender IDs |
| `ValueError: 'type' column` | Verify column name - may be `attack_type` or `label` |
| Memory error on large dataset | Reduce `generate_synthetic_benign(30000)` to `10000` |
| ONNX export fails | Optional - ignore if joblib works |
| Low recall on specific attack | Check `attack_type` values in your data match expected |

---

## 📞 NEED HELP?

**Contact:** Share the Kaggle notebook link for debugging  
**Key files to verify:** 
1. Dataset column names match mapping
2. `type` column has expected attack type strings
3. Output models load without error in local inference.py

---

**Generated for Emergency Route Sync v1.6**  
**Model:** Misbehavior Detector (RF + Isolation Forest)  
**Dataset:** VeReMi Extension (Kaggle)  
**Last Updated:** 2026-08-12