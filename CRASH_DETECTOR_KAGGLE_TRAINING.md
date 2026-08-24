# Crash Detector - Kaggle Notebook Training Guide

**For:** Training the Crash Detection model on a Kaggle Notebook
**Model:** 1D-CNN (PyTorch / Deep Learning) + Random Forest (Traditional ML)  
**Dataset:** 
1. Kaggle Smartphone IMU Road Accident Detection Dataset
2. UAH Driveset (Processed)
**Target:** Emergency Route Sync v1.6 - Indian Roads V2N System

---

## 🎯 MODEL OVERVIEW

### What It Detects
This model uses IMU sensor data (Accelerometer and Gyroscope) to detect vehicle crashes in real-time.

### Input Features (8 channels)
The model processes a rolling window of IMU data.
```python
CHANNELS = [
    'acc_x', 'acc_y', 'acc_z',       # Accelerometer (m/s^2 or g)
    'gyro_x', 'gyro_y', 'gyro_z',    # Gyroscope (rad/s or deg/s)
    'acc_mag', 'gyro_mag'            # Magnitudes (calculated)
]
```

### Windowing Strategy
- **Window Size**: 100 samples (e.g., 2 seconds of data at 50Hz)
- **Step Size**: 50 samples (50% overlap)

### Output
- **Binary classification**: `0 = Normal Driving`, `1 = Crash Detected`

---

## 📊 DATASETS

### 1. Kaggle IMU Dataset
Contains labeled accelerometer and gyroscope data during normal driving and simulated crashes.
- **Columns**: `Timestamp`, `Acc_X`, `Acc_Y`, `Acc_Z`, `Gyro_X`, `Gyro_Y`, `Gyro_Z`, `Speed_km`, `Latitude`, `Longitude`, `Motion_In`, `Crash_Lab`
- **Target**: `Crash_Lab` (0 or 1)

### 2. UAH Driveset
High-quality driving data containing various driving behaviors. Provides a strong baseline of normal and aggressive (but non-crash) driving to reduce false positives.
- **Columns**: `timestep`, `acc_x`, `acc_y`, `acc_z`, `gyro_x`, `gyro_y`, `gyro_z`, `label`, `trip`, etc.

---

## 📓 COMPLETE KAGGLE NOTEBOOK CODE

Copy-paste this entire block into a **single Kaggle notebook cell** and run:

```python
# ============================================================================
# CRASH DETECTOR - KAGGLE TRAINING (Kaggle + UAH Datasets)
# Emergency Route Sync v1.6
# ============================================================================
# Install required ONNX dependencies first
!pip install -q onnx onnxscript

import os
import glob
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, confusion_matrix, roc_curve, auc, roc_auc_score
from scipy.signal import butter, filtfilt
import joblib

# PyTorch
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import TensorDataset, DataLoader

# =====================================================================
# 1. SETUP & FIND DATASETS
# =====================================================================
def setup_datasets():
    print("=== Step 1: Setting up environment ===")
    os.makedirs("/kaggle/working/models/saved_model", exist_ok=True)
    
    print("\n[!] Scanning /kaggle/input for datasets...")
    kaggle_csv_path = None
    uah_trip_dir = None
    
    for root, dirs, files in os.walk('/kaggle/input'):
        if os.path.basename(root).lower() == 'trip_csvs':
            uah_trip_dir = root
        for file in files:
            if file.endswith('.csv'):
                file_lower = file.lower()
                if 'uah_processed.csv' in file_lower:
                    pass  # superseded by trip_csvs/ -- see load_uah_split docstring
                elif 'accident' in file_lower or 'imu' in file_lower or 'kaggle' in file_lower:
                    kaggle_csv_path = os.path.join(root, file)
                else:
                    # If the name is generic, we can peek at the columns to be sure
                    try:
                        peek = pd.read_csv(os.path.join(root, file), nrows=0)
                        if 'Crash_Lab' in peek.columns or 'Crash_Label' in peek.columns:
                            kaggle_csv_path = os.path.join(root, file)
                    except:
                        pass
                    
    print(f"Found IMU Dataset: {kaggle_csv_path}")
    print(f"Found UAH trip_csvs folder: {uah_trip_dir}")
    if uah_trip_dir is None:
        print("[WARNING] No 'trip_csvs' folder found under /kaggle/input. Upload")
        print("[WARNING] data/processed/uah_driveset/trip_csvs/ (zip the folder) as a Kaggle")
        print("[WARNING] dataset -- uah_processed.csv alone is no longer used (see")
        print("[WARNING] load_uah_split docstring). Continuing with Kaggle data only.")
    
    return kaggle_csv_path, uah_trip_dir

# =====================================================================
# 2. PREPROCESSING & FEATURE ENGINEERING (LEAKAGE-SAFE SPLITTING)
# =====================================================================
# IMPORTANT: windows use 50% overlap (step_size=50, window_size=100), so
# adjacent windows share half their samples. Pooling all windows and THEN
# doing a random train/test split lets near-duplicate windows land on both
# sides — the model then "recognizes" test windows it effectively already
# saw in training. This is what produced the earlier suspicious 1.0000
# accuracy/precision/recall/F1/ROC-AUC across BOTH the RF and the CNN.
#
# Fix: split BEFORE windowing.
#   - Kaggle crash CSV has no trip/session column, so split it by
#     CONTIGUOUS TIMELINE BLOCK (first ~70% train / next ~15% val /
#     last ~15% test), and only generate windows strictly inside one
#     block, so no window straddles a block boundary.
#   - UAH-DriveSet has a trip column, so split by WHOLE TRIP (group
#     split) — every window from a given trip goes to exactly one split.

def remove_gravity_component(accel_xyz, fs=50.0, cutoff_hz=0.05):
    """Normalize accelerometer data to a gravity-compensated (linear
    acceleration) convention by estimating gravity as the low-frequency
    component and subtracting it.

    WHY THIS EXISTS (measured, not hypothetical): the Kaggle crash CSV was
    recorded with gravity INCLUDED (mean |acc| = 10.2 m/s^2) while
    UAH-DriveSet is gravity-compensated (mean |acc| = 0.43 m/s^2). Because
    acc_mag is one of the 8 model input channels, that difference is a
    PERFECTLY SEPARATING feature with nothing to do with crashes -- a
    classifier scores ~1.0 simply by detecting which source file a window
    came from. This was the root cause of persistently perfect metrics that
    survived both the train/test-leakage fix and the sample-rate fix.

    Gravity is constant in the world frame but rotates slowly in the device
    frame as the vehicle pitches and rolls, so it appears as the
    low-frequency component.

    CUTOFF CHOICE (0.05 Hz) tuned empirically -- measured retention:

        cutoff | crash peak kept | 2 s braking kept | hill artifact
        0.30   |      90.4%      |       6.6%       |  0.079
        0.10   |      93.6%      |      58.0%       |  0.082
        0.05   |      94.2%      |      75.6%       |  0.098   <-- chosen
        0.02   |      94.5%      |      85.6%       |  0.164

    Crash pulses (80-150 ms, ~7-12 Hz) survive at any of these. The tension
    is sustained braking (a ~2 s near-DC plateau a too-aggressive filter
    mistakes for gravity) against tracking real gravity rotation when the
    vehicle pitches on a hill (which a too-slow filter fails to follow,
    leaving a false longitudinal signal).

    Applied IDENTICALLY to both data sources so the convention is guaranteed
    consistent -- it is close to a no-op on already-compensated UAH data."""
    accel_xyz = np.asarray(accel_xyz, dtype=float)
    if len(accel_xyz) < 30:  # too short for filtfilt; fall back to mean removal
        return accel_xyz - accel_xyz.mean(axis=0)
    b, a = butter(2, cutoff_hz / (fs / 2.0), btype='low')
    gravity = filtfilt(b, a, accel_xyz, axis=0)
    return accel_xyz - gravity


def extract_stat_features(window):
    """Hand-crafted stats for one window: 7 features x 8 channels = 56."""
    feats = []
    for col in range(window.shape[1]):
        series = window[:, col]
        feats.extend([
            np.mean(series), np.std(series), np.min(series), np.max(series),
            np.max(series) - np.min(series), np.sqrt(np.mean(series**2)),
            np.sum(series**2) / len(series)
        ])
    return feats

def windows_in_range(data, labels, start, end, window_size, step_size):
    """Slide windows strictly inside [start, end) so none straddle a split boundary."""
    X_stat, X_raw, y = [], [], []
    for i in range(start, end - window_size, step_size):
        window = data[i:i + window_size]
        label_ratio = labels[i:i + window_size].mean()
        win_label = 1 if label_ratio >= 0.2 else 0
        X_raw.append(window.T)  # (channels, time) for CNN
        X_stat.append(extract_stat_features(window))
        y.append(win_label)
    return X_stat, X_raw, y

def _allocate_groups(group, test_frac, val_frac, rng):
    """Distribute a list of (start,end) chunks across train/val/test. Handles
    the small-count edge cases explicitly rather than letting fractional
    rounding silently produce an empty split."""
    g = list(group)
    rng.shuffle(g)
    n_g = len(g)
    if n_g == 0:
        return [], [], []
    if n_g == 1:
        return g, [], []
    if n_g == 2:
        return [g[0]], [], [g[1]]
    n_test = max(1, int(round(n_g * test_frac)))
    n_val = max(1, int(round(n_g * val_frac)))
    if n_test + n_val >= n_g:
        n_val = max(0, n_g - n_test - 1)
    return g[n_test + n_val:], g[n_test:n_test + n_val], g[:n_test]


def load_kaggle_crash_split(kaggle_path, window_size=100, step_size=50,
                             test_frac=0.15, val_frac=0.15, n_chunks=20, seed=42):
    """Split the Kaggle crash CSV using many small contiguous chunks
    assigned as whole groups to train/val/test (never split mid-chunk),
    STRATIFIED so chunks containing at least one crash-labeled row are
    spread across all three splits.

    A single 70/15/15 timeline cut (the previous version of this function)
    failed on road_accident_imu_dataset_8000.csv: its crash-positive rows
    are concentrated near the end of the file, so the one cut point put
    100% of the positive windows in the test block and ZERO in train/val
    (train showed "0 pos" despite 8000+ total training windows, and the
    CNN's val_auc was nan every epoch because val had only one class).
    Chunking + stratified group assignment fixes this regardless of where
    in the file the positive rows happen to fall."""
    empty = ([], [], [])
    if not kaggle_path or not os.path.exists(kaggle_path):
        return empty, empty, empty

    print("Processing Kaggle Dataset...")
    df = pd.read_csv(kaggle_path)
    col_map = {
        'Acc_X': 'acc_x', 'Acc_Y': 'acc_y', 'Acc_Z': 'acc_z',
        'Gyro_X': 'gyro_x', 'Gyro_Y': 'gyro_y', 'Gyro_Z': 'gyro_z',
        'Crash_Lab': 'label', 'Crash_Label': 'label'
    }
    df = df.rename(columns={k: v for k, v in col_map.items() if k in df.columns})

    # Normalize gravity convention BEFORE computing magnitudes (see
    # remove_gravity_component docstring -- this is the fix for the
    # 10.2 vs 0.43 m/s^2 cross-source confound).
    mag_before = np.sqrt((df[['acc_x', 'acc_y', 'acc_z']].values ** 2).sum(axis=1)).mean()
    df[['acc_x', 'acc_y', 'acc_z']] = remove_gravity_component(
        df[['acc_x', 'acc_y', 'acc_z']].values)
    mag_after = np.sqrt((df[['acc_x', 'acc_y', 'acc_z']].values ** 2).sum(axis=1)).mean()
    print(f"  Kaggle gravity normalization: mean |acc| {mag_before:.2f} -> {mag_after:.2f} m/s^2")

    df['acc_mag'] = np.sqrt(df['acc_x']**2 + df['acc_y']**2 + df['acc_z']**2)
    df['gyro_mag'] = np.sqrt(df['gyro_x']**2 + df['gyro_y']**2 + df['gyro_z']**2)

    data = df[['acc_x', 'acc_y', 'acc_z', 'gyro_x', 'gyro_y', 'gyro_z', 'acc_mag', 'gyro_mag']].values
    labels = df['label'].values
    n = len(data)

    bounds = np.linspace(0, n, n_chunks + 1).astype(int)
    chunks = [(bounds[i], bounds[i + 1]) for i in range(n_chunks)
              if bounds[i + 1] - bounds[i] > window_size]
    pos_chunks = [c for c in chunks if np.any(labels[c[0]:c[1]] == 1)]
    neg_chunks = [c for c in chunks if c not in pos_chunks]

    print(f"Kaggle crash CSV: {len(chunks)} chunks, {len(pos_chunks)} contain "
          f"at least one crash-labeled row")
    if len(pos_chunks) < 3:
        print(f"[WARNING] Only {len(pos_chunks)} chunk(s) out of {n_chunks} contain "
              f"crash-positive rows. This dataset may contain very few distinct crash "
              f"events (possibly a single one) -- a split cannot give train/val/test "
              f"independent positive examples if the positive signal isn't independently "
              f"replicated across the file. Treat any resulting metrics as provisional and "
              f"consider sourcing a larger/richer crash dataset with multiple distinct "
              f"crash events before trusting them.")

    rng = np.random.RandomState(seed)
    pos_train, pos_val, pos_test = _allocate_groups(pos_chunks, test_frac, val_frac, rng)
    neg_train, neg_val, neg_test = _allocate_groups(neg_chunks, test_frac, val_frac, rng)

    def windows_for(chunk_list):
        X_stat, X_raw, y = [], [], []
        for s, e in chunk_list:
            xs, xr, yl = windows_in_range(data, labels, s, e, window_size, step_size)
            X_stat.extend(xs); X_raw.extend(xr); y.extend(yl)
        return X_stat, X_raw, y

    train = windows_for(pos_train + neg_train)
    val = windows_for(pos_val + neg_val)
    test = windows_for(pos_test + neg_test)
    print(f"Kaggle Windows (stratified chunk split): "
          f"train={len(train[2])} ({sum(train[2])} pos)  "
          f"val={len(val[2])} ({sum(val[2])} pos)  "
          f"test={len(test[2])} ({sum(test[2])} pos)")
    return train, val, test

UAH_SOURCE_HZ = 10  # scripts/prepare_uah_driveset.py resamples UAH to 10 Hz (TARGET_HZ=10)

def resample_to_target_rate(df, source_hz, target_hz):
    """Upsample a trip dataframe via linear interpolation so window
    DURATION matches the Kaggle crash data's 50 Hz assumption, instead of
    just window SAMPLE COUNT. Without this, a 100-sample UAH window spans
    10 real seconds while a 100-sample Kaggle crash window spans 2 real
    seconds -- a confound a classifier could exploit (e.g. peak-to-peak or
    energy stats accumulate over a longer window) instead of learning
    genuine crash kinematics. This does not invent real high-frequency
    content (the source is band-limited to <=5 Hz by the Nyquist limit of a
    10 Hz sensor either way), but it does fix window duration, which is the
    more severe and more easily-exploitable confound of the two."""
    if source_hz == target_hz or len(df) < 2:
        return df
    n_src = len(df)
    duration_s = (n_src - 1) / source_hz
    n_dst = max(2, int(round(duration_s * target_hz)) + 1)
    t_src = np.arange(n_src) / source_hz
    t_dst = np.linspace(0, t_src[-1], n_dst)
    return pd.DataFrame({col: np.interp(t_dst, t_src, df[col].values) for col in df.columns})


def load_uah_split(uah_trip_dir, window_size=100, step_size=50,
                    test_frac=0.15, val_frac=0.15, seed=42):
    """Split UAH-DriveSet by WHOLE TRIP (group split), reading the clean
    per-trip CSVs (continuous, non-overlapping, one row per real 10 Hz
    timestep) rather than the pre-windowed/flattened uah_processed.csv.
    An earlier version of this function grouped uah_processed.csv by its
    'trip' column and re-windowed with a second, differently-sized window
    (100/50 vs. the 20/10 baked into that file at 10 Hz) -- re-windowing an
    already-overlapping, pre-windowed file produces incoherent,
    discontinuous windows. Reading the original per-trip CSVs avoids that
    entirely, and resample_to_target_rate() fixes the 10 Hz -> 50 Hz
    duration mismatch."""
    empty = ([], [], [])
    if not uah_trip_dir or not os.path.exists(uah_trip_dir):
        print("[WARNING] UAH trip_csvs folder not found. Continuing with Kaggle only.")
        return empty, empty, empty

    print("Processing UAH Dataset (per-trip CSVs)...")
    csv_files = sorted(glob.glob(os.path.join(uah_trip_dir, "*.csv")))
    if not csv_files:
        print(f"[WARNING] No trip CSVs found in {uah_trip_dir}.")
        return empty, empty, empty

    rng = np.random.RandomState(seed)
    trips = list(csv_files)
    rng.shuffle(trips)
    n = len(trips)
    n_test = max(1, int(round(n * test_frac)))
    n_val = max(1, int(round(n * val_frac)))
    test_trips = trips[:n_test]
    val_trips = trips[n_test:n_test + n_val]
    train_trips = trips[n_test + n_val:]
    print(f"UAH trip split: train={len(train_trips)} val={len(val_trips)} test={len(test_trips)} trips")

    def windows_for(trip_list):
        X_stat, X_raw, y = [], [], []
        mags = []
        for f in trip_list:
            try:
                df = pd.read_csv(f)
                required = ['acc_x', 'acc_y', 'acc_z', 'gyro_x', 'gyro_y', 'gyro_z']
                if not all(c in df.columns for c in required) or len(df) < 2:
                    continue
                df = resample_to_target_rate(df, UAH_SOURCE_HZ, 50)
                gd = df[required].values
                # Same gravity normalization as the Kaggle source, applied
                # identically so the two sources share one convention.
                # Near no-op here (UAH is already gravity-compensated).
                gd[:, :3] = remove_gravity_component(gd[:, :3])
                mags.append(np.sqrt((gd[:, :3] ** 2).sum(axis=1)).mean())
                acc_mag = np.sqrt(np.sum(gd[:, :3]**2, axis=1, keepdims=True))
                gyro_mag = np.sqrt(np.sum(gd[:, 3:6]**2, axis=1, keepdims=True))
                gd = np.hstack([gd, acc_mag, gyro_mag])
                gl = np.zeros(len(gd))  # all UAH data is normal driving
                xs, xr, yl = windows_in_range(gd, gl, 0, len(gd), window_size, step_size)
                X_stat.extend(xs); X_raw.extend(xr); y.extend(yl)
            except Exception as e:
                print(f"  Warning: could not load {os.path.basename(f)}: {e}")
        if mags:
            print(f"  UAH after gravity normalization: mean |acc| = {np.mean(mags):.2f} m/s^2")
        return X_stat, X_raw, y

    return windows_for(train_trips), windows_for(val_trips), windows_for(test_trips)

def preprocess_combined_data(kaggle_path, uah_path, window_size=100, step_size=50):
    """Combine Kaggle (timeline-block split) + UAH (trip split) into
    leakage-safe train/val/test sets."""
    print("\n=== Step 2: Processing Datasets (leakage-safe split) ===")
    k_train, k_val, k_test = load_kaggle_crash_split(kaggle_path, window_size, step_size)
    u_train, u_val, u_test = load_uah_split(uah_path, window_size, step_size)

    # Track which SOURCE each window came from. This matters: every positive
    # comes from Kaggle and ~99% of negatives come from UAH, so a model could
    # score well by detecting the source rather than detecting a crash. The
    # only honest test of crash detection is performance measured WITHIN the
    # Kaggle source alone (crash vs. non-crash windows from the same file,
    # same sensor, same noise floor) -- see the within-source evaluation in
    # IEEE_PAPER_METRICS_GENERATOR.md.
    def combine(a, b):
        stat = list(a[0]) + list(b[0])
        raw = list(a[1]) + list(b[1])
        y = list(a[2]) + list(b[2])
        src = ['kaggle'] * len(a[2]) + ['uah'] * len(b[2])
        return np.array(stat), np.array(raw), np.array(y), np.array(src)

    X_train_stat, X_train_raw, y_train, src_train = combine(k_train, u_train)
    X_val_stat, X_val_raw, y_val, src_val = combine(k_val, u_val)
    X_test_stat, X_test_raw, y_test, src_test = combine(k_test, u_test)

    print(f"Train: {len(y_train)} ({int(np.sum(y_train)) if len(y_train) else 0} pos)")
    print(f"Val:   {len(y_val)} ({int(np.sum(y_val)) if len(y_val) else 0} pos)")
    print(f"Test:  {len(y_test)} ({int(np.sum(y_test)) if len(y_test) else 0} pos)")

    # Residual source-separability warning: after gravity normalization the two
    # sources should have comparable mean energy. A large remaining gap means a
    # source-identifying signal may still be available to the model.
    for name, Xs, srcs in [("train", X_train_stat, src_train)]:
        if len(Xs) and (srcs == 'kaggle').any() and (srcs == 'uah').any():
            # feature 0 of each 7-feature channel block is the channel mean;
            # use overall feature-vector RMS as a coarse energy proxy
            k_energy = np.sqrt((Xs[srcs == 'kaggle'] ** 2).mean())
            u_energy = np.sqrt((Xs[srcs == 'uah'] ** 2).mean())
            ratio = max(k_energy, u_energy) / max(1e-9, min(k_energy, u_energy))
            print(f"[CHECK] {name} feature energy -- kaggle={k_energy:.3f} uah={u_energy:.3f} "
                  f"(ratio {ratio:.1f}x)")
            if ratio > 3.0:
                print("[WARNING] Large residual energy gap between sources. The model may still be")
                print("[WARNING] able to identify the source rather than the crash. Trust the")
                print("[WARNING] WITHIN-KAGGLE metrics over the overall metrics.")

    return {
        'X_train_stat': X_train_stat, 'X_train_raw': X_train_raw, 'y_train': y_train,
        'X_val_stat': X_val_stat, 'X_val_raw': X_val_raw, 'y_val': y_val,
        'X_test_stat': X_test_stat, 'X_test_raw': X_test_raw, 'y_test': y_test,
        'src_train': src_train, 'src_val': src_val, 'src_test': src_test,
    }

# =====================================================================
# 3. RANDOM FOREST TRAINING
# =====================================================================
def train_rf(X_train, y_train, X_val, y_val):
    print("\n=== Step 3: Training Random Forest ===")

    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_val_scaled = scaler.transform(X_val)

    rf = RandomForestClassifier(n_estimators=100, random_state=42, n_jobs=-1, class_weight='balanced')
    rf.fit(X_train_scaled, y_train)

    print("\nRF Validation Report (held-out trips/blocks, never seen in training):")
    print(classification_report(y_val, rf.predict(X_val_scaled)))

    joblib.dump(rf, "/kaggle/working/models/saved_model/crash_detector_rf.joblib")
    joblib.dump(scaler, "/kaggle/working/models/saved_model/crash_detector_scaler.joblib")
    print("Saved RF models to /kaggle/working/models/saved_model/")
    return rf, scaler

# =====================================================================
# 4. 1D-CNN (PYTORCH) TRAINING & ONNX EXPORT
# =====================================================================
class TemporalAttention(nn.Module):
    def __init__(self, hidden_size):
        super(TemporalAttention, self).__init__()
        self.attention = nn.Sequential(
            nn.Linear(hidden_size, hidden_size // 2),
            nn.Tanh(),
            nn.Linear(hidden_size // 2, 1)
        )

    def forward(self, lstm_out):
        # lstm_out shape: (batch_size, seq_len, hidden_size)
        attn_weights = torch.softmax(self.attention(lstm_out), dim=1)
        # Context vector shape: (batch_size, hidden_size)
        context = torch.sum(attn_weights * lstm_out, dim=1)
        return context, attn_weights

class CrashHybridAttentionNet(nn.Module):
    def __init__(self, in_channels=8, seq_len=100):
        super(CrashHybridAttentionNet, self).__init__()
        # 1. Spatial Feature Extraction (CNN)
        self.conv = nn.Sequential(
            nn.Conv1d(in_channels, 32, kernel_size=5, padding=2), nn.BatchNorm1d(32), nn.ReLU(), nn.MaxPool1d(2),
            nn.Conv1d(32, 64, kernel_size=5, padding=2), nn.BatchNorm1d(64), nn.ReLU(), nn.MaxPool1d(2)
        )
        
        # CNN outputs: (batch, 64, 25). We need to permute for LSTM: (batch, seq, features) -> (batch, 25, 64)
        
        # 2. Temporal Dependency Modeling (BiLSTM)
        self.lstm = nn.LSTM(input_size=64, hidden_size=64, num_layers=2, 
                            batch_first=True, bidirectional=True, dropout=0.3)
        
        # 3. Temporal Attention Mechanism
        self.attention = TemporalAttention(hidden_size=128) # 64 * 2 for bidirectional
        
        # Fully Connected Classifier
        self.fc = nn.Sequential(
            nn.Linear(128, 64), 
            nn.ReLU(), 
            nn.Dropout(0.4), 
            nn.Linear(64, 1), 
            nn.Sigmoid()
        )
        
    def forward(self, x):
        # x shape: (batch, 8, 100)
        c_out = self.conv(x) # (batch, 64, 25)
        c_out = c_out.permute(0, 2, 1) # (batch, 25, 64)
        
        lstm_out, _ = self.lstm(c_out) # lstm_out: (batch, 25, 128)
        
        context, _ = self.attention(lstm_out) # context: (batch, 128)
        
        return self.fc(context)

def train_cnn(X_train, y_train, X_val, y_val, epochs=15, batch_size=64):
    print("\n=== Step 4: Training 1D-CNN ===")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")

    train_loader = DataLoader(TensorDataset(torch.tensor(X_train, dtype=torch.float32),
                                          torch.tensor(y_train, dtype=torch.float32).unsqueeze(1)),
                              batch_size=batch_size, shuffle=True)
    val_x = torch.tensor(X_val, dtype=torch.float32).to(device)
    val_y_np = np.asarray(y_val)

    model = CrashHybridAttentionNet().to(device)
    criterion = nn.BCELoss()
    optimizer = optim.Adam(model.parameters(), lr=0.001)

    for epoch in range(epochs):
        model.train()
        for batch_x, batch_y in train_loader:
            optimizer.zero_grad()
            criterion(model(batch_x.to(device)), batch_y.to(device)).backward()
            optimizer.step()

        model.eval()
        with torch.no_grad():
            val_probs = model(val_x).cpu().numpy().flatten()
        val_auc = roc_auc_score(val_y_np, val_probs) if len(np.unique(val_y_np)) > 1 else float('nan')
        print(f"Epoch {epoch+1}/{epochs} completed. val_auc(held-out trips/blocks)={val_auc:.4f}")

    # Export ONNX
    model.eval()
    dummy_input = torch.randn(1, 8, 100).to(device)
    torch.onnx.export(model, dummy_input, "/kaggle/working/models/saved_model/crash_detector_cnn.onnx", 
                      input_names=['input'], output_names=['output'],
                      dynamic_axes={'input': {0: 'batch_size'}, 'output': {0: 'batch_size'}})
    print("Saved CNN model to /kaggle/working/models/saved_model/crash_detector_cnn.onnx")
    return model

# =====================================================================
# MAIN EXECUTION
# =====================================================================
if __name__ == "__main__":
    k_path, u_path = setup_datasets()
    splits = preprocess_combined_data(k_path, u_path)
    if len(splits['y_train']) > 0:
        train_rf(splits['X_train_stat'], splits['y_train'], splits['X_val_stat'], splits['y_val'])
        train_cnn(splits['X_train_raw'], splits['y_train'], splits['X_val_raw'], splits['y_val'], epochs=15)

        # Persist the held-out TEST split (never touched during training/val)
        # so the IEEE metrics/graphs script evaluates on this EXACT split
        # instead of re-deriving its own — re-deriving independently is what
        # let leakage sneak in the first time even after fixing training.
        np.savez(
            "/kaggle/working/models/saved_model/test_split.npz",
            X_test_stat=splits['X_test_stat'],
            X_test_raw=splits['X_test_raw'],
            y_test=splits['y_test'],
            src_test=splits['src_test'],  # needed for the within-source honesty check
        )
        print(f"\nSaved held-out test split ({len(splits['y_test'])} windows, never used in train/val) to test_split.npz")
        print("\n✅ Training Complete. Download files from /kaggle/working/models/saved_model/")
    else:
        print("Error: No data available for training.")
```

---

## 📥 KAGGLE NOTEBOOK SETUP STEPS

### 1. Upload Your Datasets
1. Go to kaggle.com and click **New Notebook**.
2. On the right-hand panel, click **+ Add Data**.
3. Choose **Upload** (up arrow icon).
4. Upload the Kaggle IMU crash CSV, **and separately zip and upload the
   `data/processed/uah_driveset/trip_csvs/` folder** (one CSV per trip) as
   its own dataset. **Do not upload `uah_processed.csv` any more** — it is
   pre-windowed at 10 Hz with 50%-overlapping windows already baked in, and
   re-windowing it a second time at a different size/rate produced
   incoherent windows and a 10-second-vs-2-second window-duration mismatch
   against the Kaggle crash data (see `load_uah_split` docstring in the
   script above for the full explanation). `trip_csvs/` is the clean,
   continuous, per-trip source the corrected script expects.
5. Once uploaded, they will appear under `/kaggle/input/` on the right panel
   — the script looks for a folder literally named `trip_csvs` anywhere
   under `/kaggle/input`, so keep that folder name when zipping/uploading.

### 2. Run the Training Script
1. Ensure the notebook is set to use **Python 3**. Enabling the GPU (Settings -> Accelerator -> GPU) is recommended to train the CNN faster.
2. Paste the large script above into a single cell and execute it.
3. The script will automatically search through `/kaggle/input` for the `trip_csvs` folder and the Kaggle IMU CSV, extract features, and train the models.

### 3. Download and Update Workspace
Once training is done, expand the **Output** folder (`/kaggle/working/`) on the right sidebar and download the resulting files:
- `models/saved_model/crash_detector_rf.joblib`
- `models/saved_model/crash_detector_scaler.joblib`
- `models/saved_model/crash_detector_cnn.onnx`
- `models/saved_model/test_split.npz` — the held-out test set. **Required** for `IEEE_PAPER_METRICS_GENERATOR.md`, which now loads this file instead of re-splitting, so the paper's figures reflect genuine held-out performance rather than a second, independently-derived (and previously leaky) split.

Place these inside your local project at:
`d:\Emergency route sync\models\crash_detector\saved_model\`

This allows `inference.py` to seamlessly load your newly trained, superior model!

**Sanity check before trusting any of these numbers:** if accuracy/precision/recall/F1/ROC-AUC all come back as exactly 1.0000 again, that is a leakage red flag, not a good result — real IMU crash detection does not score perfectly on held-out data. Double-check before reporting it anywhere.
