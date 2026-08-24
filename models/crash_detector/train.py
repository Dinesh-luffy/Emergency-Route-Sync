"""
Model 1: Crash Detection - TensorFlow Lite Training & Export Scaffolding

This script trains a 1D-CNN + Random Forest ensemble for crash detection
from IMU time-series data and exports to TensorFlow Lite format.

NOTE: Model requires localized Indian road training data to distinguish
pothole high-G spikes from actual impacts. This is a critical constraint
documented here for future data collection.

Inputs:
- IMU time-series (accelerometer + gyroscope): 6 channels
- Window size: 2 seconds at 50Hz = 100 samples
- Output: Crash probability (0-1), binary threshold at 0.5

Architecture:
- Random Forest on hand-crafted statistical features (primary, interpretable)
- 1D-CNN on raw time-series (secondary, for paper/benchmark quality)

Datasets:
- Kaggle: Smartphone IMU Road Accident Detection (crash positive samples)
- UAH-DriveSet: Normal/aggressive/drowsy driving (negative samples)
"""
from __future__ import annotations

import os
import json
import warnings
from pathlib import Path
from typing import Tuple, Dict, Any, Optional

import numpy as np
import pandas as pd
import joblib
from tqdm import tqdm
from sklearn.ensemble import RandomForestClassifier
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
    print("TensorFlow not available. Install with: pip install tensorflow>=2.15")

# ONNX export
try:
    import onnx
    import onnxmltools
    from onnxmltools.convert import convert_sklearn
    from onnxmltools.convert.common.data_types import FloatTensorType
    HAS_ONNX = True
except ImportError:
    HAS_ONNX = False
    print("ONNX tools not available. Install with: pip install onnxmltools onnx")


# ============================================================================
# CONFIGURATION
# ============================================================================
class Config:
    # Data
    WINDOW_SIZE = 100        # 2 seconds @ 50Hz
    WINDOW_STRIDE = 50       # 50% overlap
    N_CHANNELS = 6           # acc_x, acc_y, acc_z, gyro_x, gyro_y, gyro_z
    N_FEATURES = 8           # 6 raw + acc_mag + gyro_mag
    SAMPLING_RATE = 50       # Hz

    # Feature extraction (per channel: mean, std, min, max, ptp, rms, energy)
    FEATURES_PER_CHANNEL = 7
    N_HANDCRAFTED_FEATURES = N_CHANNELS * FEATURES_PER_CHANNEL  # 42

    # Paths
    DATA_DIR = Path("./data/processed")
    MODEL_DIR = Path("./models/crash_detector/saved_model")

    # Training
    RF_N_ESTIMATORS = 200
    RF_MAX_DEPTH = 15
    RF_CLASS_WEIGHT = "balanced"
    RANDOM_STATE = 42

    # CNN
    CNN_EPOCHS = 50
    CNN_BATCH_SIZE = 64
    CNN_LEARNING_RATE = 1e-3
    CNN_PATIENCE = 10

    # TFLite
    TFLITE_OPTIMIZE = True  # Post-training quantization


CONFIG = Config()


# ============================================================================
# FEATURE EXTRACTION
# ============================================================================
def extract_handcrafted_features(window: np.ndarray) -> np.ndarray:
    """
    Extract statistical features from a window of IMU data.

    Args:
        window: Shape (window_size, 8) - [acc_x, acc_y, acc_z, gyro_x, gyro_y, gyro_z, acc_mag, gyro_mag]

    Returns:
        Feature vector of shape (42,) - 7 features per 6 channels
    """
    features = []
    # Only use first 6 channels (raw acc/gyro) for handcrafted features
    for ch in range(6):
        series = window[:, ch]
        features.extend([
            np.mean(series),
            np.std(series),
            np.min(series),
            np.max(series),
            np.max(series) - np.min(series),  # Peak-to-peak
            np.sqrt(np.mean(series**2)),       # RMS
            np.sum(series**2) / len(series),   # Energy
        ])
    return np.array(features)


def extract_features_from_windows(windows: np.ndarray) -> np.ndarray:
    """
    Extract features from multiple windows.

    Args:
        windows: Shape (n_windows, window_size, 8)

    Returns:
        Feature matrix: Shape (n_windows, 42)
    """
    n_windows = windows.shape[0]
    features = np.zeros((n_windows, CONFIG.N_HANDCRAFTED_FEATURES))
    for i in range(n_windows):
        features[i] = extract_handcrafted_features(windows[i])
    return features


# ============================================================================
# DATA LOADING & PREPROCESSING (LEAKAGE-SAFE SPLITTING)
# ============================================================================
# IMPORTANT: windows use 50% overlap (WINDOW_STRIDE=50, WINDOW_SIZE=100), so
# adjacent windows share half their samples. Pooling all windows and THEN
# doing a random train/test split (the old approach) lets near-duplicate
# windows land on both sides of the split, so the model appears to
# "memorize" rather than generalize. This produced a suspicious 1.0000
# accuracy/precision/recall/F1/ROC-AUC across both RF and CNN on the actual
# Kaggle training run for this project — a leakage signature, not a result.
#
# Fix: split BEFORE windowing.
#   - The Kaggle crash CSV has no trip/session column, so it is split into
#     many small CONTIGUOUS CHUNKS, tagged by whether they contain any
#     crash-labeled row, and chunks are then assigned to train/val/test as
#     whole groups (STRATIFIED so positive-containing chunks are spread
#     across all three splits) — windowing each chunk independently so no
#     window straddles a chunk boundary. A single 70/15/15 timeline cut
#     (an earlier version of this function) failed in practice: on
#     road_accident_imu_dataset_8000.csv the crash-positive rows are
#     concentrated near the end of the file, so the one cut point put 100%
#     of the positive windows in test and ZERO in train/val (train showed
#     "0 pos" despite 8000+ windows; CNN val_auc was nan every epoch
#     because val had only one class present). Chunking fixes this
#     regardless of where in the file the positive rows fall.
#   - UAH-DriveSet has one CSV per trip, so it is split by WHOLE TRIP
#     (group split) — every window from a given trip goes to exactly one
#     of train/val/test.
def _windows_in_range(
    data: np.ndarray, labels: np.ndarray, start: int, end: int
) -> Tuple[np.ndarray, np.ndarray]:
    """Slide windows strictly inside [start, end) so none straddle a split boundary."""
    windows, window_labels = [], []
    for i in range(start, end - CONFIG.WINDOW_SIZE, CONFIG.WINDOW_STRIDE):
        window = data[i:i + CONFIG.WINDOW_SIZE]
        label = labels[i:i + CONFIG.WINDOW_SIZE]
        window_label = 1 if np.any(label == 1) else 0
        windows.append(window)
        window_labels.append(window_label)
    return np.array(windows), np.array(window_labels)


UAH_SOURCE_HZ = 10  # scripts/prepare_uah_driveset.py resamples UAH to 10 Hz (TARGET_HZ=10)


def remove_gravity_component(
    accel_xyz: np.ndarray, fs: float = 50.0, cutoff_hz: float = 0.05
) -> np.ndarray:
    """Normalize accelerometer data to a gravity-compensated (linear
    acceleration) convention by estimating gravity as the low-frequency
    component and subtracting it.

    WHY THIS EXISTS (measured, not hypothetical): the Kaggle crash CSV was
    recorded with gravity INCLUDED (mean |acc| = 10.2 m/s^2) while
    UAH-DriveSet is gravity-compensated (mean |acc| = 0.43 m/s^2). Because
    acc_mag is one of the 8 model input channels, that difference is a
    PERFECTLY SEPARATING feature with nothing to do with crashes -- a
    classifier scores ~1.0 simply by detecting which source file a window came
    from. This was the root cause of persistently perfect metrics that survived
    both the train/test-leakage fix and the sample-rate fix.

    Gravity is constant in the world frame but rotates slowly in the device
    frame as the vehicle pitches and rolls, so it appears as the low-frequency
    component.

    CUTOFF CHOICE (0.05 Hz) was tuned empirically against three competing
    requirements -- measured retention at each candidate cutoff:

        cutoff | crash peak kept | 2 s braking kept | hill-transition artifact
        0.30   |      90.4%      |       6.6%       |  0.079
        0.10   |      93.6%      |      58.0%       |  0.082
        0.05   |      94.2%      |      75.6%       |  0.098   <-- chosen
        0.02   |      94.5%      |      85.6%       |  0.164

    Crash pulses (80-150 ms, ~7-12 Hz) survive at any of these. The real
    tension is sustained braking (a ~2 s near-DC plateau, which a
    too-aggressive filter mistakes for gravity and removes) against tracking
    genuine gravity rotation when the vehicle pitches on a hill (which a
    too-slow filter fails to follow, leaving a false longitudinal signal).
    0.05 Hz keeps three quarters of the braking signal while barely degrading
    gravity tracking; 0.02 Hz doubles the hill artifact for little further
    gain.

    Applied IDENTICALLY to both data sources so the convention is guaranteed
    consistent -- close to a no-op on already-compensated UAH data.
    """
    from scipy.signal import butter, filtfilt

    accel_xyz = np.asarray(accel_xyz, dtype=float)
    if len(accel_xyz) < 30:  # too short for filtfilt; fall back to mean removal
        return accel_xyz - accel_xyz.mean(axis=0)
    b, a = butter(2, cutoff_hz / (fs / 2.0), btype='low')
    gravity = filtfilt(b, a, accel_xyz, axis=0)
    return accel_xyz - gravity


def _resample_to_target_rate(
    df: pd.DataFrame, source_hz: float, target_hz: float
) -> pd.DataFrame:
    """Upsample a trip dataframe from source_hz to target_hz via linear
    interpolation on every numeric column.

    UAH trip CSVs are saved at 10 Hz, but downstream windowing uses a fixed
    sample COUNT (CONFIG.WINDOW_SIZE=100) assuming CONFIG.SAMPLING_RATE=50 Hz.
    Without this, a 100-sample UAH window spans 10 real seconds while a
    100-sample Kaggle crash window spans 2 real seconds -- a confound a
    classifier could exploit (e.g. peak-to-peak/energy stats over a longer
    window) instead of learning genuine crash kinematics. This does not
    invent real 50 Hz-resolution signal content (the source is fundamentally
    band-limited to <=5 Hz by the Nyquist limit of a 10 Hz sensor), but it
    does fix window DURATION to be consistent across both data sources,
    which is the more severe and more easily-exploitable confound."""
    if source_hz == target_hz or len(df) < 2:
        return df
    n_src = len(df)
    duration_s = (n_src - 1) / source_hz
    n_dst = max(2, int(round(duration_s * target_hz)) + 1)
    t_src = np.arange(n_src) / source_hz
    t_dst = np.linspace(0, t_src[-1], n_dst)
    out = {col: np.interp(t_dst, t_src, df[col].values) for col in df.columns}
    return pd.DataFrame(out)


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


def load_and_preprocess_imu_data_split(
    data_path: Path, test_size: float = 0.15, val_size: float = 0.15,
    n_chunks: int = 20,
) -> Dict[str, np.ndarray]:
    """
    Load the Kaggle crash CSV and split it into many small chunks assigned
    to train/val/test as whole groups, stratified so crash-containing
    chunks are spread across all three splits, before windowing — so
    overlapping windows never straddle a split boundary AND no split can
    end up with zero positive examples just because the file happens to
    concentrate its crash rows in one region.

    Expected CSV format:
    acc_x, acc_y, acc_z, gyro_x, gyro_y, gyro_z, speed, gps_lat, gps_lon, label
    Where label: 1 = crash, 0 = normal
    """
    print(f"Loading data from {data_path}...")

    if data_path.suffix == ".csv":
        df = pd.read_csv(data_path)
    elif data_path.suffix == ".parquet":
        df = pd.read_parquet(data_path)
    else:
        raise ValueError(f"Unsupported format: {data_path.suffix}")

    imu_cols = ['acc_x', 'acc_y', 'acc_z', 'gyro_x', 'gyro_y', 'gyro_z']
    for col in imu_cols:
        if col not in df.columns:
            raise ValueError(f"Missing required column: {col}")

    # Normalize gravity convention BEFORE computing magnitudes (see
    # remove_gravity_component docstring -- fixes the 10.2 vs 0.43 m/s^2
    # cross-source confound).
    mag_before = np.sqrt((df[['acc_x', 'acc_y', 'acc_z']].values ** 2).sum(axis=1)).mean()
    df[['acc_x', 'acc_y', 'acc_z']] = remove_gravity_component(
        df[['acc_x', 'acc_y', 'acc_z']].values)
    mag_after = np.sqrt((df[['acc_x', 'acc_y', 'acc_z']].values ** 2).sum(axis=1)).mean()
    print(f"  Kaggle gravity normalization: mean |acc| {mag_before:.2f} -> {mag_after:.2f} m/s^2")

    df['acc_mag'] = np.sqrt(df['acc_x']**2 + df['acc_y']**2 + df['acc_z']**2)
    df['gyro_mag'] = np.sqrt(df['gyro_x']**2 + df['gyro_y']**2 + df['gyro_z']**2)

    label_col = 'label' if 'label' in df.columns else 'crash'
    if label_col not in df.columns:
        raise ValueError("No label column found (expected 'label' or 'crash')")

    data = df[imu_cols + ['acc_mag', 'gyro_mag']].values
    labels = df[label_col].values
    n = len(data)

    bounds = np.linspace(0, n, n_chunks + 1).astype(int)
    chunks = [(bounds[i], bounds[i + 1]) for i in range(n_chunks)
              if bounds[i + 1] - bounds[i] > CONFIG.WINDOW_SIZE]
    pos_chunks = [c for c in chunks if np.any(labels[c[0]:c[1]] == 1)]
    neg_chunks = [c for c in chunks if c not in pos_chunks]

    print(f"Kaggle crash CSV: {len(chunks)} chunks, {len(pos_chunks)} contain "
          f"at least one crash-labeled row")
    if len(pos_chunks) < 3:
        print(f"[WARNING] Only {len(pos_chunks)} chunk(s) out of {n_chunks} contain "
              f"crash-positive rows. This dataset may contain very few distinct crash "
              f"events (possibly a single one) — a split cannot give train/val/test "
              f"independent positive examples if the positive signal isn't independently "
              f"replicated across the file. Treat any resulting metrics as provisional and "
              f"consider sourcing a larger/richer crash dataset with multiple distinct "
              f"crash events before trusting them.")

    rng = np.random.RandomState(CONFIG.RANDOM_STATE)
    pos_train, pos_val, pos_test = _allocate_groups(pos_chunks, test_size, val_size, rng)
    neg_train, neg_val, neg_test = _allocate_groups(neg_chunks, test_size, val_size, rng)

    def windows_for(chunk_list):
        if not chunk_list:
            return np.array([]), np.array([])
        ws, ls = [], []
        for s, e in chunk_list:
            w, l = _windows_in_range(data, labels, s, e)
            if len(w):
                ws.extend(w)
                ls.extend(l)
        return (np.array(ws), np.array(ls)) if ws else (np.array([]), np.array([]))

    X_train, y_train = windows_for(pos_train + neg_train)
    X_val, y_val = windows_for(pos_val + neg_val)
    X_test, y_test = windows_for(pos_test + neg_test)

    print(f"Kaggle crash CSV split (stratified chunk split): "
          f"train={len(y_train)} ({int(y_train.sum()) if len(y_train) else 0} pos)  "
          f"val={len(y_val)} ({int(y_val.sum()) if len(y_val) else 0} pos)  "
          f"test={len(y_test)} ({int(y_test.sum()) if len(y_test) else 0} pos)")

    return {
        'X_train': X_train, 'y_train': y_train,
        'X_val': X_val, 'y_val': y_val,
        'X_test': X_test, 'y_test': y_test,
    }


def load_uah_driveset_split(
    data_dir: Path, test_size: float = 0.15, val_size: float = 0.15
) -> Dict[str, np.ndarray]:
    """
    Load UAH-DriveSet as negative samples, split by WHOLE TRIP (group
    split) so no trip's overlapping windows appear in more than one of
    train/val/test.

    Expected structure (from prepare_uah_driveset.py):
    data_dir/trip_csvs/*.csv with columns:
    acc_x, acc_y, acc_z, gyro_x, gyro_y, gyro_z, speed, gps_lat, gps_lon, label
    """
    print(f"Loading UAH-DriveSet from {data_dir}...")

    trip_csvs_dir = data_dir / "trip_csvs"
    if trip_csvs_dir.exists():
        csv_files = sorted(trip_csvs_dir.glob("*.csv"))
        print(f"Found {len(csv_files)} processed trip CSVs in {trip_csvs_dir}")
    else:
        csv_files = sorted(data_dir.glob("*.csv"))
        print(f"Found {len(csv_files)} CSV files in {data_dir}")

    empty = {k: np.array([]) for k in
             ('X_train', 'y_train', 'X_val', 'y_val', 'X_test', 'y_test')}
    if not csv_files:
        print(f"No CSV files found in {data_dir}")
        return empty

    rng = np.random.RandomState(CONFIG.RANDOM_STATE)
    trips = list(csv_files)
    rng.shuffle(trips)
    n = len(trips)
    n_test = max(1, int(round(n * test_size)))
    n_val = max(1, int(round(n * val_size)))
    test_trips = set(trips[:n_test])
    val_trips = set(trips[n_test:n_test + n_val])
    train_trips = set(trips[n_test + n_val:])
    print(f"UAH trip split: train={len(train_trips)} val={len(val_trips)} test={len(test_trips)} trips")

    def windows_for(trip_set) -> Tuple[np.ndarray, np.ndarray]:
        all_windows, all_labels = [], []
        for csv_file in tqdm(sorted(trip_set), desc="Loading UAH trips"):
            try:
                df = pd.read_csv(csv_file)
                required_cols = ['acc_x', 'acc_y', 'acc_z', 'gyro_x', 'gyro_y', 'gyro_z']
                for col in required_cols:
                    if col not in df.columns:
                        raise ValueError(f"Missing column {col} in {csv_file.name}")

                df = _resample_to_target_rate(df, UAH_SOURCE_HZ, CONFIG.SAMPLING_RATE)
                imu_data = df[required_cols].values
                # Same gravity normalization as the Kaggle source, applied
                # identically so both share one convention (near no-op here).
                imu_data[:, :3] = remove_gravity_component(imu_data[:, :3])
                acc_mag = np.sqrt(np.sum(imu_data[:, :3]**2, axis=1, keepdims=True))
                gyro_mag = np.sqrt(np.sum(imu_data[:, 3:6]**2, axis=1, keepdims=True))
                data = np.hstack([imu_data, acc_mag, gyro_mag])
                labels = np.zeros(len(data))

                w, l = _windows_in_range(data, labels, 0, len(data))
                if len(w):
                    all_windows.extend(w)
                    all_labels.extend(l)
            except Exception as e:
                print(f"  Warning: Could not load {csv_file.name}: {e}")

        if not all_windows:
            return np.array([]), np.array([])
        return np.array(all_windows), np.array(all_labels)

    X_train, y_train = windows_for(train_trips)
    X_val, y_val = windows_for(val_trips)
    X_test, y_test = windows_for(test_trips)
    print(f"UAH-DriveSet windows: train={len(y_train)} val={len(y_val)} test={len(y_test)}")

    return {
        'X_train': X_train, 'y_train': y_train,
        'X_val': X_val, 'y_val': y_val,
        'X_test': X_test, 'y_test': y_test,
    }


def combine_splits(*split_dicts: Dict[str, np.ndarray]) -> Dict[str, np.ndarray]:
    """Concatenate same-role arrays (X_train with X_train, etc.) across
    multiple already-leakage-safe split dicts, skipping empty sources."""
    result: Dict[str, np.ndarray] = {}
    for key in ('X_train', 'y_train', 'X_val', 'y_val', 'X_test', 'y_test'):
        parts = [d[key] for d in split_dicts if key in d and len(d[key])]
        result[key] = np.concatenate(parts, axis=0) if parts else np.array([])

    print(f"Train: {len(result['X_train'])} ({int(np.sum(result['y_train'])) if len(result['y_train']) else 0} pos)")
    print(f"Val:   {len(result['X_val'])} ({int(np.sum(result['y_val'])) if len(result['y_val']) else 0} pos)")
    print(f"Test:  {len(result['X_test'])} ({int(np.sum(result['y_test'])) if len(result['y_test']) else 0} pos)")
    return result


# ============================================================================
# MODEL TRAINING
# ============================================================================
def train_random_forest(
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_val: np.ndarray,
    y_val: np.ndarray,
) -> Tuple[RandomForestClassifier, StandardScaler]:
    """Train Random Forest on handcrafted features."""
    print("\n=== Training Random Forest ===")

    # Extract features
    print("Extracting handcrafted features...")
    X_train_feat = extract_features_from_windows(X_train)
    X_val_feat = extract_features_from_windows(X_val)

    # Scale
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train_feat)
    X_val_scaled = scaler.transform(X_val_feat)

    # Class weights
    class_weights = compute_class_weight(
        class_weight='balanced',
        classes=np.unique(y_train),
        y=y_train
    )
    class_weight_dict = {i: w for i, w in enumerate(class_weights)}

    # Train RF
    rf = RandomForestClassifier(
        n_estimators=CONFIG.RF_N_ESTIMATORS,
        max_depth=CONFIG.RF_MAX_DEPTH,
        class_weight=class_weight_dict,
        random_state=CONFIG.RANDOM_STATE,
        n_jobs=-1,
        verbose=1,
    )

    rf.fit(X_train_scaled, y_train)

    # Evaluate
    val_pred = rf.predict(X_val_scaled)
    val_prob = rf.predict_proba(X_val_scaled)[:, 1]

    print("\nValidation Results (RF):")
    print(classification_report(y_val, val_pred))
    print(f"ROC-AUC: {roc_auc_score(y_val, val_prob):.4f}")

    return rf, scaler


def build_cnn_model(input_shape: Tuple[int, int]) -> keras.Model:
    """Build 1D-CNN for raw time-series classification."""
    inputs = keras.Input(shape=input_shape)

    x = layers.Conv1D(64, 7, activation='relu', padding='same')(inputs)
    x = layers.BatchNormalization()(x)
    x = layers.MaxPooling1D(2)(x)
    x = layers.Dropout(0.2)(x)

    x = layers.Conv1D(128, 5, activation='relu', padding='same')(x)
    x = layers.BatchNormalization()(x)
    x = layers.MaxPooling1D(2)(x)
    x = layers.Dropout(0.2)(x)

    x = layers.Conv1D(256, 3, activation='relu', padding='same')(x)
    x = layers.BatchNormalization()(x)
    x = layers.GlobalAveragePooling1D()(x)
    x = layers.Dropout(0.3)(x)

    x = layers.Dense(64, activation='relu')(x)
    x = layers.Dropout(0.3)(x)
    outputs = layers.Dense(1, activation='sigmoid')(x)

    model = keras.Model(inputs, outputs, name='crash_detector_cnn')

    model.compile(
        optimizer=keras.optimizers.Adam(learning_rate=CONFIG.CNN_LEARNING_RATE),
        loss='binary_crossentropy',
        metrics=['accuracy', keras.metrics.AUC(name='auc')],
    )

    return model


def train_cnn(
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_val: np.ndarray,
    y_val: np.ndarray,
) -> keras.Model:
    """Train 1D-CNN on raw time-series."""
    print("\n=== Training 1D-CNN ===")

    if not HAS_TF:
        raise RuntimeError("TensorFlow not available")

    # CNN expects (batch, time_steps, channels)
    # Our data is (batch, time_steps, 8) - we use 6 raw channels
    X_train_cnn = X_train[:, :, :6].astype(np.float32)
    X_val_cnn = X_val[:, :, :6].astype(np.float32)

    model = build_cnn_model((CONFIG.WINDOW_SIZE, 6))
    model.summary()

    # Callbacks
    cb = [
        callbacks.EarlyStopping(
            monitor='val_auc', mode='max', patience=CONFIG.CNN_PATIENCE,
            restore_best_weights=True, verbose=1
        ),
        callbacks.ReduceLROnPlateau(
            monitor='val_auc', mode='max', factor=0.5, patience=5, verbose=1
        ),
        callbacks.ModelCheckpoint(
            str(CONFIG.MODEL_DIR / "crash_detector_cnn_best.keras"),
            monitor='val_auc', mode='max', save_best_only=True, verbose=1
        ),
    ]

    # Class weights
    class_weights = compute_class_weight('balanced', classes=np.unique(y_train), y=y_train)
    class_weight_dict = {i: w for i, w in enumerate(class_weights)}

    history = model.fit(
        X_train_cnn, y_train,
        validation_data=(X_val_cnn, y_val),
        epochs=CONFIG.CNN_EPOCHS,
        batch_size=CONFIG.CNN_BATCH_SIZE,
        class_weight=class_weight_dict,
        callbacks=cb,
        verbose=1,
    )

    return model


# ============================================================================
# EXPORT TO TFLITE / ONNX
# ============================================================================
def export_to_tflite(model: keras.Model, output_path: Path, optimize: bool = True):
    """Export Keras model to TensorFlow Lite format."""
    print(f"\n=== Exporting to TFLite: {output_path} ===")

    converter = tf.lite.TFLiteConverter.from_keras_model(model)

    if optimize:
        # Post-training quantization
        converter.optimizations = [tf.lite.Optimize.DEFAULT]
        # Optional: Full integer quantization (requires representative dataset)
        # converter.representative_dataset = representative_dataset_gen
        # converter.target_spec.supported_ops = [tf.lite.OpsSet.TFLITE_BUILTINS_INT8]
        # converter.inference_input_type = tf.int8
        # converter.inference_output_type = tf.int8

    tflite_model = converter.convert()

    output_path.write_bytes(tflite_model)
    print(f"TFLite model size: {len(tflite_model) / 1024:.1f} KB")

    # Save metadata
    metadata_path = output_path.with_suffix('.json')
    metadata = {
        "input_shape": [1, CONFIG.WINDOW_SIZE, 6],
        "input_dtype": "float32",
        "output_shape": [1, 1],
        "output_dtype": "float32",
        "threshold": 0.5,
        "sampling_rate_hz": CONFIG.SAMPLING_RATE,
        "window_size_samples": CONFIG.WINDOW_SIZE,
        "channels": ["acc_x", "acc_y", "acc_z", "gyro_x", "gyro_y", "gyro_z"],
    }
    metadata_path.write_text(json.dumps(metadata, indent=2))


def export_rf_to_onnx(rf: RandomForestClassifier, scaler: StandardScaler, output_path: Path):
    """Export Random Forest + Scaler to ONNX."""
    print(f"\n=== Exporting RF to ONNX: {output_path} ===")

    if not HAS_ONNX:
        raise RuntimeError("ONNX tools not available")

    # Create pipeline: scaler -> RF
    from sklearn.pipeline import Pipeline
    pipeline = Pipeline([
        ('scaler', scaler),
        ('rf', rf),
    ])

    # Convert
    initial_type = [('float_input', FloatTensorType([None, CONFIG.N_HANDCRAFTED_FEATURES]))]
    onnx_model = convert_sklearn(pipeline, initial_types=initial_type, target_opset=12)

    onnxmltools.utils.save_model(onnx_model, str(output_path))
    print(f"ONNX model saved: {output_path}")


def export_scaler_and_rf_joblib(rf: RandomForestClassifier, scaler: StandardScaler, model_dir: Path):
    """Save RF and scaler as joblib for Python inference."""
    model_dir.mkdir(parents=True, exist_ok=True)
    joblib.dump(rf, model_dir / "crash_detector_rf.joblib")
    joblib.dump(scaler, model_dir / "crash_detector_scaler.joblib")
    print(f"Joblib models saved to {model_dir}")


# ============================================================================
# MAIN PIPELINE
# ============================================================================
def main():
    """Main training and export pipeline."""
    CONFIG.MODEL_DIR.mkdir(parents=True, exist_ok=True)

    # 1. Load crash dataset (positive samples), split by contiguous
    #    timeline block BEFORE windowing (leakage-safe)
    crash_data_path = CONFIG.DATA_DIR / "imu_accident" / "crash_data.csv"
    if crash_data_path.exists():
        crash_splits = load_and_preprocess_imu_data_split(crash_data_path)
    else:
        print(f"Crash data not found at {crash_data_path}")
        print("Expected: Kaggle IMU Accident dataset")
        return

    # 2. Load UAH-DriveSet (negative samples), split by whole trip
    #    BEFORE windowing (leakage-safe)
    uah_path = CONFIG.DATA_DIR / "uah_driveset"
    if uah_path.exists():
        uah_splits = load_uah_driveset_split(uah_path)
        splits = combine_splits(crash_splits, uah_splits)
    else:
        print(f"UAH-DriveSet not found at {uah_path}, using crash data only")
        splits = crash_splits

    # 4. Train Random Forest (primary model)
    rf, scaler = train_random_forest(
        splits['X_train'], splits['y_train'],
        splits['X_val'], splits['y_val'],
    )

    # 5. Train CNN (secondary model)
    cnn_model = None
    if HAS_TF:
        cnn_model = train_cnn(
            splits['X_train'], splits['y_train'],
            splits['X_val'], splits['y_val'],
        )

    # 6. Final evaluation on test set
    print("\n=== Final Test Evaluation ===")
    X_test_feat = extract_features_from_windows(splits['X_test'])
    X_test_scaled = scaler.transform(X_test_feat)
    test_pred = rf.predict(X_test_scaled)
    test_prob = rf.predict_proba(X_test_scaled)[:, 1]

    print("Random Forest Test Results:")
    print(classification_report(splits['y_test'], test_pred))
    print(f"ROC-AUC: {roc_auc_score(splits['y_test'], test_prob):.4f}")
    print("Confusion Matrix:")
    print(confusion_matrix(splits['y_test'], test_pred))

    if cnn_model:
        X_test_cnn = splits['X_test'][:, :, :6].astype(np.float32)
        cnn_prob = cnn_model.predict(X_test_cnn).flatten()
        cnn_pred = (cnn_prob >= 0.5).astype(int)
        print("\nCNN Test Results:")
        print(classification_report(splits['y_test'], cnn_pred))
        print(f"ROC-AUC: {roc_auc_score(splits['y_test'], cnn_prob):.4f}")

    # 7. Persist the held-out test split so any downstream metrics/figure
    #    generation script evaluates on this exact split instead of
    #    re-deriving its own (re-deriving independently is what let
    #    leakage sneak back in before).
    np.savez(
        CONFIG.MODEL_DIR / "test_split.npz",
        X_test=splits['X_test'],
        y_test=splits['y_test'],
    )

    # 8. Export models
    export_scaler_and_rf_joblib(rf, scaler, CONFIG.MODEL_DIR)

    if HAS_ONNX:
        export_rf_to_onnx(rf, scaler, CONFIG.MODEL_DIR / "crash_detector_rf.onnx")

    if cnn_model and HAS_TF:
        export_to_tflite(cnn_model, CONFIG.MODEL_DIR / "crash_detector_cnn.tflite", CONFIG.TFLITE_OPTIMIZE)

    print("\n=== Training Complete ===")
    print(f"Models saved to: {CONFIG.MODEL_DIR}")
    print("\nNOTE: This model REQUIRES localized Indian road training data")
    print("to distinguish pothole high-G spikes from actual impacts.")
    print("Current training uses generic datasets - collect Indian road data for production.")


if __name__ == "__main__":
    main()