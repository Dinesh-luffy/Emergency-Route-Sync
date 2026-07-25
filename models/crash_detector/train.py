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
import os
import json
import warnings
from pathlib import Path
from typing import Tuple, Dict, Any, Optional

import numpy as np
import pandas as pd
import joblib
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
# DATA LOADING & PREPROCESSING
# ============================================================================
def load_and_preprocess_imu_data(data_path: Path) -> Tuple[np.ndarray, np.ndarray]:
    """
    Load and preprocess IMU crash dataset.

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

    # Expected columns
    imu_cols = ['acc_x', 'acc_y', 'acc_z', 'gyro_x', 'gyro_y', 'gyro_z']
    for col in imu_cols:
        if col not in df.columns:
            raise ValueError(f"Missing required column: {col}")

    # Compute magnitudes
    df['acc_mag'] = np.sqrt(df['acc_x']**2 + df['acc_y']**2 + df['acc_z']**2)
    df['gyro_mag'] = np.sqrt(df['gyro_x']**2 + df['gyro_y']**2 + df['gyro_z']**2)

    # Label column
    label_col = 'label' if 'label' in df.columns else 'crash'
    if label_col not in df.columns:
        raise ValueError("No label column found (expected 'label' or 'crash')")

    # Create sliding windows
    data = df[imu_cols + ['acc_mag', 'gyro_mag']].values
    labels = df[label_col].values

    windows = []
    window_labels = []

    for i in range(0, len(data) - CONFIG.WINDOW_SIZE, CONFIG.WINDOW_STRIDE):
        window = data[i:i + CONFIG.WINDOW_SIZE]
        label = labels[i:i + CONFIG.WINDOW_SIZE]

        # Label is positive if ANY sample in window is crash
        window_label = 1 if np.any(label == 1) else 0

        windows.append(window)
        window_labels.append(window_label)

    windows = np.array(windows)
    window_labels = np.array(window_labels)

    print(f"Created {len(windows)} windows")
    print(f"Positive (crash): {np.sum(window_labels)}, Negative: {len(window_labels) - np.sum(window_labels)}")

    return windows, window_labels


def load_uah_driveset(data_dir: Path) -> Tuple[np.ndarray, np.ndarray]:
    """
    Load UAH-DriveSet as negative samples (normal/aggressive/drowsy driving).

    UAH-DriveSet structure: folders per trip, each with multiple CSV files.
    We need to extract IMU data and label all as 0 (non-crash).
    """
    print(f"Loading UAH-DriveSet from {data_dir}...")

    all_windows = []
    all_labels = []

    # UAH has trip folders with sensor data
    for trip_dir in data_dir.iterdir():
        if not trip_dir.is_dir():
            continue

        # Look for IMU data files
        imu_files = list(trip_dir.glob("*imu*.csv")) + list(trip_dir.glob("*accel*.csv"))
        for imu_file in imu_files[:1]:  # First IMU file per trip
            try:
                df = pd.read_csv(imu_file)

                # Standardize columns (UAH may have different names)
                # Map common UAH column names
                col_map = {}
                for std_col in ['acc_x', 'acc_y', 'acc_z', 'gyro_x', 'gyro_y', 'gyro_z']:
                    matches = [c for c in df.columns if std_col in c.lower()]
                    if matches:
                        col_map[matches[0]] = std_col

                if len(col_map) >= 6:
                    df = df.rename(columns=col_map)
                    df = df[['acc_x', 'acc_y', 'acc_z', 'gyro_x', 'gyro_y', 'gyro_z']]

                    # Compute magnitudes
                    df['acc_mag'] = np.sqrt(df['acc_x']**2 + df['acc_y']**2 + df['acc_z']**2)
                    df['gyro_mag'] = np.sqrt(df['gyro_x']**2 + df['gyro_y']**2 + df['gyro_z']**2)

                    data = df.values
                    labels = np.zeros(len(data))  # All negative

                    # Create windows
                    for i in range(0, len(data) - CONFIG.WINDOW_SIZE, CONFIG.WINDOW_STRIDE):
                        window = data[i:i + CONFIG.WINDOW_SIZE]
                        all_windows.append(window)
                        all_labels.append(0)

            except Exception as e:
                print(f"  Warning: Could not load {imu_file}: {e}")

    windows = np.array(all_windows)
    labels = np.array(all_labels)
    print(f"UAH-DriveSet: {len(windows)} negative windows")

    return windows, labels


def balance_and_split(
    windows: np.ndarray,
    labels: np.ndarray,
    test_size: float = 0.15,
    val_size: float = 0.15,
) -> Dict[str, np.ndarray]:
    """Split data into train/val/test with stratification."""
    # First split: train+val vs test
    X_temp, X_test, y_temp, y_test = train_test_split(
        windows, labels, test_size=test_size, stratify=labels, random_state=CONFIG.RANDOM_STATE
    )

    # Second split: train vs val
    val_ratio = val_size / (1 - test_size)
    X_train, X_val, y_train, y_val = train_test_split(
        X_temp, y_temp, test_size=val_ratio, stratify=y_temp, random_state=CONFIG.RANDOM_STATE
    )

    print(f"Train: {len(X_train)} ({np.sum(y_train)} pos)")
    print(f"Val:   {len(X_val)} ({np.sum(y_val)} pos)")
    print(f"Test:  {len(X_test)} ({np.sum(y_test)} pos)")

    return {
        'X_train': X_train, 'y_train': y_train,
        'X_val': X_val, 'y_val': y_val,
        'X_test': X_test, 'y_test': y_test,
    }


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

    # 1. Load crash dataset (positive samples)
    crash_data_path = CONFIG.DATA_DIR / "imu_accident" / "crash_data.csv"
    if crash_data_path.exists():
        crash_windows, crash_labels = load_and_preprocess_imu_data(crash_data_path)
    else:
        print(f"Crash data not found at {crash_data_path}")
        print("Expected: Kaggle IMU Accident dataset")
        return

    # 2. Load UAH-DriveSet (negative samples)
    uah_path = CONFIG.DATA_DIR / "uah_driveset"
    if uah_path.exists():
        uah_windows, uah_labels = load_uah_driveset(uah_path)
        # Combine
        all_windows = np.concatenate([crash_windows, uah_windows])
        all_labels = np.concatenate([crash_labels, uah_labels])
    else:
        print(f"UAH-DriveSet not found at {uah_path}, using crash data only")
        all_windows, all_labels = crash_windows, crash_labels

    # 3. Split
    splits = balance_and_split(all_windows, all_labels)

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

    # 7. Export models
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