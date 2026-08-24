"""
UAH-DriveSet Preprocessor for Emergency Route Sync

Converts raw UAH-DriveSet (RAW_ACCELEROMETERS.txt + RAW_GPS.txt)
into unified CSV format compatible with crash_detector train.py

Expected output columns:
acc_x, acc_y, acc_z, gyro_x, gyro_y, gyro_z, speed_kmh, lat, lon, heading_deg, label

Note: UAH has accelerometer (Gs) but NO gyroscope data.
We'll synthesize gyro from GPS heading changes + accelerometer roll/pitch/yaw.
"""

import os
import numpy as np
import pandas as pd
from pathlib import Path
from typing import List, Tuple, Optional
from tqdm import tqdm
import warnings
warnings.filterwarnings('ignore')

# ============================================================================
# CONFIGURATION
# ============================================================================
class Config:
    # Input: UAH-DriveSet root folder
    UAH_ROOT = Path("d:/Emergency route sync/UAH-DRIVESET-v1")

    # Output: processed data for crash detector
    OUTPUT_DIR = Path("d:/Emergency route sync/data/processed/uah_driveset")
    OUTPUT_CSV = OUTPUT_DIR / "uah_processed.csv"

    # Sampling
    TARGET_HZ = 10  # GPS is ~1Hz, Accel is ~10Hz -> resample to 10Hz
    WINDOW_SIZE = 100  # 2 seconds @ 50Hz (but we have 10Hz -> 20 samples)
    WINDOW_STRIDE = 10

    # Label mapping from folder names
    BEHAVIOR_LABELS = {
        'NORMAL': 0,
        'AGGRESSIVE': 0,  # Not crashes, just aggressive driving
        'DROWSY': 0,
    }

    # Accelerometer columns (from reader tool)
    ACCEL_COLS = [
        'timestamp', 'activation', 'acc_x', 'acc_y', 'acc_z',
        'acc_x_kf', 'acc_y_kf', 'acc_z_kf', 'roll', 'pitch', 'yaw'
    ]

    # GPS columns (from reader tool)
    GPS_COLS = [
        'timestamp', 'speed_kmh', 'lat', 'lon', 'altitude',
        'vert_acc', 'horiz_acc', 'heading_deg', 'heading_diff',
        'pos_state', 'lanex_dist_state', 'lanex_hist_state'
    ]


CONFIG = Config()


# ============================================================================
# DATA LOADING
# ============================================================================
def load_trip_folder(trip_path: Path) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Load RAW_ACCELEROMETERS.txt and RAW_GPS.txt from a trip folder."""

    accel_file = trip_path / "RAW_ACCELEROMETERS.txt"
    gps_file = trip_path / "RAW_GPS.txt"

    if not accel_file.exists() or not gps_file.exists():
        return None, None

    # Load with space delimiter
    accel_df = pd.read_csv(accel_file, sep=r'\s+', header=None, names=CONFIG.ACCEL_COLS)
    gps_df = pd.read_csv(gps_file, sep=r'\s+', header=None, names=CONFIG.GPS_COLS)

    return accel_df, gps_df


def parse_trip_name(trip_folder_name: str) -> dict:
    """Parse trip folder name: Date-Distance-Driver-Behavior-Road"""
    # Example: 20151110175712-16km-D1-NORMAL1-SECONDARY
    parts = trip_folder_name.split('-')
    if len(parts) < 5:
        return {}

    return {
        'date': parts[0],
        'distance_km': parts[1].replace('km', ''),
        'driver': parts[2],
        'behavior': parts[3],
        'road': parts[4],
    }


# ============================================================================
# DATA MERGING & RESAMPLING
# ============================================================================
def merge_accel_gps(accel_df: pd.DataFrame, gps_df: pd.DataFrame) -> pd.DataFrame:
    """
    Merge accelerometer (10Hz) and GPS (1Hz) data by timestamp.
    Resample to uniform 10Hz using interpolation.
    """
    # Ensure timestamps are sorted
    accel_df = accel_df.sort_values('timestamp').reset_index(drop=True)
    gps_df = gps_df.sort_values('timestamp').reset_index(drop=True)

    # Create unified timeline at 10Hz (0.1s intervals)
    t_min = max(accel_df['timestamp'].min(), gps_df['timestamp'].min())
    t_max = min(accel_df['timestamp'].max(), gps_df['timestamp'].max())

    if t_max - t_min < 10:  # Less than 10 seconds of overlap
        return pd.DataFrame()

    # Uniform 10Hz timeline
    uniform_t = np.arange(t_min, t_max, 0.1)

    # Interpolate accelerometer data (already ~10Hz, but ensure uniform)
    accel_interp = pd.DataFrame({'timestamp': uniform_t})
    for col in ['acc_x', 'acc_y', 'acc_z', 'roll', 'pitch', 'yaw']:
        accel_interp[col] = np.interp(uniform_t, accel_df['timestamp'], accel_df[col])

    # Interpolate GPS data (1Hz -> 10Hz)
    gps_interp = pd.DataFrame({'timestamp': uniform_t})
    for col in ['speed_kmh', 'lat', 'lon', 'heading_deg']:
        gps_interp[col] = np.interp(uniform_t, gps_df['timestamp'], gps_df[col])

    # Merge
    merged = pd.merge(accel_interp, gps_interp, on='timestamp')

    # Convert acceleration from Gs to m/s^2 (1G = 9.81 m/s^2)
    for col in ['acc_x', 'acc_y', 'acc_z']:
        merged[col] = merged[col] * 9.81

    return merged


# ============================================================================
# GYROSCOPE SYNTHESIS (UAH has no gyro - derive from available data)
# ============================================================================
def synthesize_gyroscope(df: pd.DataFrame) -> pd.DataFrame:
    """
    Synthesize gyroscope data (gyro_x, gyro_y, gyro_z in rad/s) from:
    1. GPS heading rate of change (yaw rate)
    2. Accelerometer roll/pitch rate of change
    3. Vehicle dynamics model
    """
    dt = 0.1  # 10Hz

    # Gyro Z (yaw rate) from GPS heading change
    heading_rad = np.deg2rad(df['heading_deg'].values)
    # Unwrap to handle 360->0 transitions
    heading_unwrapped = np.unwrap(heading_rad)
    gyro_z = np.gradient(heading_unwrapped) / dt  # rad/s

    # Gyro X (roll rate) from accelerometer roll
    roll_rad = np.deg2rad(df['roll'].values)
    gyro_x = np.gradient(roll_rad) / dt

    # Gyro Y (pitch rate) from accelerometer pitch
    pitch_rad = np.deg2rad(df['pitch'].values)
    gyro_y = np.gradient(pitch_rad) / dt

    # Add to dataframe
    df = df.copy()
    df['gyro_x'] = gyro_x
    df['gyro_y'] = gyro_y
    df['gyro_z'] = gyro_z

    # Smooth the synthetic gyro (reduce noise from differentiation)
    from scipy.ndimage import gaussian_filter1d
    for col in ['gyro_x', 'gyro_y', 'gyro_z']:
        df[col] = gaussian_filter1d(df[col], sigma=1.0)

    return df


# ============================================================================
# WINDOW CREATION
# ============================================================================
def create_windows(df: pd.DataFrame, label: int, window_size: int = 20, stride: int = 10) -> List[np.ndarray]:
    """
    Create sliding windows from merged data.

    For crash detector: expects (window_size, 8) = [acc_x, acc_y, acc_z, gyro_x, gyro_y, gyro_z, acc_mag, gyro_mag]
    But we have 10Hz data -> window_size=20 for 2 seconds

    We'll upsample to 50Hz later in training script, or adjust window size here.
    """
    windows = []
    labels = []

    # Required columns
    required = ['acc_x', 'acc_y', 'acc_z', 'gyro_x', 'gyro_y', 'gyro_z']
    for col in required:
        if col not in df.columns:
            raise ValueError(f"Missing column: {col}")

    # Compute magnitudes
    df = df.copy()
    df['acc_mag'] = np.sqrt(df['acc_x']**2 + df['acc_y']**2 + df['acc_z']**2)
    df['gyro_mag'] = np.sqrt(df['gyro_x']**2 + df['gyro_y']**2 + df['gyro_z']**2)

    data = df[required + ['acc_mag', 'gyro_mag']].values

    for i in range(0, len(data) - window_size, stride):
        window = data[i:i + window_size]
        windows.append(window)
        labels.append(label)

    return windows, labels


# ============================================================================
# MAIN PROCESSING PIPELINE
# ============================================================================
def process_uah_driveset():
    """Process entire UAH-DriveSet and save as unified CSV."""

    CONFIG.OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    all_windows = []
    all_labels = []
    all_metadata = []  # For debugging/traceability

    driver_folders = sorted([d for d in CONFIG.UAH_ROOT.iterdir()
                            if d.is_dir() and d.name.startswith('D')])

    print(f"Found {len(driver_folders)} driver folders")

    for driver_folder in driver_folders:
        print(f"\nProcessing {driver_folder.name}...")

        trip_folders = sorted([d for d in driver_folder.iterdir() if d.is_dir()])

        for trip_folder in tqdm(trip_folders, desc=f"  {driver_folder.name}"):
            # Parse behavior from folder name
            trip_info = parse_trip_name(trip_folder.name)
            behavior = trip_info.get('behavior', '').upper()

            # Map behavior to label (all normal driving = 0)
            label = 0  # UAH has no crashes - all normal/aggressive/drowsy = non-crash

            # Load data
            accel_df, gps_df = load_trip_folder(trip_folder)
            if accel_df is None or gps_df is None:
                continue

            # Merge & resample
            merged = merge_accel_gps(accel_df, gps_df)
            if len(merged) < 50:  # Too short
                continue

            # Synthesize gyroscope
            merged = synthesize_gyroscope(merged)

            # Create windows (20 samples @ 10Hz = 2 seconds)
            windows, labels = create_windows(merged, label, window_size=20, stride=10)

            all_windows.extend(windows)
            all_labels.extend(labels)
            all_metadata.extend([{
                'driver': trip_info.get('driver'),
                'behavior': trip_info.get('behavior'),
                'road': trip_info.get('road'),
                'trip': trip_folder.name,
            }] * len(windows))

    print(f"\nTotal windows created: {len(all_windows)}")
    print(f"Labels distribution: {np.bincount(all_labels)}")

    # Save as unified CSV (flat format for training script)
    # Flatten windows: each row = one timestep with window_id
    print("Saving processed data...")

    rows = []
    for win_idx, (window, label) in enumerate(zip(all_windows, all_labels)):
        meta = all_metadata[win_idx]
        for t, step in enumerate(window):
            rows.append({
                'window_id': win_idx,
                'timestep': t,
                'acc_x': step[0],
                'acc_y': step[1],
                'acc_z': step[2],
                'gyro_x': step[3],
                'gyro_y': step[4],
                'gyro_z': step[5],
                'acc_mag': step[6],
                'gyro_mag': step[7],
                'label': label,
                'driver': meta['driver'],
                'behavior': meta['behavior'],
                'road': meta['road'],
                'trip': meta['trip'],
            })

    df_out = pd.DataFrame(rows)
    df_out.to_csv(CONFIG.OUTPUT_CSV, index=False)
    print(f"Saved to: {CONFIG.OUTPUT_CSV}")
    print(f"Shape: {df_out.shape}")
    print(f"Unique windows: {df_out['window_id'].nunique()}")

    # Also save window-level summary
    window_summary = df_out.groupby('window_id').agg({
        'label': 'first',
        'driver': 'first',
        'behavior': 'first',
        'road': 'first',
        'trip': 'first',
    }).reset_index()
    window_summary.to_csv(CONFIG.OUTPUT_DIR / "window_summary.csv", index=False)

    return df_out


# ============================================================================
# ALTERNATIVE: DIRECT CSV FOR TRAINING SCRIPT
# ============================================================================
def create_training_csv():
    """
    Create the exact CSV format expected by crash_detector train.py:
    acc_x, acc_y, acc_z, gyro_x, gyro_y, gyro_z, speed, gps_lat, gps_lon, label
    """
    # Load processed data
    processed_file = CONFIG.OUTPUT_CSV
    if not processed_file.exists():
        print("Run process_uah_driveset() first")
        return

    df = pd.read_csv(processed_file)

    # For training script, we need speed, lat, lon from GPS
    # But our processed data has them per-window... need to merge back
    # Actually, let's create a trip-level CSV instead

    print("Creating trip-level CSVs for training...")
    trip_output_dir = CONFIG.OUTPUT_DIR / "trip_csvs"
    trip_output_dir.mkdir(exist_ok=True)

    # Re-process to get trip-level data with GPS
    for driver_folder in sorted(CONFIG.UAH_ROOT.glob('D*')):
        for trip_folder in sorted(driver_folder.glob('*')):
            if not trip_folder.is_dir():
                continue

            accel_df, gps_df = load_trip_folder(trip_folder)
            if accel_df is None:
                continue

            trip_info = parse_trip_name(trip_folder.name)
            merged = merge_accel_gps(accel_df, gps_df)
            if len(merged) < 50:
                continue

            merged = synthesize_gyroscope(merged)

            # Create training-format CSV
            out_df = pd.DataFrame({
                'acc_x': merged['acc_x'],
                'acc_y': merged['acc_y'],
                'acc_z': merged['acc_z'],
                'gyro_x': merged['gyro_x'],
                'gyro_y': merged['gyro_y'],
                'gyro_z': merged['gyro_z'],
                'speed': merged['speed_kmh'] / 3.6,  # km/h -> m/s
                'gps_lat': merged['lat'],
                'gps_lon': merged['lon'],
                'label': 0,  # All normal driving
            })

            out_file = trip_output_dir / f"{trip_folder.name}.csv"
            out_df.to_csv(out_file, index=False)
            print(f"  Saved: {out_file.name} ({len(out_df)} samples)")

    print(f"\nAll trip CSVs in: {trip_output_dir}")
    print("Use these with crash_detector train.py by pointing DATA_DIR to this folder")


# ============================================================================
# QUICK TEST
# ============================================================================
def quick_test():
    """Test on one trip folder."""
    test_trip = CONFIG.UAH_ROOT / "D1" / "20151110175712-16km-D1-NORMAL1-SECONDARY"

    accel_df, gps_df = load_trip_folder(test_trip)
    print(f"Accel shape: {accel_df.shape}, GPS shape: {gps_df.shape}")
    print(f"Accel time range: {accel_df['timestamp'].min():.1f} - {accel_df['timestamp'].max():.1f}")
    print(f"GPS time range: {gps_df['timestamp'].min():.1f} - {gps_df['timestamp'].max():.1f}")

    merged = merge_accel_gps(accel_df, gps_df)
    print(f"Merged shape: {merged.shape}")
    print(f"Columns: {merged.columns.tolist()}")

    merged = synthesize_gyroscope(merged)
    print(f"Gyro stats:")
    print(f"  gyro_x: {merged['gyro_x'].min():.3f} to {merged['gyro_x'].max():.3f} rad/s")
    print(f"  gyro_y: {merged['gyro_y'].min():.3f} to {merged['gyro_y'].max():.3f} rad/s")
    print(f"  gyro_z: {merged['gyro_z'].min():.3f} to {merged['gyro_z'].max():.3f} rad/s")

    windows, labels = create_windows(merged, 0)
    print(f"Windows: {len(windows)}, shape per window: {windows[0].shape if windows else 'N/A'}")


if __name__ == "__main__":
    import sys

    if len(sys.argv) > 1 and sys.argv[1] == "test":
        quick_test()
    elif len(sys.argv) > 1 and sys.argv[1] == "trip_csvs":
        create_training_csv()
    else:
        process_uah_driveset()