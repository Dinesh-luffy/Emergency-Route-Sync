# Colab-Compatible Training Script for Model #1 (Crash Detector)
# This script is designed to be run directly in Google Colab.
# It downloads the Kaggle Smartphone IMU Road Accident Detection Dataset,
# preprocesses the time-series sensor data, extracts windowed features,
# and trains both a Random Forest and a PyTorch 1D-CNN model.

import os
import zipfile
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, confusion_matrix, roc_curve, auc
import joblib

# PyTorch imports for the 1D-CNN
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import TensorDataset, DataLoader

# =====================================================================
# 1. SETUP & DATASET DOWNLOAD (Run in Colab)
# =====================================================================
"""
To run this in Google Colab:
1. Go to your Kaggle Account Settings.
2. Click "Create New API Token" to download `kaggle.json`.
3. In Colab, run:
   from google.colab import files
   files.upload()  # Upload your kaggle.json
4. Run:
   !mkdir -p ~/.kaggle
   !cp kaggle.json ~/.kaggle/
   !chmod 600 ~/.kaggle/kaggle.json
5. Run this Python script to download, preprocess, train, and save the models.
"""

def setup_datasets():
    print("=== Step 1: Setting up datasets ===")
    
    # Create directories
    os.makedirs("data/imu_accident", exist_ok=True)
    os.makedirs("models/saved_model", exist_ok=True)
    
    # Download from Kaggle
    dataset_slug = "drabdulbari/smartphone-imu-road-accident-detection-dataset"
    zip_path = "data/imu_accident/smartphone-imu-road-accident-detection-dataset.zip"
    
    if not os.path.exists(zip_path):
        print(f"Downloading {dataset_slug} from Kaggle...")
        try:
            import kaggle
            kaggle.api.authenticate()
            kaggle.api.dataset_download_files(dataset_slug, path="data/imu_accident", unzip=True)
            print("Download completed successfully!")
        except Exception as e:
            print(f"Error downloading via Kaggle API: {e}")
            print("Please upload the ZIP file manually to 'data/imu_accident/'.")
            return False
    else:
        print("Dataset zip already exists. Extracting if needed...")
        if not os.path.exists("data/imu_accident/accident_data.csv"):
            with zipfile.ZipFile(zip_path, 'r') as zip_ref:
                zip_ref.extractall("data/imu_accident")
            print("Extraction complete.")
            
    return True

# =====================================================================
# 2. PREPROCESSING & FEATURE ENGINEERING
# =====================================================================
def preprocess_and_extract_features(window_size=100, step_size=50):
    """
    Loads the accident dataset, performs windowed segmentation,
    and extracts statistical features.
    
    - window_size: 100 samples (at 50Hz, this is 2 seconds of data)
    - step_size: 50 samples (50% overlap, 1 second step)
    """
    print("\n=== Step 2: Preprocessing Data and Extracting Features ===")
    
    # Find CSV file
    csv_files = [f for f in os.listdir("data/imu_accident") if f.endswith(".csv")]
    if not csv_files:
        raise FileNotFoundError("No CSV data files found in data/imu_accident!")
        
    data_path = os.path.join("data/imu_accident", csv_files[0])
    print(f"Loading data from {data_path}...")
    df = pd.read_csv(data_path)
    
    # Print columns to verify structure
    print("Dataset columns:", list(df.columns))
    print(f"Total rows in raw dataset: {len(df)}")
    
    # Handle column naming variations (mapping common Kaggle dataset naming to standard variables)
    # Target columns: acc_x, acc_y, acc_z, gyro_x, gyro_y, gyro_z, speed, label
    column_mapping = {
        'Acc_X': 'acc_x', 'Acc_Y': 'acc_y', 'Acc_Z': 'acc_z',
        'Gyro_X': 'gyro_x', 'Gyro_Y': 'gyro_y', 'Gyro_Z': 'gyro_z',
        'Accelerometer_X': 'acc_x', 'Accelerometer_Y': 'acc_y', 'Accelerometer_Z': 'acc_z',
        'Gyroscope_X': 'gyro_x', 'Gyroscope_Y': 'gyro_y', 'Gyroscope_Z': 'gyro_z',
        'Speed_kmh': 'speed', 'Speed': 'speed', 'Crash_Label': 'label', 'Label': 'label', 'Crash': 'label',
        'accX': 'acc_x', 'accY': 'acc_y', 'accZ': 'acc_z',
        'gyroX': 'gyro_x', 'gyroY': 'gyro_y', 'gyroZ': 'gyro_z'
    }
    df = df.rename(columns={k: v for k, v in column_mapping.items() if k in df.columns})
    
    # Ensure required columns are present
    required = ['acc_x', 'acc_y', 'acc_z', 'gyro_x', 'gyro_y', 'gyro_z', 'label']
    for col in required:
        if col not in df.columns:
            # Fallback if names are slightly different (e.g. lowercase/uppercase, containing/missing underscores)
            target_norm = col.lower().replace('_', '')
            matching = [c for c in df.columns if target_norm in c.lower().replace('_', '')]
            if matching:
                df = df.rename(columns={matching[0]: col})
            else:
                raise ValueError(f"Required column '{col}' is missing and couldn't be resolved! "
                                 f"Available columns: {list(df.columns)}")


    # Drop NaNs
    df = df.dropna(subset=required)
    
    # Calculate vector magnitudes
    df['acc_mag'] = np.sqrt(df['acc_x']**2 + df['acc_y']**2 + df['acc_z']**2)
    df['gyro_mag'] = np.sqrt(df['gyro_x']**2 + df['gyro_y']**2 + df['gyro_z']**2)
    
    # Segmentation using sliding windows
    print(f"Segmenting time-series into windows (size={window_size}, overlap={window_size - step_size})...")
    
    X_features = []
    X_raw_sequences = [] # For CNN
    y_labels = []
    
    # We iterate over the dataset to create windows.
    # Note: If the label changes within a window, we label the window as 1 (accident) 
    # if at least 20% of its samples are labeled as 1.
    for i in range(0, len(df) - window_size, step_size):
        window = df.iloc[i : i + window_size]
        
        # Determine window label
        label_ratio = window['label'].mean()
        win_label = 1 if label_ratio >= 0.2 else 0
        
        # 1. Raw sequences for the CNN: shape (channels, seq_len)
        # Columns: acc_x, acc_y, acc_z, gyro_x, gyro_y, gyro_z, acc_mag, gyro_mag (8 channels)
        raw_seq = window[['acc_x', 'acc_y', 'acc_z', 'gyro_x', 'gyro_y', 'gyro_z', 'acc_mag', 'gyro_mag']].values.T
        X_raw_sequences.append(raw_seq)
        
        # 2. Hand-crafted statistical features for Random Forest
        feats = []
        for col in ['acc_x', 'acc_y', 'acc_z', 'gyro_x', 'gyro_y', 'gyro_z', 'acc_mag', 'gyro_mag']:
            series = window[col].values
            feats.extend([
                np.mean(series),
                np.std(series),
                np.min(series),
                np.max(series),
                np.max(series) - np.min(series), # Peak-to-peak
                np.sqrt(np.mean(series**2)), # RMS
                # Simple estimate of signal energy
                np.sum(series**2) / len(series)
            ])
        X_features.append(feats)
        y_labels.append(win_label)
        
    X_features = np.array(X_features)
    X_raw_sequences = np.array(X_raw_sequences)
    y_labels = np.array(y_labels)
    
    print(f"Extraction complete. Formed {len(y_labels)} windows.")
    print(f"Class distribution: {np.bincount(y_labels)}")
    
    return X_features, X_raw_sequences, y_labels

# =====================================================================
# 3. RANDOM FOREST TRAINING & EXPORT
# =====================================================================
def train_random_forest(X, y):
    print("\n=== Step 3: Training Random Forest Classifier ===")
    
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)
    
    # Scale features
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)
    
    # Train
    rf = RandomForestClassifier(n_estimators=100, random_state=42, n_jobs=-1, class_weight='balanced')
    rf.fit(X_train_scaled, y_train)
    
    # Evaluate
    y_pred = rf.predict(X_test_scaled)
    print("\nRandom Forest Classification Report:")
    print(classification_report(y_test, y_pred, target_names=["Normal", "Crash"]))
    
    cm = confusion_matrix(y_test, y_pred)
    print("Confusion Matrix:")
    print(cm)
    
    # Save Model & Scaler
    model_save_path = "models/saved_model/crash_detector_rf.joblib"
    scaler_save_path = "models/saved_model/crash_detector_scaler.joblib"
    joblib.dump(rf, model_save_path)
    joblib.dump(scaler, scaler_save_path)
    print(f"RF Model saved to {model_save_path}")
    print(f"Scaler saved to {scaler_save_path}")
    
    # Plot and save Confusion Matrix
    plt.figure(figsize=(6, 5))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', xticklabels=['Normal', 'Crash'], yticklabels=['Normal', 'Crash'])
    plt.title('Random Forest - Confusion Matrix')
    plt.ylabel('Actual')
    plt.xlabel('Predicted')
    plt.savefig('rf_confusion_matrix.png')
    plt.close()
    
    return rf, scaler

# =====================================================================
# 4. 1D-CNN (PYTORCH) TRAINING & ONNX EXPORT
# =====================================================================
class CrashCNN1D(nn.Module):
    def __init__(self, in_channels=8, seq_len=100):
        super(CrashCNN1D, self).__init__()
        self.conv = nn.Sequential(
            nn.Conv1d(in_channels, 32, kernel_size=5, padding=2),
            nn.BatchNorm1d(32),
            nn.ReLU(),
            nn.MaxPool1d(2), # seq_len -> 50
            
            nn.Conv1d(32, 64, kernel_size=5, padding=2),
            nn.BatchNorm1d(64),
            nn.ReLU(),
            nn.MaxPool1d(2), # seq_len -> 25
            
            nn.Conv1d(64, 128, kernel_size=3, padding=1),
            nn.BatchNorm1d(128),
            nn.ReLU(),
            nn.AdaptiveAvgPool1d(1) # seq_len -> 1
        )
        self.fc = nn.Sequential(
            nn.Linear(128, 64),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(64, 1),
            nn.Sigmoid()
        )
        
    def forward(self, x):
        features = self.conv(x)
        features = features.squeeze(-1) # (batch, 128)
        out = self.fc(features)
        return out

def train_cnn(X, y, epochs=15, batch_size=64):
    print("\n=== Step 4: Training 1D-CNN (PyTorch) ===")
    
    # Set device
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")
    
    # Train/Test Split
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)
    
    # Convert to PyTorch Tensors
    X_train_t = torch.tensor(X_train, dtype=torch.float32)
    y_train_t = torch.tensor(y_train, dtype=torch.float32).unsqueeze(1)
    X_test_t = torch.tensor(X_test, dtype=torch.float32)
    y_test_t = torch.tensor(y_test, dtype=torch.float32).unsqueeze(1)
    
    # DataLoader
    train_dataset = TensorDataset(X_train_t, y_train_t)
    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
    
    test_dataset = TensorDataset(X_test_t, y_test_t)
    test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False)
    
    # Model
    model = CrashCNN1D(in_channels=X.shape[1], seq_len=X.shape[2]).to(device)
    criterion = nn.BCELoss()
    optimizer = optim.Adam(model.parameters(), lr=0.001, weight_decay=1e-4)
    
    # Training Loop
    for epoch in range(epochs):
        model.train()
        running_loss = 0.0
        for batch_x, batch_y in train_loader:
            batch_x, batch_y = batch_x.to(device), batch_y.to(device)
            
            optimizer.zero_grad()
            outputs = model(batch_x)
            loss = criterion(outputs, batch_y)
            loss.backward()
            optimizer.step()
            
            running_loss += loss.item() * batch_x.size(0)
            
        epoch_loss = running_loss / len(train_loader.dataset)
        
        # Test evaluation
        model.eval()
        test_loss = 0.0
        correct = 0
        total = 0
        with torch.no_grad():
            for batch_x, batch_y in test_loader:
                batch_x, batch_y = batch_x.to(device), batch_y.to(device)
                outputs = model(batch_x)
                loss = criterion(outputs, batch_y)
                test_loss += loss.item() * batch_x.size(0)
                
                preds = (outputs >= 0.5).float()
                correct += (preds == batch_y).sum().item()
                total += batch_y.size(0)
                
        val_loss = test_loss / len(test_loader.dataset)
        val_acc = correct / total
        
        print(f"Epoch {epoch+1}/{epochs} - Loss: {epoch_loss:.4f} - Val Loss: {val_loss:.4f} - Val Acc: {val_acc:.4f}")
        
    # Final Evaluation
    model.eval()
    all_preds = []
    all_targets = []
    with torch.no_grad():
        for batch_x, batch_y in test_loader:
            batch_x = batch_x.to(device)
            outputs = model(batch_x)
            all_preds.extend(outputs.cpu().numpy())
            all_targets.extend(batch_y.numpy())
            
    all_preds = np.array(all_preds)
    all_targets = np.array(all_targets)
    preds_binary = (all_preds >= 0.5).astype(int)
    
    print("\nCNN Classification Report:")
    print(classification_report(all_targets, preds_binary, target_names=["Normal", "Crash"]))
    
    cm = confusion_matrix(all_targets, preds_binary)
    print("CNN Confusion Matrix:")
    print(cm)
    
    # Save Model Weights
    torch_save_path = "models/saved_model/crash_detector_cnn.pth"
    torch.save(model.state_dict(), torch_save_path)
    print(f"PyTorch model weights saved to {torch_save_path}")
    
    # Export to ONNX
    onnx_save_path = "models/saved_model/crash_detector_cnn.onnx"
    print(f"Exporting model to ONNX format at {onnx_save_path}...")
    dummy_input = torch.randn(1, X.shape[1], X.shape[2]).to(device)
    
    torch.onnx.export(
        model, 
        dummy_input, 
        onnx_save_path, 
        export_params=True, 
        opset_version=11, 
        do_constant_folding=True, 
        input_names=['input'], 
        output_names=['output'],
        dynamic_axes={'input': {0: 'batch_size'}, 'output': {0: 'batch_size'}}
    )
    print("ONNX export completed successfully!")
    
    # Plot ROC Curve
    fpr, tpr, _ = roc_curve(all_targets, all_preds)
    roc_auc = auc(fpr, tpr)
    
    plt.figure(figsize=(6, 5))
    plt.plot(fpr, tpr, color='darkorange', lw=2, label=f'ROC curve (area = {roc_auc:.3f})')
    plt.plot([0, 1], [0, 1], color='navy', lw=2, linestyle='--')
    plt.xlim([0.0, 1.0])
    plt.ylim([0.0, 1.05])
    plt.xlabel('False Positive Rate')
    plt.ylabel('True Positive Rate')
    plt.title('Receiver Operating Characteristic - CNN')
    plt.legend(loc="lower right")
    plt.savefig('cnn_roc_curve.png')
    plt.close()
    
    return model

# =====================================================================
# MAIN EXECUTION ROUTINE
# =====================================================================
if __name__ == "__main__":
    # Ensure setup is done
    if setup_datasets():
        try:
            # Segment and extract features
            X_stats, X_raw, y = preprocess_and_extract_features(window_size=100, step_size=50)
            
            # Train Random Forest (uses engineered stats features)
            rf_model, scaler = train_random_forest(X_stats, y)
            
            # Train 1D-CNN (uses raw time series segments)
            cnn_model = train_cnn(X_raw, y, epochs=15)
            
            print("\n=== Training Process Completed Successfully! ===")
            print("To integrate these models with the project dashboard:")
            print("1. Download 'models/saved_model/crash_detector_rf.joblib'")
            print("2. Download 'models/saved_model/crash_detector_scaler.joblib'")
            print("3. Download 'models/saved_model/crash_detector_cnn.onnx'")
            print("4. Put them inside the 'models/crash_detector/saved_model/' directory in your local project workspace.")
            
        except Exception as e:
            print(f"\nError occurred during data preparation or model training: {e}")
            import traceback
            traceback.print_exc()
    else:
        print("\nDataset setup failed. Please check Kaggle credentials or upload data manually.")
