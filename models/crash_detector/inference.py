import os
import numpy as np
import joblib

# Try importing onnxruntime for the deep learning model.
# If not installed locally, we will log a warning and fall back to Random Forest.
try:
    import onnxruntime as ort
    HAS_ONNXRUNTIME = True
except ImportError:
    HAS_ONNXRUNTIME = False

class CrashDetector:
    def __init__(self, saved_model_dir=None):
        """
        Inference wrapper for the Crash Detector models (Random Forest and 1D-CNN).
        Loads the trained models and prepares them for real-time predictions on streaming windows.
        
        - saved_model_dir: Path to the directory containing the model files. 
                           Defaults to the relative 'saved_model' directory.
        """
        if saved_model_dir is None:
            # Default to the same folder as this script, inside 'saved_model'
            saved_model_dir = os.path.join(os.path.dirname(__file__), "saved_model")
            
        self.saved_model_dir = saved_model_dir
        
        # Paths to model artifacts
        self.rf_path = os.path.join(saved_model_dir, "crash_detector_rf.joblib")
        self.scaler_path = os.path.join(saved_model_dir, "crash_detector_scaler.joblib")
        self.onnx_path = os.path.join(saved_model_dir, "crash_detector_cnn.onnx")
        
        # Initialize placeholders
        self.rf_model = None
        self.scaler = None
        self.cnn_session = None
        
        self.load_models()

    def load_models(self):
        """Loads the Random Forest and ONNX CNN models from the saved_model directory."""
        print(f"Loading crash detector models from: {self.saved_model_dir}")
        
        # 1. Load Random Forest and Scaler
        if os.path.exists(self.rf_path) and os.path.exists(self.scaler_path):
            try:
                self.rf_model = joblib.load(self.rf_path)
                self.scaler = joblib.load(self.scaler_path)
                print("[OK] Random Forest model and Scaler loaded successfully.")
            except Exception as e:
                print(f"[ERR] Failed to load Random Forest model/scaler: {e}")
        else:
            print(f"[WARN] Random Forest files not found at {self.rf_path} or {self.scaler_path}")

        # 2. Load ONNX CNN Session
        if HAS_ONNXRUNTIME:
            if os.path.exists(self.onnx_path):
                try:
                    # Note: If external data file (.onnx.data) exists, onnxruntime will automatically
                    # find it as long as it's in the same directory as the .onnx file.
                    self.cnn_session = ort.InferenceSession(self.onnx_path)
                    print("[OK] Deep Learning 1D-CNN (ONNX) loaded successfully.")
                except Exception as e:
                    print(f"[ERR] Failed to load ONNX model session: {e}")
            else:
                print(f"[WARN] ONNX model not found at {self.onnx_path}")
        else:
            print("[WARN] onnxruntime is not installed. Deep learning CNN model will not be available. "
                  "Please install it using 'pip install onnxruntime' to enable it.")

    def extract_features_from_window(self, window_data):
        """
        Extracts hand-crafted statistical features from a raw window of data.
        Matches the feature extraction method used in train_colab.py.
        
        - window_data: numpy array of shape (window_size, 8)
          Columns: [acc_x, acc_y, acc_z, gyro_x, gyro_y, gyro_z, acc_mag, gyro_mag]
        """
        features = []
        # Columns correspond to: acc_x, acc_y, acc_z, gyro_x, gyro_y, gyro_z, acc_mag, gyro_mag
        for col_idx in range(8):
            series = window_data[:, col_idx]
            features.extend([
                np.mean(series),
                np.std(series),
                np.min(series),
                np.max(series),
                np.max(series) - np.min(series),  # Peak-to-peak
                np.sqrt(np.mean(series**2)),      # RMS
                np.sum(series**2) / len(series)   # Energy
            ])
        return np.array(features).reshape(1, -1)

    def predict_rf(self, window_data):
        """
        Predicts crash status using the Random Forest classifier.
        
        - window_data: numpy array of shape (window_size, 8)
        Returns: Tuple (prediction_binary, confidence_probability)
        """
        if self.rf_model is None or self.scaler is None:
            raise ValueError("Random Forest model or Scaler is not loaded! Check file paths.")
            
        # Extract features and scale them
        feats = self.extract_features_from_window(window_data)
        feats_scaled = self.scaler.transform(feats)
        
        # Predict
        pred = int(self.rf_model.predict(feats_scaled)[0])
        prob = float(self.rf_model.predict_proba(feats_scaled)[0][1])
        
        return pred, prob

    def predict_cnn(self, window_data):
        """
        Predicts crash status using the 1D-CNN (ONNX) deep learning model.
        
        - window_data: numpy array of shape (window_size, 8)
        Returns: Tuple (prediction_binary, confidence_probability)
        """
        if self.cnn_session is None:
            raise ValueError("ONNX CNN model is not loaded! Make sure the file exists and onnxruntime is installed.")
            
        # Prepare input: CNN expects shape (batch_size, channels, sequence_length)
        # Here: batch_size=1, channels=8, sequence_length=window_size (100)
        # Transpose raw data to get (8, 100) shape and add batch dimension to get (1, 8, 100)
        cnn_input = window_data.T
        cnn_input = np.expand_dims(cnn_input, axis=0).astype(np.float32)
        
        # Run inference
        inputs = {self.cnn_session.get_inputs()[0].name: cnn_input}
        outputs = self.cnn_session.run(None, inputs)
        prob = float(outputs[0][0][0])
        
        # Threshold at 0.5
        pred = 1 if prob >= 0.5 else 0
        
        return pred, prob

    def predict(self, window_data, use_deep_learning=True):
        """
        Main prediction interface. Detects if a crash occurs in the given 2-second window.
        Uses ONNX CNN by default, falling back to Random Forest if ONNX is unavailable.
        
        - window_data: numpy array of shape (window_size, 8)
          Columns: [acc_x, acc_y, acc_z, gyro_x, gyro_y, gyro_z, acc_mag, gyro_mag]
        - use_deep_learning: If True, uses the 1D-CNN. If False, uses Random Forest.
        
        Returns: Dict containing 'crash_detected' (bool), 'confidence' (float), and 'method' (str)
        """
        # Ensure we have data
        if len(window_data) < 10:
            return {'crash_detected': False, 'confidence': 0.0, 'method': 'none', 'error': 'Insufficient data'}

        # Fallback to Random Forest if CNN isn't loaded or requested
        if use_deep_learning and self.cnn_session is not None:
            try:
                pred, prob = self.predict_cnn(window_data)
                return {
                    'crash_detected': bool(pred),
                    'confidence': prob,
                    'method': '1D-CNN (Deep Learning)'
                }
            except Exception as e:
                print(f"Error during CNN prediction: {e}. Falling back to Random Forest.")
                
        # Run Random Forest
        if self.rf_model is not None:
            pred, prob = self.predict_rf(window_data)
            return {
                'crash_detected': bool(pred),
                'confidence': prob,
                'method': 'Random Forest (Traditional ML)'
            }
            
        raise RuntimeError("No working model loaded to perform prediction.")

# =====================================================================
# SELF-TEST CODE
# =====================================================================
if __name__ == "__main__":
    # Create dummy data representing a 2-second window (100 samples, 8 channels)
    # Channel order: [acc_x, acc_y, acc_z, gyro_x, gyro_y, gyro_z, acc_mag, gyro_mag]
    print("=== Running Crash Detector Self-Test ===")
    
    # 1. Test normal driving signal (small noise around gravity Acc_Z = 9.8)
    normal_window = np.random.normal(0, 0.1, (100, 8))
    normal_window[:, 2] += 9.8 # add gravity on Z axis
    normal_window[:, 6] = np.sqrt(np.sum(normal_window[:, :3]**2, axis=1)) # acc_mag
    normal_window[:, 7] = np.sqrt(np.sum(normal_window[:, 3:6]**2, axis=1)) # gyro_mag
    
    # 2. Test crash signal (high G-forces, sudden rotation spikes)
    crash_window = np.random.normal(0, 0.5, (100, 8))
    crash_window[45:55, :3] += np.random.uniform(30.0, 60.0, (10, 3)) # sudden 3G - 6G impact spike
    crash_window[45:55, 3:6] += np.random.uniform(5.0, 10.0, (10, 3)) # high rotation speed
    crash_window[:, 6] = np.sqrt(np.sum(crash_window[:, :3]**2, axis=1)) # acc_mag
    crash_window[:, 7] = np.sqrt(np.sum(crash_window[:, 3:6]**2, axis=1)) # gyro_mag
    
    try:
        # Load detector (expects model files in 'saved_model' directory relative to this script)
        detector = CrashDetector()
        
        # Test normal window
        res_normal = detector.predict(normal_window, use_deep_learning=True)
        print(f"\n[Test 1 - Normal driving input]:")
        print(f" -> Method used: {res_normal['method']}")
        print(f" -> Crash detected: {res_normal['crash_detected']}")
        print(f" -> Confidence: {res_normal['confidence']:.4f}")
        
        # Test crash window
        res_crash = detector.predict(crash_window, use_deep_learning=True)
        print(f"\n[Test 2 - Simulated Crash input]:")
        print(f" -> Method used: {res_crash['method']}")
        print(f" -> Crash detected: {res_crash['crash_detected']}")
        print(f" -> Confidence: {res_crash['confidence']:.4f}")
        
    except Exception as e:
        print(f"\nError running self-test: {e}")
        print("Please make sure the downloaded files are in the 'models/crash_detector/saved_model/' folder.")
