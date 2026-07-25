# Emergency Route Sync — Updated Implementation Plan (v2)

**Tata InnoVent 2026 · No time constraint · Full quality · Real datasets · Full SUMO**

---

## What Changed From v1

| Aspect | v1 (Previous) | v2 (This Plan) |
|--------|--------------|----------------|
| **Datasets** | Fully synthetic | Real datasets (IMU Accident, UAH-DriveSet, VeReMi, WESAD) + targeted synthetic |
| **Simulation** | "Maybe SUMO, maybe lightweight Python sim" | Full SUMO + LuST scenario, no compromise |
| **Timeline** | 22-29 hrs compressed | No time pressure — build at full quality |
| **Credibility** | Prototype-grade | Research-grade (citable datasets, standard benchmarks) |

---

## Dataset Acquisition Plan

> [!IMPORTANT]
> All datasets need to be downloaded before training begins. Some require Kaggle API, some are direct downloads.

| # | Dataset | Source | Size | Use For | Format |
|---|---------|--------|------|---------|--------|
| 1 | **Smartphone IMU Road Accident Detection** | Kaggle | ~8K samples | Model #1 primary (crash-labeled IMU data) | CSV (acc_x/y/z, gyro_x/y/z, speed, GPS, label) |
| 2 | **UAH-DriveSet** | robesafe.es | ~500 min driving | Model #1 negative class (normal/aggressive/drowsy baseline) | Per-trip folders with 9 data files each |
| 3 | **VeReMi Extension / NextGen** | Zenodo / Kaggle | Large | Model #2 (V2X misbehavior, labeled attacks) | CSV (sender, sendTime, pos, speed, class, attack_type) |
| 4 | **WESAD** | UCI ML Repo | 15 subjects | Model #3 biometric signal (stress vs calm physiology) | Pickle files per subject (BVP, EDA, ACC, temp) |
| 5 | **LuST Scenario** | GitHub (lcodeca) | ~200MB | SUMO traffic simulation environment | SUMO .sumocfg, .net.xml, routes |

### Download Scripts

```bash
# 1. Kaggle IMU Accident Dataset
kaggle datasets download -d <dataset-slug> -p data/imu_accident/

# 2. UAH-DriveSet (direct download from robesafe.es)
# Manual download — script will verify and extract

# 3. VeReMi Extension (Kaggle cleaned version for speed)
kaggle datasets download -d cyberdeeplearning/veremi-extension-clean-data -p data/veremi/

# 4. WESAD
pip install ucimlrepo
# Or direct download from UCI

# 5. LuST
git clone https://github.com/lcodeca/LuSTScenario.git data/lust/
```

---

## Project Structure (Updated)

```
d:\Emergency route sync\
├── emergency-route-sync-context.md
├── README.md
├── requirements.txt
├── setup.py
│
├── data/                              # Dataset storage (gitignored)
│   ├── imu_accident/                  # Kaggle IMU crash dataset
│   ├── uah_driveset/                  # UAH-DriveSet
│   ├── veremi/                        # VeReMi Extension
│   ├── wesad/                         # WESAD physiological data
│   ├── lust/                          # LuST SUMO scenario
│   └── processed/                     # Preprocessed/merged datasets
│
├── pki/                               # Phase 1: PKI & Signing
│   ├── __init__.py
│   ├── ca.py                          # Mock Certificate Authority (ECDSA P-256)
│   ├── vehicle_cert.py                # Vehicle certificate management
│   ├── message_signer.py              # Sign/verify with ECDSA
│   └── tests/test_pki.py
│
├── arbitration/                       # Phase 2: Rules Engine
│   ├── __init__.py
│   ├── priority.py                    # Priority tiers & scoring
│   ├── conflict_resolver.py           # Spatial-temporal conflict resolution
│   ├── aging.py                       # Starvation prevention
│   └── tests/test_arbitration.py
│
├── models/                            # Phases 3-5: ML Models
│   ├── crash_detector/                # Model #1
│   │   ├── preprocess_imu.py          # Load & clean Kaggle IMU dataset
│   │   ├── preprocess_uah.py          # Load & normalize UAH-DriveSet
│   │   ├── merge_datasets.py          # Combine IMU crash + UAH normal driving
│   │   ├── feature_extractor.py       # Windowed feature extraction
│   │   ├── train.py                   # Random Forest + 1D-CNN/LSTM
│   │   ├── evaluate.py                # Classification report, confusion matrix
│   │   ├── inference.py               # Real-time inference wrapper
│   │   └── saved_model/
│   │
│   ├── misbehavior_detector/          # Model #2
│   │   ├── preprocess_veremi.py       # Load & clean VeReMi Extension
│   │   ├── plausibility_rules.py      # Kalman filter, velocity bounds (pre-ML)
│   │   ├── train.py                   # Isolation Forest + supervised (Random Forest)
│   │   ├── evaluate.py                # Per-attack-type metrics
│   │   ├── inference.py               # Combined rules + ML inference
│   │   └── saved_model/
│   │
│   └── sos_scorer/                    # Model #3
│       ├── preprocess_wesad.py        # Extract stress features from WESAD
│       ├── feature_builder.py         # Hybrid features (WESAD real + synthetic context)
│       ├── data_generator.py          # Synthetic trust/registration/context features
│       ├── train.py                   # LightGBM + Logistic Regression
│       ├── evaluate.py                # Feature importance, ROC/AUC
│       ├── inference.py
│       └── saved_model/
│
├── simulation/                        # Phase 6: SUMO + TraCI Integration
│   ├── __init__.py
│   ├── sumo_config/                   # SUMO configuration files
│   │   ├── emergency_route.sumocfg    # Main config (derived from LuST)
│   │   ├── network.net.xml            # Road network (subset of LuST or custom)
│   │   ├── routes.rou.xml             # Vehicle routes
│   │   └── additional.add.xml         # RSU definitions, detectors
│   ├── traci_controller.py            # Main TraCI control loop
│   ├── vehicle_agent.py               # Vehicle logic (sensors, PKI, crash/SOS triggers)
│   ├── rsu_agent.py                   # RSU logic (misbehavior detection, arbitration)
│   ├── signal_controller.py           # Green wave / traffic light control via TraCI
│   ├── message_bus.py                 # MQTT broker wrapper (Mosquitto)
│   ├── physics.py                     # TTC calculator
│   ├── scenario_runner.py             # Demo scenario orchestrator
│   └── config.py                      # Simulation parameters
│
├── registration/                      # Medical Profile Registration
│   ├── __init__.py
│   ├── profile_store.py              # SQLite-backed profiles
│   └── trust_score.py                # Historical trust score tracker
│
├── dashboard/                         # Phase 7: React Frontend
│   ├── src/
│   │   ├── App.jsx
│   │   ├── index.css
│   │   ├── components/
│   │   │   ├── MapView.jsx            # SUMO vehicle positions on Leaflet map
│   │   │   ├── MessageLog.jsx         # Live signed message feed
│   │   │   ├── ArbitrationPanel.jsx   # Priority decisions
│   │   │   ├── SpoofAlert.jsx         # Spoof rejection display
│   │   │   ├── VehicleCard.jsx        # Per-vehicle status
│   │   │   ├── TrustMeter.jsx         # Trust score gauge
│   │   │   └── SUMOViewer.jsx         # Embedded SUMO visualization
│   │   └── hooks/useWebSocket.js
│   └── package.json
│
└── api/                               # Backend API
    ├── server.py                      # FastAPI + WebSocket
    ├── ws_handler.py                  # WebSocket bridge (SUMO → Dashboard)
    └── routes.py                      # REST endpoints
```

---

## Build Phases (Detailed)

### Phase 0: Environment & Dataset Setup

#### [NEW] requirements.txt
```
cryptography>=41.0
scikit-learn>=1.3
lightgbm>=4.0
xgboost>=2.0
pandas>=2.0
numpy>=1.24
scipy>=1.11
onnxruntime>=1.16
matplotlib>=3.7
seaborn>=0.12
traci>=1.18
sumolib>=1.18
libsumo>=1.18
paho-mqtt>=1.6
fastapi>=0.104
uvicorn>=0.24
websockets>=12.0
ucimlrepo>=0.0.3
kaggle>=1.5
pytest>=7.4
```

#### [NEW] data/download_datasets.py
- Automated download script for all 5 datasets
- Verification (checksums/file counts)
- Extraction and directory organization

#### SUMO Installation
- Install SUMO via Windows MSI installer
- Set `SUMO_HOME` environment variable
- Install `traci`, `sumolib` via pip
- Verify with `sumo --version`

---

### Phase 1: PKI / Signing Layer

*Unchanged from v1 — same design, same files.* ECDSA P-256, mock root CA, message signing/verification, certificate revocation list. This is the foundation everything else depends on.

**Files**: `pki/ca.py`, `pki/vehicle_cert.py`, `pki/message_signer.py`, `pki/tests/test_pki.py`

**Key tests**: sign→verify ✓, tamper→fail ✗, revoked cert→fail ✗

---

### Phase 2: Arbitration Rules Engine

*Unchanged from v1 — deterministic, auditable, NOT ML.* Priority tiers, spatial-temporal overlap detection, conflict resolution with aging (OS scheduling theory).

**Files**: `arbitration/priority.py`, `arbitration/conflict_resolver.py`, `arbitration/aging.py`, `arbitration/tests/test_arbitration.py`

**Key tests**: tier comparison, confidence tiebreaking, aging starvation prevention, non-overlapping passthrough

---

### Phase 3: Crash Detection Classifier (Model #1) — UPGRADED

> [!IMPORTANT]
> **Major upgrade**: Training on real IMU crash data (Kaggle) + real normal-driving data (UAH-DriveSet) instead of purely synthetic data. This makes the model genuinely distinguishing crashes from hard braking, potholes, and aggressive driving — the actual hard problem.

#### [NEW] preprocess_imu.py
- Load Kaggle Smartphone IMU Road Accident Detection Dataset
- Normalize accelerometer (acc_x/y/z) and gyroscope (gyro_x/y/z) columns
- Handle missing values, resample to consistent frequency (50Hz)
- Label mapping: crash events → 1, normal → 0
- Output: cleaned time-series segments with labels

#### [NEW] preprocess_uah.py
- Parse UAH-DriveSet folder structure (9 files per trip)
- Extract accelerometer, speed, and GPS data
- Map driving behaviors: normal=0, aggressive=0 (non-crash), drowsy=0
- These serve as hard negative examples (aggressive braking ≠ crash)
- Output: cleaned time-series segments labeled as non-crash

#### [NEW] merge_datasets.py
- Combine preprocessed IMU crash data + UAH-DriveSet normal data
- Balance classes (SMOTE or undersampling)
- Train/validation/test split (70/15/15, stratified)
- Export as unified numpy arrays or parquet files

#### [NEW] feature_extractor.py (updated)
- Sliding window (1-2 sec at 50Hz = 50-100 samples)
- Features per window per axis: max, min, mean, std, RMS, peak-to-peak, jerk, energy
- Cross-axis features: total acceleration magnitude, rotation rate magnitude
- FFT: dominant frequency, spectral energy in crash-band (5-30 Hz)
- Output: feature matrix (N_windows × ~50 features)

#### [NEW] train.py (updated)
- **Primary**: Random Forest on windowed features (interpretable, fast, demo-friendly)
- **Secondary**: 1D-CNN on raw time-series (for paper/report quality)
  - Architecture: Conv1D(64) → Conv1D(128) → GlobalAvgPool → Dense(64) → Sigmoid
- Cross-validation, hyperparameter search
- Export: joblib (RF) + ONNX (CNN)
- Print: classification report, confusion matrix, ROC curve

#### [NEW] evaluate.py
- Per-class precision/recall/F1
- Confusion matrix visualization
- Critical metric: **false negative rate** (missed crashes) must be < 5%
- Critical metric: **false positive rate** (hard braking flagged as crash) — the hard problem UAH data helps with

---

### Phase 4: Misbehavior / Anomaly Detector (Model #2) — UPGRADED

> [!IMPORTANT]
> **Major upgrade**: Training on VeReMi Extension/NextGen — the standard academic benchmark for V2X misbehavior detection. This gives immediate research-grade credibility. The dataset was generated on LuST (our SUMO scenario), so the simulation environments are consistent.

#### [NEW] preprocess_veremi.py
- Load VeReMi Extension clean data (Kaggle preprocessed version)
- Columns: sender, sendTime, pos_x, pos_y, speed_x, speed_y, class, attack_type
- Attack types: constant offset, random, eventual-stop, DoS, Sybil, data replay
- Handle class imbalance (significant — mostly benign messages)
- Feature engineering from raw columns:
  - Speed consistency (delta between consecutive messages)
  - Position jump magnitude
  - Message rate per sender
  - Heading change rate
  - Time gap irregularity
- Train/test split preserving attack type distribution

#### [UPDATED] plausibility_rules.py
- **Layer 1** (rule-based, runs before ML):
  - Velocity bounds: speed > 300 km/h → instant flag
  - GPS teleportation: Δposition > (Δtime × max_possible_speed) → flag
  - Acceleration bounds: Δspeed/Δtime > 15 m/s² → flag
  - Kalman filter: predicted state vs reported state divergence score
- Returns early for obvious violations (no ML needed)

#### [UPDATED] train.py
- **Unsupervised**: Isolation Forest on benign-only data (anomaly = deviation from normal)
- **Supervised**: Random Forest / Gradient Boosting on labeled VeReMi data (since we have labels)
- **Ensemble**: Rule score + Isolation Forest score + supervised prediction → weighted combination
- Per-attack-type evaluation (some attacks are harder to detect than others)
- Export models

#### [NEW] evaluate.py
- Per-attack-type detection rates
- Overall precision/recall/F1
- False positive rate on benign messages (critical for real-world usability)
- Comparison table vs. published VeReMi benchmarks (cite papers)

---

### Phase 5: SOS Trust-Confidence Scorer (Model #3) — UPGRADED

> [!IMPORTANT]
> **Hybrid approach**: Real physiological data (WESAD) for biometric features + synthetic contextual features (registration, trust score, navigation). Transparent about this in the report — this gap is the actual innovation.

#### [NEW] preprocess_wesad.py
- Load WESAD pickle files (15 subjects)
- Extract wrist-worn Empatica E4 data (most relevant to smartwatch/wearable scenario):
  - BVP (Blood Volume Pulse) → derive heart rate, HRV
  - EDA (Electrodermal Activity) → derive skin conductance level/response
  - Temperature
  - Acceleration (3-axis)
- Segment by affective state: baseline (0), stress (1), amusement (2)
- Extract time-domain features per segment:
  - HR mean/std/max, HRV (RMSSD, SDNN), EDA mean/peaks, temp mean
- Output: feature matrix with stress/baseline labels

#### [NEW] data_generator.py (synthetic context features)
- Generate synthetic features that have no public dataset:
  - `registration_match`: binary (has active medical registration matching claimed emergency?)
  - `trust_score`: float 0-1 (historical trust, decayed by past false claims)
  - `route_to_hospital_deviation`: float (is vehicle actually heading toward hospital?)
  - `time_of_day`: categorical (rush hour vs. off-peak vs. night)
  - `repeat_sos_frequency`: int (SOS count in last 30 days)
  - `account_age_days`: int (newer accounts = lower baseline trust)
- Combine with WESAD-derived biometric features
- Generate labeled samples: genuine SOS (stress + matching registration + hospital-bound) vs. fake (calm + no registration + random route)

#### [UPDATED] train.py
- **Primary**: LightGBM (handles mixed feature types well, fast, good feature importance)
- **Secondary**: Logistic Regression (interpretable baseline)
- Feature importance analysis → pitch-ready visualization
- Export models

#### [NEW] evaluate.py
- ROC/AUC curve
- Feature importance ranking (great for slides)
- Calibration plot (confidence scores should be well-calibrated)

> [!NOTE]
> Report framing: "Trust-confidence features are a hybrid of real physiological data (WESAD) and simulated contextual signals, since no public dataset for civilian SOS verification exists — this is the actual gap our project addresses."

---

### Phase 6: SUMO Simulation (Full Integration) — MAJOR UPGRADE

> [!IMPORTANT]
> **Full SUMO with LuST** — no lightweight fallback. The LuST scenario was used to generate VeReMi, so our misbehavior detector and simulation environment are natively consistent.

#### SUMO Setup
1. Install SUMO (Windows MSI)
2. Clone LuST scenario → `data/lust/`
3. Either use a subset of the LuST network (one intersection area) or build a custom focused scenario inspired by LuST

#### [NEW] sumo_config/ directory
- **network.net.xml**: Road network — either extracted subset from LuST (a single major intersection with 4 approaches) or a clean custom grid
- **routes.rou.xml**: Vehicle routes converging on the demo intersection
- **additional.add.xml**: RSU placement, induction loop detectors, traffic light programs
- **emergency_route.sumocfg**: Master config tying it all together

#### [NEW] traci_controller.py — The Core Integration
```python
# Pseudocode structure:
1. Start SUMO via TraCI
2. For each simulation step:
   a. Get all vehicle positions/speeds from TraCI
   b. Feed sensor data to crash detector (Model #1)
   c. Feed broadcast messages to misbehavior detector (Model #2)
   d. On SOS trigger → feed to trust scorer (Model #3)
   e. All messages signed via PKI
   f. RSU runs arbitration on valid requests
   g. Arbitration decision → TraCI controls traffic lights (green wave)
   h. Push all state to WebSocket → Dashboard
3. Scenario events injected at configurable timestamps
```

#### [NEW] vehicle_agent.py
- Wraps a SUMO vehicle (via TraCI `traci.vehicle.*` API)
- Owns a PKI certificate + private key
- Generates signed broadcast messages (BSMs) each step
- Can trigger: crash (sudden deceleration + IMU spike), SOS (human button press), spoof (fake data)
- Driver baseline: rolling stats on acceleration/braking patterns

#### [NEW] rsu_agent.py
- Listens for BSMs from vehicles in range
- Runs Model #2 (misbehavior detection) on each incoming message
- Collects corridor requests, runs arbitration engine
- Commands traffic light changes via TraCI

#### [NEW] signal_controller.py
- Uses `traci.trafficlight.setPhase()` / `traci.trafficlight.setPhaseDuration()`
- Green wave: pre-empt normal cycle → give green to emergency corridor
- Restore normal timing after emergency passes
- Handle multiple simultaneous requests (arbitration output)

#### [NEW] message_bus.py — MQTT (Mosquitto)
- Topics: `v2x/bsm/{vehicle_id}`, `rsu/decision/{rsu_id}`, `dashboard/events`
- All BSMs published to MQTT, RSUs subscribe
- Dashboard subscribes to all topics for live display
- PKI verification at the subscriber level

#### [NEW] scenario_runner.py — Demo Orchestrator
The target demo scenario (from context doc):
```
t=0s:   4 vehicles enter intersection from N/S/E/W
t=5s:   Normal driving, BSMs flowing, all verified ✓
t=15s:  Vehicle-A: CRASH (sudden deceleration → Model #1 detects → Tier 2 request)
t=20s:  Vehicle-B: SOS button (pregnant passenger, registered → Model #3 scores → Tier 3)
t=25s:  Vehicle-C: SPOOF (fake crash broadcast → Model #2 rejects → logged, no action)
t=30s:  Ambulance enters (dispatch-verified → Tier 1)
t=35s:  RSU arbitrates: Ambulance > Crash > SOS, green wave granted
t=40s:  Show aging: SOS priority increases, eventually gets served
t=50s:  All emergencies resolved, normal traffic resumes
```

---

### Phase 7: React Dashboard

*Design unchanged from v1* — dark mode, glassmorphism, "mission control center" aesthetic. Key additions for SUMO integration:

#### [NEW] SUMOViewer.jsx
- Option 1: Embed SUMO-GUI screenshot stream (simple)
- Option 2: Render vehicle positions from TraCI data onto a Leaflet map (preferred — cleaner, more controllable)
- Show real-time vehicle movement, color-coded by status

#### Live Demo Capabilities
- **Inject Spoof button**: triggers a fake BSM → watch it get rejected in real-time
- **Trigger Crash button**: forces a vehicle crash in SUMO → watch detection + arbitration
- **Trigger SOS button**: initiates SOS → watch confidence scoring breakdown
- All events stream via WebSocket from FastAPI

---

## Verification Plan

### Automated Tests
```bash
# Phase 1
pytest pki/tests/test_pki.py -v

# Phase 2
pytest arbitration/tests/test_arbitration.py -v

# Phases 3-5 (training + evaluation)
python models/crash_detector/train.py        # → classification report
python models/crash_detector/evaluate.py     # → confusion matrix, ROC
python models/misbehavior_detector/train.py  # → per-attack detection rates
python models/misbehavior_detector/evaluate.py
python models/sos_scorer/train.py            # → feature importance, AUC
python models/sos_scorer/evaluate.py

# Phase 6 (SUMO integration)
python simulation/scenario_runner.py --demo  # → full end-to-end
```

### Live Demo Verification (Browser)
- ✅ SUMO simulation running, vehicles visible on map
- ✅ BSMs flowing in message log with ✓/✗ verification status
- ✅ Crash detected by Model #1, corridor request created
- ✅ SOS scored by Model #3, confidence breakdown visible
- ✅ Spoofed message rejected by Model #2 with alert
- ✅ Arbitration resolves: Ambulance > Crash > SOS (correct ordering)
- ✅ Aging visible: lower-priority score increases over time
- ✅ Green wave activated in SUMO traffic lights
- ✅ Interactive buttons work (inject spoof, trigger crash, trigger SOS)

---

## Estimated Build Effort (No Time Pressure)

| Phase | Effort | Notes |
|-------|--------|-------|
| 0. Environment + Datasets | ~3-4 hrs | SUMO install, dataset downloads, verification |
| 1. PKI/Signing | ~2-3 hrs | Clean, well-tested foundation |
| 2. Arbitration Engine | ~2-3 hrs | Deterministic logic + thorough tests |
| 3. Model #1 (Crash) | ~6-8 hrs | Real data preprocessing + RF + CNN + evaluation |
| 4. Model #2 (Misbehavior) | ~5-7 hrs | VeReMi preprocessing + rules + ML + evaluation |
| 5. Model #3 (SOS Scorer) | ~5-7 hrs | WESAD processing + synthetic generation + training |
| 6. SUMO Integration | ~8-10 hrs | TraCI, MQTT, scenario runner, signal control |
| 7. Dashboard | ~6-8 hrs | React, WebSocket, map, visualizations |
| **Total** | **~37-50 hrs** | Full quality, no shortcuts |

> [!TIP]
> Phases 1 & 2 have no dependencies and can start immediately. Phases 3, 4, 5 can be parallelized. Phase 6 depends on 1-5. Phase 7 depends on 6.

---

## Academic Citations (for report/pitch)

```
[1] Kaggle IMU Road Accident Detection Dataset - crash-labeled smartphone sensor data
[2] E. Romera et al., "UAH-DriveSet," IEEE ITSC 2016 - naturalistic driving behavior
[3] VeReMi Extension - R. van der Heijden et al., V2X misbehavior detection benchmark
[4] P. Schmidt et al., "WESAD," ACM ICMI 2018 - wearable stress/affect detection
[5] L. Codeca et al., "LuST Scenario," VNC 2015 - Luxembourg SUMO traffic
```

---

*Ready to build on your approval. This plan commits to full quality with real datasets and genuine SUMO integration — no degradation, no shortcuts.*
