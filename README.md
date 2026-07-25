# 🚑 Emergency Route Sync

**Tata InnoVent 2026 · Personalized & Connected Vehicles Track**

> **Instant, trust-verified traffic clearing for civilian vehicles in genuine medical distress, running today on existing cellular infrastructure without waiting for physical V2X/RSU rollout.**

---

## 📌 Overview

Emergency vehicles in India face severe traffic delays, but the problem is even critical for **ordinary civilian vehicles** experiencing sudden medical emergencies (e.g., severe injury, childbirth, or cardiac events). With physical V2X (Vehicle-to-Everything) infrastructure still in consultation stages, waiting for roadside unit (RSU) deployments isn't viable today.

**Emergency Route Sync** solves this by delivering cellular-first, trust-verified priority corridors. The core innovation is the **Zero-Delay Geospatial & Kinematic Verification Layer**: instantly validating whether a civilian emergency SOS claim is authentic by evaluating destination vectors, emergency-speed velocity profiles, spatial hospital proximity, and optional biometric telemetry—preventing traffic manipulation without manual verification delays.

---

## ✨ Key Features

- 🎯 **Zero-Delay Geospatial Verification**: Instantly verifies destination vector matching to the nearest hospital and emergency kinematic velocity profiles.
- 💥 **Edge AI Crash Detection**: Runs on-device IMU time-series classification (1D-CNN / Random Forest) to automatically trigger priority corridors upon high-impact collisions.
- 🛡️ **Anti-Troll & Trust Governance**: Suppresses stationary or misdirected SOS triggers and maintains per-vehicle historical trust scores linked to Public Key Certificates.
- 🛣️ **Geospatial Corridor Arbitration**: Cloud-arbitrated spatial buffer corridors ahead of emergency vehicles with priority tiering and anti-starvation aging.
- 🔐 **Cryptographic PKI Security**: ECDSA-signed vehicle telemetry prevents identity spoofing and man-in-the-middle attacks.
- 🗺️ **Live Control Dashboard**: Real-time React + Vite + Leaflet dashboard visualizes dynamic corridor buffers, vehicle telematics, and active emergency events via WebSockets.

---

## 🏗️ Architecture

```
[ Edge Vehicle / Smartphone ]
    ├── IMU Sensors ──> Model #1: Crash Detection (On-Device)
    ├── GPS & Kinematics ──> Cellular MQTT Uplink
    └── ECDSA Keypair ──> PKI Message Signing
            │
            ▼
[ Cloud Backend & Trust Layer (FastAPI + PostGIS) ]
    ├── PKI Verification Gate (Message signature validation)
    ├── Hospital Registry (PostGIS / Shapely spatial base)
    ├── Model #2: Misbehavior Detector (GPS spoofing & teleportation)
    ├── Model #3: SOS Trust Scorer (Geospatial heading + velocity + biometrics)
    ├── Corridor Arbitration Engine (Priority Tiers 1-5 + Anti-starvation aging)
    └── Historical Trust Ledger (Feedback loop per vehicle profile)
            │
            ▼
[ Operations & Fleet Visualization ]
    ├── WebSocket Live Telemetry Stream
    └── React + Vite + Leaflet Interactive Dashboard
```

### 🚦 Priority Tiers
1. `AMBULANCE_DISPATCH` — Verified emergency services / first responders.
2. `SENSOR_VERIFIED_CRASH` — IMU-confirmed severe crash / rollover.
3. `GEOSPATIAL_VERIFIED_SOS` — High trust civilian medical distress.
4. `UNVERIFIED_SOS` — Rate-limited SOS undergoing continuous evaluation.
5. `MECHANICAL_FAILURE` — Breakdown warning corridor.

---

## 🤖 ML Models

| Model | Component | Purpose | Approach |
| :--- | :--- | :--- | :--- |
| **Model 1** | Edge Crash Detector | Classifies crash vs. normal driving from IMU time-series | 1D-CNN / Random Forest on windowed accelerations |
| **Model 2** | Misbehavior Detector | Flags implausible telemetry claims (GPS jumps, impossible speeds) | Isolation Forest + Plausibility Rules |
| **Model 3** | SOS Trust Scorer | Calculates probability that a civilian SOS claim is authentic | LightGBM / Gradient Boosting on geospatial & biometric features |

---

## 📁 Repository Structure

```
Emergency-Route-Sync/
├── api/                   # FastAPI WebSockets and API route handlers
├── app/                   # Core application logic, database, and services
├── arbitration/           # Corridor conflict resolution and priority aging engines
├── cloud/                 # Cloud trust layer, hospital registry, and geospatial math
├── dashboard/             # React + Vite + Leaflet real-time frontend
├── data/                  # SQLite / PostGIS seed data and vehicle profiles
├── initdb/                # PostGIS initial extension SQL scripts
├── models/                # ML models (Crash Detection, Misbehavior, Trust Scorer)
├── pki/                   # Public Key Infrastructure and ECDSA message signing
├── registration/          # Vehicle profile store and trust scoring ledger
├── simulation/            # OSM road network vehicle simulation & scenario runner
├── docker-compose.yml     # Multi-container orchestration (PostGIS, EMQX, API, UI)
├── Dockerfile             # Backend API Docker build configuration
├── requirements.txt       # Python backend dependencies
└── agent_sync.md          # Architecture and design specification notes
```

---

## 🚀 Quick Start

### Option 1: Docker Compose (Recommended)

1. **Clone the repository**:
   ```bash
   git clone https://github.com/Dinesh-luffy/Emergency-Route-Sync.git
   cd Emergency-Route-Sync
   ```

2. **Launch all services**:
   ```bash
   docker-compose up -to-build
   ```

3. Access services:
   - **Dashboard**: `http://localhost:5173`
   - **API Docs (Swagger)**: `http://localhost:8000/docs`
   - **EMQX MQTT Dashboard**: `http://localhost:18083` (User: `admin`, Pass: `public`)

---

### Option 2: Local Manual Setup

#### Prerequisites
- Python 3.10+
- Node.js 18+ & npm
- PostgreSQL 16 with PostGIS extension (or SQLite fallback)

#### 1. Backend Setup
```bash
# Create virtual environment
python -m venv .venv
source .venv/bin/activate  # On Windows: .venv\Scripts\activate

# Install dependencies
pip install -r requirements.txt

# Run API server
uvicorn api.server:app --reload --host 0.0.0.0 --port 8000
```

#### 2. Dashboard Setup
```bash
cd dashboard

# Install npm packages
npm install

# Start Vite dev server
npm run dev
```

#### 3. Simulation Runner
```bash
# Run multi-vehicle simulation on OpenStreetMap road network
python -m simulation.scenario_runner
```

---

## 🏆 Pitch & Innovation Highlights (Tata InnoVent 2026)

- **Works Today**: Operates over LTE/5G cellular connections without requiring immediate roadside infrastructure changes.
- **Unfakeable Intent**: Drivers cannot exploit priority corridors unless actively moving toward a medical facility under emergency kinematics.
- **Privacy First & Compliant**: Designed to comply with DPDP Act 2023 without intrusive interior video monitoring.

---

## 📜 License

Distributed under the MIT License. See `LICENSE` for details.
