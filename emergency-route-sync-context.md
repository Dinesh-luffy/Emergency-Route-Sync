# EMERGENCY ROUTE SYNC — Full Project Context
**Tata InnoVent 2026 · Personalized & Connected Vehicles**

This document is the complete, consolidated context from planning discussions (updated for Architecture v1.4). Use this as the source-of-truth brief for any coding agent (Antigravity, etc.) working on this project. It covers the concept, architecture decisions, what was rejected and why, the tech stack, and the build order.

---

## 1. Core Concept

The system's core mission is to provide instant, trust-verified traffic clearing for civilian vehicles in genuine medical distress.

Emergency vehicles (ambulances) face delays in Indian traffic, but the problem is even worse for **ordinary civilian vehicles** experiencing a medical emergency (e.g., a pregnant woman in labor, severe injury, or cardiac event). There is no way for them to request a "green corridor" or alert nearby vehicles to clear the way. 

Furthermore, true V2X (Vehicle-to-Everything) infrastructure does not exist in India yet (TRAI only opened spectrum consultation in April 2026; no live V2X-equipped vehicles or RSUs on Indian roads). The system must work today, using existing cellular infrastructure (cloud backend + smartphone/retrofit edge device) — not wait for future V2X rollout.

**The real innovation is the Zero-Delay Geospatial Verification layer**: how do you let civilian vehicles request emergency priority without the system being trivially abused by anyone who wants to jump traffic? We verify emergencies instantly by checking their destination vector (are they heading to a hospital?) and kinematic behavior (are they driving at emergency speeds?), supplemented by optional biometric data.

Two distinct emergency scenarios the system handles:
- **Scenario 1 — Crash**: sensor-confirmed (IMU on edge device), no human action needed, high confidence, fast trigger. Route to Path A.
- **Scenario 2 — Medical SOS (e.g. labor)**: human-triggered, verified instantly by geospatial and kinematic algorithms. Route to Path B.

---

## 2. System Architecture (v1.4)

### A. Edge AI Device (Retrofit Box / Smartphone)
- Sits in the vehicle, connected to cloud via cellular MQTT.
- Runs **Model #1 (Crash/near-miss detection)** using IMU time-series data.
- Sends periodic heartbeats (GPS, speed) and SOS button trigger events.

### B. Cloud Backend & Trust Layer
No claim (crash or SOS) gets priority by itself. Components:
1. **Hospital Registry (Geospatial Base)** — PostGIS or in-memory equivalent (Shapely) storing hospital locations.
2. **Anti-Troll Behavioral Gate** — Silent suppression of SOS if the vehicle is stationary, moving at normal traffic speeds, or heading toward a non-medical destination (e.g., a mall).
3. **Zero-Delay Geospatial Verification (Trust Scorer - Model #3)** — The primary gate for medical SOS. Verifies if the vehicle's heading vector matches the bearing to the nearest hospital, and if its velocity matches emergency driving profiles.
4. **Biometric Boost (Optional)** — If the user has a paired wearable, heart rate and skin conductance provide corroborating signals to boost the trust score.
5. **Misbehavior detection model (Model #2)** — Flags implausible telemetry claims (impossible speed, GPS teleport).
6. **PKI (Public Key Infrastructure)** — Every vehicle has a signed certificate to prevent identity spoofing.
7. **Feedback Loop** — Historical trust score per vehicle. Repeated false/unconfirmed SOS claims (e.g., triggering SOS but not ending up at a hospital) reduce a vehicle's trust score over time.

**What was explicitly rejected and removed:**
- **Cabin CV (Computer Vision)**: Removed due to privacy laws (DPDP Act 2023) and unreliability.
- **RSU / Traffic Signal Control**: Removed as a dependency. The system focuses on vehicle-to-vehicle alerts via the cloud (fleet-first deployment).
- **Confirmation Windows**: Removed. If geospatial verification passes, escalation is instant.

### C. Arbitration & Dispatch Layer
Instead of RSUs arbitrating at intersections, the cloud arbitrates **Geospatial Corridors**.
- A corridor is a spatial geometry (LineString buffer) ahead of the emergency vehicle.
- If two corridors overlap, the conflict is resolved by priority tiers.
- **Priority tiers:**
  1. AMBULANCE_DISPATCH (Verified ambulance)
  2. SENSOR_VERIFIED_CRASH (Model #1 confirmed crash)
  3. GEOSPATIAL_VERIFIED_SOS (Destination + kinematic verified)
  4. UNVERIFIED_SOS (Failed checks, rate-limited)
  5. MECHANICAL_FAILURE
- **Aging**: Lower-priority requests gain priority over time to prevent starvation.

---

## 3. The ML Models

| # | Model | Purpose | Approach |
|---|-------|---------|----------|
| 1 | Crash detection | Detect real crashes/near-misses from IMU sensor data | 1D-CNN (ONNX) or Random Forest (Joblib) on windowed features. |
| 2 | Misbehavior detector | Flag fake telemetry (impossible speed, GPS jumps) | Rule-based plausibility check + Isolation Forest (unsupervised) + Random Forest. |
| 3 | SOS Trust Scorer | Weighted probability that a civilian SOS claim is genuine | ML classifier (LightGBM) on 10 features: heading deviation, distance to hospital, speed, aggressive driving, optional biometrics, and historical trust. |

---

## 4. Tech Stack (Prototype Scope)

- **Simulation Engine**: Lightweight Python vehicle simulator on OpenStreetMap (OSM) derived road networks. (SUMO was dropped to reduce complexity).
- **Messaging**: MQTT (simulating cellular uplink/downlink).
- **Geospatial**: `shapely`, `geopy`, `overpy` (for OSM hospital data fetching).
- **PKI/crypto**: Python `cryptography` library — ECDSA key pairs.
- **ML**: Scikit-learn, ONNX Runtime. (TFLite documented as production target).
- **Frontend/Dashboard**: React + Vite + Leaflet maps to visualize vehicles, hospitals, and dynamic corridors.

---

## 5. Build Order (Phased Execution)

1. **Phase 1: Fixes & Hygiene** — `__init__.py` files, critical bugs in inference logic.
2. **Phase 2: Hospital Registry + Geospatial Engine** — Foundation for zero-delay verification.
3. **Phase 3: SOS Scorer Rewrite** — 10-feature combined model (geospatial + biometrics).
4. **Phase 4: Arbitration Refactor** — Transition from RSU/intersections to geospatial corridors.
5. **Phase 5: Cloud Backend** — Core IP (Trust Scorer, Dispatch, Anti-Troll, MQTT).
6. **Phase 6: Edge Simulator** — Simulate device GPS, IMU, and scenarios.
7. **Phase 7: Integration Demo** — End-to-end orchestration.
8. **Phase 8: Dashboard** — React map view and live event stream.
9. **Phase 9: API Backend** — FastAPI + WebSocket bridge.

---

## 6. Pitch Framing Notes

- **"Works Today"**: Emphasize that this doesn't wait for RSUs or V2X infrastructure. It uses existing cellular networks.
- **"Unfakeable Intent"**: The Zero-Delay Geospatial Verification means you can't fake an emergency to skip traffic without literally driving to a hospital at emergency speeds. 
- **"Layered Trust"**: Biometrics are optional boosts, not mandatory gates, making the system accessible to anyone with a smartphone, while rewarding users with more connected gear.

---

## 7. Outstanding Bugs for Next Agent (Hand-off)

The following critical issues were encountered during Phase 9 Integration testing and remain unresolved for the next session:

1. **Dashboard Map Visibility**: The Leaflet map background is rendering pitch black. We are using the `dark_all` tile provider from CartoDB (`https://{s}.basemaps.cartocdn.com/dark_all/{z}/{x}/{y}{r}.png`). CSS `filter: brightness()` adjustments in `index.css` were made, but it remains invisible to the user.
2. **SOS Event Server Crash**: When clicking the "SOS" button in the React UI, the backend server `uvicorn` abruptly disconnects/crashes without a standard Python traceback. This initially seemed like a LightGBM/OpenMP C++ segfault (which occurs in background Python threads on Windows). However, even after bypassing `self.model.predict` entirely in `models/sos_scorer/inference.py`, the server still crashes on SOS injection. The next agent must deeply investigate `scenario_runner.inject_event("sos", vid)` and `api/server.py`'s WebSocket routing to find the fatal exception.
