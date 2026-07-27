# Emergency Route Sync - Complete Project Context

**Last Updated:** 2026-07-25  
**Version:** 1.6.0  
**Status:** Phase 1 (Core Backend) ✅ | Phase 2 (Agents) ✅ | Phase 3 (Migrations/Seeding) ✅ | Phase 4 (Simulation) ✅ | Phase 5 (Dashboard WS) ✅ | Phase 6 (Auth) ✅ | Phase 7 (Tests) 🔄

---

## 🎯 PROJECT OVERVIEW

### System Context
**Emergency Route Sync (v1.6)** - A V2N (Vehicle-to-Network) emergency alert system designed for Indian roads. Uses retrofit hardware devices in vehicles to detect crashes or civilian medical SOS, verifies emergencies via cloud-based AI Trust Scorer (preventing trolls from faking SOS to skip traffic), and broadcasts alerts to nearby vehicles via persistent MQTT connection.

### Target Environment
- **Region:** Indian roads (Hyderabad primary, expandable)
- **Network:** 4G/5G MQTT (no C-V2X/DSRC)
- **Latency Budget:** 100-300ms (advance-notice alerts, not collision avoidance)
- **UX Constraint:** Audio + LED only on receiver side (no driver screen UI)

### Core Innovation
**Zero-biometric anti-troll defense** - Uses purely kinematic and geospatial math (heading to hospital, speed, IMU patterns, trust history) to verify emergencies.

---

## 🏗️ ARCHITECTURE

```
┌─────────────────────────────────────────────────────────────────────────────┐
│                        EMERGENCY ROUTE SYNC - SYSTEM ARCHITECTURE           │
├─────────────────────────────────────────────────────────────────────────────┤
│                                                                             │
│  EDGE DEVICES (Retrofit Hardware)                                          │
│  ┌─────────────┐  ┌─────────────┐  ┌─────────────┐                        │
│  │ Vehicle A   │  │ Vehicle B   │  │ Ambulance   │  ...                   │
│  │ IMU + GPS   │  │ IMU + GPS   │  │ Dispatch    │                        │
│  │ Model 1/2   │  │ Model 1/2   │  │ Verified    │                        │
│  └──────┬──────┘  └──────┬──────┘  └──────┬──────┘                        │
│         │                │                │                                │
│         ▼                ▼                ▼                                │
│  ┌─────────────────────────────────────────────────────────────────────┐   │
│  │                    MQTT BROKER (EMQX)                                │   │
│  │  Topics: device/{id}/telemetry  |  alerts/{geohash}  |  corridor/  │   │
│  └─────────────────────────────────────────────────────────────────────┘   │
│                                    │                                        │
│                                    ▼                                        │
│  ┌─────────────────────────────────────────────────────────────────────┐   │
│  │                    CLOUD BACKEND (FastAPI)                          │   │
│  │  ┌─────────────┐  ┌─────────────┐  ┌─────────────┐  ┌───────────┐  │   │
│  │  │ Trust Scorer│  │ Arbitration │  │ Circuit     │  │  Agents   │  │   │
│  │  │ (Path A/B)  │  │ Engine      │  │ Breaker     │  │ (3 agents)│  │   │
│  │  └─────────────┘  └─────────────┘  └─────────────┘  └───────────┘  │   │
│  │  ┌─────────────┐  ┌─────────────┐  ┌─────────────┐                  │   │
│  │  │ PostgreSQL  │  │ Hospital    │  │ PKI/ECDSA   │                  │   │
│  │  │ + PostGIS   │  │ Registry    │  │ (P-256)     │                  │   │
│  │  └─────────────┘  └─────────────┘  └─────────────┘                  │   │
│  └─────────────────────────────────────────────────────────────────────┘   │
│                                    │                                        │
│                                    ▼                                        │
│  ┌─────────────────────────────────────────────────────────────────────┐   │
│  │                    CONSUMERS                                        │   │
│  │  • Dashboard (WebSocket /ws)                                        │   │
│  │  • Nearby Vehicles (MQTT alerts/{geohash})                         │   │
│  │  • Hospitals (Webhook PRE_ARRIVAL)                                  │   │
│  │  • Insurance (MQTT audit/crash/{event_id})                         │   │
│  └─────────────────────────────────────────────────────────────────────┘   │
│                                                                             │
└─────────────────────────────────────────────────────────────────────────────┘
```

---

## ✅ COMPLETED WORK

### Phase 1: Core Cloud Backend (FastAPI + PostgreSQL/PostGIS)

| Component | File | Status | Key Details |
|-----------|------|--------|-------------|
| **FastAPI App** | `app/main.py` | ✅ | Lifespan management, agents, WebSocket, REST endpoints |
| **Database Models** | `app/models/database_models.py` | ✅ | 7 tables in `ers` schema with PostGIS geography |
| **PostGIS Schema** | `initdb/01-init-extensions.sql` | ✅ | PostGIS, topology, ers schema |
| **MQTT Client** | `app/mqtt/client.py` | ✅ | Persistent, auto-reconnect, wildcard topics, QoS 1 |
| **Topic Router** | `app/mqtt/client.py` | ✅ | `device/{id}/telemetry`, `alerts/{geohash}`, `corridor/{id}/grant` |
| **Config System** | `app/core/config.py` | ✅ | Pydantic Settings, all spec parameters |
| **Docker/Compose** | `Dockerfile`, `docker-compose.yml` | ✅ | Postgres+PostGIS, EMQX, Backend, Dashboard |

### Phase 1: Core Services (The "Brain")

| Service | File | Algorithm | Spec Compliance |
|---------|------|-----------|-----------------|
| **Trust Scorer** | `app/services/trust_scorer.py` | Path A (0.99), Path B (0.2T + 0.25H + 0.15K), 6 gating conditions | ✅ Exact match |
| **Arbitration Engine** | `app/services/arbitration_engine.py` | MLFQ: tier base + confidence + severity + aging (1pt/s) | ✅ Exact match |
| **Circuit Breaker** | `app/services/circuit_breaker.py` | 60s monitor, >3 FP/30d → DEGRADED, operator reset | ✅ Exact match |
| **TFLite Scaffolding** | `models/*/train.py` | RF+ONNX+CNN export, VeReMi/IMU datasets | ✅ Architecture ready |

**Trust Scorer Logic (Verified):**
```
GATING (suppress if any):
  1. model_2_spoof_flag == True
  2. Circuit breaker DEGRADED
  3. device_status == "DEGRADED"
  4. trust_score < 0.1
  5. heading_to_hospital_deg > 90
  6. speed_kmh < 5 (stationary)

PATH A: model_1_crash_flag == True → score=0.99, instant broadcast
PATH B: Manual SOS → score = (0.2×trust + 0.25×heading_metric + 0.15×kinematic) / 0.6
  - heading_metric = cos(radians(heading_deg)) normalized 0-1
  - Bonuses: +0.1 condition match, +0.05 speed≥60, +0.05 heading_metric≥0.8
  - ≥0.7 → instant broadcast, 0.5-0.7 → arbitration, <0.5 → suppress
```

**Arbitration Engine (Verified):**
```
Priority Score = tier_base + confidence_bonus + severity_bonus + aging_bonus
  tier_base: T1=10000, T2=8000, T3=6000, T4=4000, T5=2000
  confidence_bonus: confidence × 1000
  severity_bonus: severity × 50 (T1 only)
  aging_bonus: wait_time_seconds × aging_factor (default 1.0)

Conflict Resolution: Spatial overlap + direction compatibility (N↔S, E↔W)
Starvation Prevention: Aging boosts lower tiers over time
Anti-Troll: Suppressed SOS → 15% trust penalty
```

**Circuit Breaker (Verified):**
```
State Machine: NORMAL → (crash_flag) → MONITORING → (60s timeout + normal driving) → FALSE_POSITIVE
  → (count<3) → MONITORING  |  (count≥3) → DEGRADED → (operator reset) → NORMAL

DEGRADED Effect: Path A disabled, must use Path B + strict arbitration
```

### Phase 2: Three Background Agents

| Agent | File | Trigger | Key Features |
|-------|------|---------|--------------|
| **Corridor Dynamics** | `app/agents/corridor_dynamics.py` | Every 2s | Dynamic radius (300-3000m @ speed), geohash republishing, hospital webhooks (<1km) |
| **Telematics Audit** | `app/agents/telematics_audit.py` | Event (RESOLVED_CRASH) | 60s pre-impact telemetry, peak G/stopping time, ECDSA-P256 signed JSON |
| **Pothole Labeling** | `app/agents/pothole_labeling.py` | Nightly (02:00) | PostGIS DBSCAN (10m), "Indian Road Anomaly" labels, CSV for retraining |

### Integration Complete
- All agents wired into `app/main.py` lifespan
- Config in `app/core/config.py`
- Dependencies in `requirements.txt` (geohash2, apscheduler, asyncpg)
- Agent status endpoints: `/api/v1/agents/status`, `/api/v1/agents/pothole/run-now`
- Telematics hooked to `/api/v1/alerts/{event_id}/resolve`

---

## 📂 FILE INVENTORY (New Files Created)

```
d:\Emergency route sync\
├── requirements.txt                    # Updated with all deps
├── docker-compose.yml                  # 4-service stack
├── Dockerfile                          # Backend container
├── initdb/01-init-extensions.sql       # PostGIS init
├── alembic.ini                         # Alembic config
├── alembic/env.py                      # Sync migration env
├── alembic/script.py.mako              # Migration template
├── emergency-route-sync-context.md     # THIS FILE
│
├── app/
│   ├── __init__.py
│   ├── main.py                         # FastAPI app (complete)
│   ├── core/config.py                  # All settings (Pydantic)
│   ├── db/database.py                  # Async SQLAlchemy + PostGIS
│   ├── models/database_models.py       # 7-table ORM schema
│   ├── mqtt/client.py                  # ERSMQTTClient + TopicRouter
│   ├── schemas/__init__.py             # All Pydantic models
│   ├── api/routes.py                   # Existing REST endpoints
│   ├── api/ws_handler.py               # Existing ConnectionManager
│   ├── services/
│   │   ├── trust_scorer.py             # Core IP - Path A/B scoring
│   │   ├── arbitration_engine.py       # MLFQ + aging
│   │   └── circuit_breaker.py          # FP detection + DEGRADED
│   ├── agents/
│   │   ├── __init__.py
│   │   ├── corridor_dynamics.py        # 2s loop, radius, webhooks
│   │   ├── telematics_audit.py         # Event-driven, ECDSA signed
│   │   └── pothole_labeling.py         # Nightly PostGIS DBSCAN
│   └── auth/
│       ├── __init__.py
│       └── auth.py                     # JWT + API Key auth
│
├── models/
│   ├── crash_detector/
│   │   ├── inference.py                # RF + ONNX CNN
│   │   ├── train.py                    # TFLite scaffolding
│   │   └── saved_model/                # Pre-trained files
│   ├── misbehavior_detector/
│   │   ├── inference.py                # Rules + RF + IF
│   │   ├── train.py                    # TFLite scaffolding
│   │   └── saved_model/                # Pre-trained files
│   └── sos_scorer/
│       ├── inference.py                # Deterministic fallback
│       └── saved_model/                # LightGBM (bypassed)
│
├── simulation/                         # Existing (needs wiring)
│   ├── cloud_rsu_agent.py              # Cloud-connected RSU/Vehicle agents
│   ├── scenario_runner.py              # Full demo scenario orchestrator
│   ├── rsu_agent.py                    # Original (in-memory MessageBus)
│   ├── vehicle_agent.py
│   ├── signal_controller.py
│   └── ...
│
├── dashboard/                          # Existing (needs WS connect)
│   └── src/hooks/useWebSocket.js       # Updated for new event types
│
└── scripts/
    └── seed_hospitals.py               # OSM import for 8 Indian cities
```

---

## 🔑 KEY DESIGN DECISIONS

| Decision | Rationale |
|----------|-----------|
| **Async SQLAlchemy + asyncpg** | High throughput for telemetry ingestion |
| **PostGIS Geography (SRID 4326)** | Native geospatial queries, distance/bearing |
| **MQTT TopicRouter with wildcards** | Scales to 100k+ devices, geohash routing |
| **Cosine heading metric** | Smooth 0-1 mapping, differentiable |
| **MLFQ aging (1 pt/sec)** | Prevents starvation, tunable via config |
| **Circuit breaker 60s/3FP/30d** | Per spec exactly |
| **TFLite post-training quantization** | Edge deployment ready, 4x size reduction |
| **Callbacks over direct imports** | Loose coupling, testable, replaceable |
| **ECDSA-P256 for signing** | Standard for V2X/IEEE 1609.2, hardware acceleration |

---

## 🧪 MODEL STATUS (Pre-trained)

| Model | Files | Load Status | Inference Quality |
|-------|-------|-------------|-------------------|
| **Crash Detector** | RF (`.joblib`), Scaler, CNN (`.onnx` + `.data`), PyTorch (`.pth`) | ✅ All load | **RF: Works** (Normal=0.0, Crash=0.74)<br>**CNN: Broken** (both ~0.0) |
| **Misbehavior Detector** | RF, IF, Scaler (all `.joblib`) | ✅ All load | ✅ Works - detects teleport/overspeed/overaccel |
| **SOS Scorer** | LightGBM (`.joblib`), baseline, scaler | ⚠️ **Bypassed** | ✅ **Deterministic fallback** matches spec |

**Recommendation:** Use `CrashDetector.predict(window, use_deep_learning=False)` to force RF mode until CNN fixed.

---

## 📋 NEXT PHASES (In Progress)

### Phase 3: Database Migrations & Seeding
- [ ] **Alembic migrations** - Initialized, needs PostgreSQL running
- [ ] **Hospital seeding script** - OSM import for Hyderabad + major cities
- [ ] **Run migrations** - `alembic upgrade head`

### Phase 4: Simulation → Cloud Integration
- [ ] **Wire `simulation/rsu_agent.py`** to POST `/api/v1/ingest/telemetry` or MQTT `device/{id}/telemetry`
- [ ] **Wire `simulation/vehicle_agent.py`** for telemetry publishing
- [ ] **Verify end-to-end** crash → trust score → arbitration → corridor grant

### Phase 5: Dashboard Connection
- [ ] **Connect `dashboard/src/hooks/useWebSocket.js`** to `/ws`
- [ ] **Build dashboard components** for MapView, ArbitrationPanel, TrustMeter, SpoofAlert

### Phase 6: Production Hardening
- [ ] **JWT/API key auth** for device ingestion endpoints
- [ ] **TLS for MQTT** (EMQX SSL listener)
- [ ] **Rate limiting** on API endpoints
- [ ] **Integration tests** for telemetry → trust → arbitration flow

---

## 🚀 IMMEDIATE NEXT STEPS (Your Action Required)

### 1. Start Infrastructure
```bash
# Ensure Docker Desktop is running
docker-compose up -d postgres mqtt-broker

# Verify
docker-compose logs -f postgres    # "database system is ready to accept connections"
docker-compose logs -f mqtt-broker # "EMQX started"
```

### 2. Run Migrations
```bash
cd "d:\Emergency route sync"
alembic upgrade head
```

### 3. Seed Hospitals
```bash
# After migrations work
python scripts/seed_hospitals.py
```

### 4. Run Backend
```bash
# In venv with requirements installed
uvicorn app.main:app --reload --host 0.0.0.0 --port 8000
```

### 5. Test Endpoints
```bash
# Health
curl http://localhost:8000/health

# Telemetry ingest (test crash detection)
curl -X POST http://localhost:8000/api/v1/ingest/telemetry \
  -H "Content-Type: application/json" \
  -H "X-API-Key: ers_VEH-A_..." \
  -d '{"device_id":"TEST-001","timestamp":1234567890,"lat":17.3850,"lon":78.4867,"speed_kmh":80,"heading_deg":45,"model_1_crash_flag":true,"model_2_spoof_flag":false,"sos_active":false,"device_status":"ACTIVE"}'

# Agent status
curl http://localhost:8000/api/v1/agents/status
```

### 6. WebSocket Test (Browser Console)
```javascript
ws = new WebSocket("ws://localhost:8000/ws")
ws.onmessage = (e) => console.log(JSON.parse(e.data))
```

---

## 🎯 NEXT TASKS TO IMPLEMENT

### 1. Hospital Seeding Script (`scripts/seed_hospitals.py`)
```python
# Query OSM Overpass API for hospitals in Hyderabad
# Insert into ers.hospitals with PostGIS geography points
# Include hospital type (trauma, cardiac, maternity) for routing
```

### 2. Simulation Cloud Integration (`simulation/rsu_agent.py`)
```python
# Replace in-memory MessageBus with:
# Option A: HTTP POST to /api/v1/ingest/telemetry
# Option B: MQTT publish to device/{id}/telemetry
# Keep existing arbitration logic but use cloud arbitration engine
```

### 3. Dashboard WebSocket (`dashboard/src/hooks/useWebSocket.js`)
```javascript
// Connect to ws://localhost:8000/ws
// Subscribe to event types: corridor_granted, arbitration_decision, 
// misbehavior_detected, spoof_detected, crash_detected, sos_detected, etc.
```

---

## 📝 CONTINUOUS CONTEXT UPDATES

**This file will be updated after each major task completion.**

| Date | Task | Status | Notes |
|------|----------|--------|-------|
| 2026-07-25 | Core backend + 3 agents | ✅ Complete | All imports resolve, main.py loads |
| 2026-07-25 | Context file created | ✅ Complete | This file |
| Next | Alembic + hospital seeding | 🔄 In Progress | Needs Docker/PostgreSQL running |
| Next | Simulation → cloud wiring | ⏳ Pending | Modify `simulation/rsu_agent.py` |
| Next | Dashboard WebSocket | ⏳ Pending | Connect `useWebSocket.js` to `/ws` |

---

## 🎯 NEXT TASKS TO IMPLEMENT

### 1. Hospital Seeding Script (`scripts/seed_hospitals.py`)
```python
# Query OSM Overpass API for hospitals in Hyderabad
# Insert into ers.hospitals with PostGIS geography points
# Include hospital type (trauma, cardiac, maternity) for routing
```

### 2. Simulation Cloud Integration (`simulation/rsu_agent.py`)
```python
# Replace in-memory MessageBus with:
# Option A: HTTP POST to /api/v1/ingest/telemetry
# Option B: MQTT publish to device/{id}/telemetry
# Keep existing arbitration logic but use cloud arbitration engine
```

### 3. Dashboard WebSocket (`dashboard/src/hooks/useWebSocket.js`)
```javascript
// Connect to ws://localhost:8000/ws
// Subscribe to event types: corridor_granted, arbitration_decision, 
// misbehavior_detected, spoof_detected, crash_detected, sos_detected, etc.
```

---

*Next update: After hospital seeding script creation and migration verification.*