# Emergency Route Sync - Handover Context

This file provides the full context up to now for the other agent to continue the work seamlessly after a crash.

## Current Project State

We are working on **Emergency Route Sync** for **Tata InnoVent 2026**.

*   **Phase 1-5 (Core & ML Models)**: Complete. PKI signing layer, Arbitration rules engine, and all 3 ML models (Crash Detection, Misbehavior Detection, SOS Scorer) have been trained and have local inference wrappers.
*   **Phase 6 (Simulation)**: Complete. A Python-based simulation is set up in the `simulation` folder (`scenario_runner.py`). It simulates vehicle movements, crashes, SOS requests, and spoofing attempts.
*   **Phase 7 (React Dashboard)**: Setup complete. The React dashboard is located in the `dashboard` folder. It connects to the backend API via WebSocket to display real-time simulation events on a map.
*   **Backend API**: A FastAPI backend (`api/server.py`) wraps the simulation and broadcasts events via WebSockets on port 8000.

## Currently Running Services

I have restarted the core services so you can verify the application:

1.  **React Dashboard**: Running in the background (`npm run dev` in `d:\Emergency route sync\dashboard`). Usually available at `http://localhost:5173`.
2.  **Simulation & API Server**: Running in the background (`python -m api.server` in `d:\Emergency route sync`). The API runs on `http://localhost:8000` and provides the WebSocket at `ws://localhost:8000/ws`.

## Next Steps for the Next Agent

The user mentioned they needed to verify something and wanted the simulation and dashboard started. Your next steps:
*   Listen to the user's explicit instructions on what needs to be verified or changed next.
*   The system is in a state where the simulation can be controlled and visualized via the React dashboard. You can trigger crashes, SOS events, and spoofing attempts to test the arbitration and scoring models in real-time.
*   Refer to `implementation_plan.md` and `emergency-route-sync-context.md` for deeper architectural details if necessary.
