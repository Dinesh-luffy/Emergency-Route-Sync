"""
scenario_runner.py — Demo Scenario Orchestrator

Runs the scripted Emergency Route Sync demo scenario.
Can be used standalone or controlled by the API server.

Usage (standalone):
    python -m simulation.scenario_runner

Usage (API-controlled):
    runner = ScenarioRunner()
    runner.start()  # Runs in background thread
"""

import json
import time
import threading
from pki.ca import MockCA
from simulation.message_bus import MessageBus
from simulation.vehicle_agent import VehicleAgent
from simulation.rsu_agent import RSUAgent
from simulation.signal_controller import SignalController
import simulation.config as config


class ScenarioRunner:
    """
    Orchestrates the demo scenario for Emergency Route Sync.
    
    Supports two modes:
    1. Standalone: run() blocks and executes the full demo
    2. API-controlled: start()/stop()/inject_event() for dashboard control
    """

    def __init__(self):
        self.message_bus = MessageBus()
        self.ca = MockCA()
        self.signal_controller = SignalController(self.message_bus)
        self.rsu = RSUAgent(
            "RSU-01", self.message_bus,
            self.ca.cert, self.ca,
            self.signal_controller
        )

        self.vehicles = {}
        self.current_time = 0.0
        self.dt = config.STEP_INTERVAL_SEC
        self.is_running = False
        self._thread = None
        self._pending_injections = []
        self._lock = threading.Lock()

    def _init_vehicles(self):
        """Create the initial vehicle fleet."""
        self.vehicles = {
            "VEH-A": VehicleAgent(
                "VEH-A", self.ca, self.message_bus,
                config.RSU_LAT - 0.008, config.RSU_LON, 45.0, 0, direction="N"
            ),
            "VEH-B": VehicleAgent(
                "VEH-B", self.ca, self.message_bus,
                config.RSU_LAT + 0.008, config.RSU_LON, 40.0, 180, direction="S"
            ),
            "VEH-C": VehicleAgent(
                "VEH-C", self.ca, self.message_bus,
                config.RSU_LAT, config.RSU_LON - 0.008, 35.0, 90, direction="E"
            ),
            "VEH-D": VehicleAgent(
                "VEH-D", self.ca, self.message_bus,
                config.RSU_LAT, config.RSU_LON + 0.008, 50.0, 270, direction="W"
            ),
        }

    def _publish_event(self, event_type, **kwargs):
        """Helper to publish a dashboard event."""
        event = {
            "event_type": event_type,
            "sim_time": round(self.current_time, 1),
            "timestamp": time.time(),
            **kwargs
        }
        self.message_bus.publish("dashboard/events", event)

    def _process_injections(self):
        """Process any pending event injections from the API."""
        with self._lock:
            injections = self._pending_injections[:]
            self._pending_injections.clear()

        for inj_type, vid, kwargs in injections:
            if vid in self.vehicles:
                if inj_type == "crash":
                    self.vehicles[vid].set_state("CRASH")
                    self._publish_event("crash_injected", vehicle_id=vid)
                elif inj_type == "sos":
                    self.vehicles[vid].set_state("SOS")
                    self._publish_event("sos_injected", vehicle_id=vid)
                elif inj_type == "spoof":
                    self.vehicles[vid].set_state("SPOOFING")
                    self._publish_event("spoof_injected", vehicle_id=vid)

    def _run_scenario(self):
        """Execute the scripted demo scenario timeline."""
        self._init_vehicles()
        self.current_time = 0.0
        self.is_running = True

        self._publish_event("scenario_started",
                           message="Emergency Route Sync simulation started",
                           vehicle_count=len(self.vehicles))

        while self.current_time <= 55.0 and self.is_running:
            # Process API injections
            self._process_injections()

            # ─── Scripted Events ──────────────────────────────────
            t = round(self.current_time, 1)

            if t == 5.0:
                self._publish_event("phase_update",
                    message="Normal BSMs flowing — all PKI verified ✓",
                    phase="normal_traffic")

            elif t == 15.0:
                print(f"\n[{t}s] >>> CRASH triggered for VEH-A")
                self.vehicles["VEH-A"].set_state("CRASH")
                self._publish_event("crash_triggered",
                    vehicle_id="VEH-A",
                    message="Vehicle-A sudden deceleration detected — Model #1 analyzing",
                    tier="TIER_2_CIVILIAN_CRASH")

            elif t == 20.0:
                print(f"\n[{t}s] >>> SOS triggered for VEH-B")
                self.vehicles["VEH-B"].set_state("SOS")
                self._publish_event("sos_triggered",
                    vehicle_id="VEH-B",
                    message="SOS button pressed — pregnant passenger, registered profile",
                    tier="TIER_3_CIVILIAN_SOS",
                    claimed_condition="labor")

            elif t == 25.0:
                print(f"\n[{t}s] >>> SPOOF triggered for VEH-C")
                self.vehicles["VEH-C"].set_state("SPOOFING")
                self._publish_event("spoof_triggered",
                    vehicle_id="VEH-C",
                    message="Vehicle-C broadcasting fake crash data — Model #2 analyzing",
                    attack_type="position_spoofing")

            elif t == 30.0:
                print(f"\n[{t}s] >>> AMBULANCE enters")
                self.vehicles["AMB-1"] = VehicleAgent(
                    "AMB-1", self.ca, self.message_bus,
                    config.RSU_LAT - 0.005, config.RSU_LON - 0.005,
                    80.0, 45, role="emergency_vehicle", direction="E"
                )
                self._publish_event("ambulance_entered",
                    vehicle_id="AMB-1",
                    message="Dispatch-verified ambulance entering — Tier 1 priority",
                    tier="TIER_1_AMBULANCE")

            elif t == 35.0:
                self._publish_event("arbitration_summary",
                    message="RSU arbitrating: Ambulance > Crash > SOS — green wave activated",
                    priority_order=["AMB-1", "VEH-A", "VEH-B"])

            elif t == 40.0:
                self._publish_event("aging_update",
                    message="Aging active: SOS priority increasing over time",
                    vehicle_id="VEH-B")

            elif t == 48.0:
                print(f"\n[{t}s] >>> All emergencies resolved")
                # Clear emergency requests
                self.rsu.active_requests.clear()
                self.signal_controller.reset_emergency()
                # Reset vehicle states
                for vid in ["VEH-A", "VEH-B", "VEH-C"]:
                    if vid in self.vehicles:
                        self.vehicles[vid].state = "NORMAL"
                        self.vehicles[vid].sos_active = False
                        self.vehicles[vid].speed = 40.0
                self._publish_event("emergencies_resolved",
                    message="All emergencies resolved — normal traffic resumed")

            # ─── Step All Agents ──────────────────────────────────
            for v in self.vehicles.values():
                v.step(self.dt, self.current_time)

            self.rsu.step(self.dt)
            self.signal_controller.step(self.dt)

            # Publish vehicle positions every second
            if t % 1.0 == 0:
                self._publish_event("vehicle_positions",
                    vehicles=self.get_vehicle_states())

            self.current_time += self.dt
            time.sleep(0.25)  # Slow down (2x real-time)

        self.is_running = False
        self._publish_event("scenario_complete",
            message="Emergency Route Sync demo complete")
        print("\n=== Simulation Complete ===")

    # ─── Public API (for server.py) ───────────────────────────────

    def start(self):
        """Start the scenario in a background thread."""
        if self.is_running:
            return
        self._thread = threading.Thread(target=self._run_scenario, daemon=True)
        self._thread.start()

    def stop(self):
        """Stop the running scenario."""
        self.is_running = False
        if self._thread and self._thread.is_alive():
            self._thread.join(timeout=2)

    def reset(self):
        """Reset the scenario to initial state."""
        self.stop()
        self.current_time = 0.0
        self.vehicles.clear()
        self.rsu.active_requests.clear()
        self.message_bus.clear()
        self.signal_controller.reset_emergency()
        self._pending_injections.clear()

    def inject_event(self, event_type, vehicle_id, **kwargs):
        """Queue an event injection (called from API thread)."""
        with self._lock:
            self._pending_injections.append((event_type, vehicle_id, kwargs))

    def get_vehicle_states(self):
        """Return current state of all vehicles as serializable dicts."""
        states = []
        for vid, v in self.vehicles.items():
            states.append({
                "vehicle_id": vid,
                "lat": round(v.lat, 6),
                "lon": round(v.lon, 6),
                "speed_kmh": round(v.speed, 1),
                "heading_deg": v.heading,
                "state": v.state,
                "direction": v.direction,
                "role": v.role,
                "sos_active": v.sos_active,
            })
        return states

    def get_signal_states(self):
        """Return current traffic signal states."""
        return {
            "signals": dict(self.signal_controller.state),
            "mode": "emergency" if self.signal_controller.emergency_override else "normal",
            "override_direction": self.signal_controller.emergency_override,
        }

    def get_active_corridors(self):
        """Return active emergency corridors from the RSU."""
        corridors = []
        for vid, req in self.rsu.active_requests.items():
            corridors.append({
                "vehicle_id": vid,
                "tier": req.tier.name,
                "direction": req.direction,
                "priority_score": req.get_priority_score(),
                "confidence": req.confidence,
                "wait_time": req.wait_time_seconds,
            })
        return corridors

    def run(self):
        """Standalone blocking run."""
        print("=" * 60)
        print("  EMERGENCY ROUTE SYNC — Live Demo Scenario")
        print("  Tata InnoVent 2026")
        print("=" * 60)
        self._run_scenario()


if __name__ == "__main__":
    runner = ScenarioRunner()
    runner.run()
