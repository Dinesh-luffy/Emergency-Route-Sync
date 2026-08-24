import numpy as np
from pki.message_signer import verify_signed_message
from models.misbehavior_detector.inference import MisbehaviorDetector
from models.crash_detector.inference import CrashDetector
from app.services.trust_scorer import get_trust_scorer, TrustScorerInput
from arbitration.priority import EmergencyRequest, PriorityTier
from arbitration.conflict_resolver import ConflictResolver
from arbitration.aging import AgingScheduler

class RSUAgent:
    def __init__(self, rsu_id, bus, ca_cert, ca_instance, signal_controller):
        self.rsu_id = rsu_id
        self.bus = bus
        self.ca_cert = ca_cert
        self.ca_instance = ca_instance
        self.signal_controller = signal_controller
        
        self.misbehavior_detector = MisbehaviorDetector()
        self.crash_detector = CrashDetector()
        self.trust_scorer = get_trust_scorer()
        
        self.conflict_resolver = ConflictResolver()
        self.aging_scheduler = AgingScheduler()
        
        self.active_requests = {} # {vehicle_id: EmergencyRequest}
        
        self.bus.subscribe("v2x/bsm/#", self.on_bsm_received)

    def on_bsm_received(self, topic, signed_msg):
        # 1. PKI Verification
        is_valid, reason = verify_signed_message(signed_msg, self.ca_cert, self.ca_instance)
        if not is_valid:
            self.bus.publish("dashboard/events", {"event_type": "pki_failed", "details": reason})
            return
            
        payload = signed_msg['payload']
        vid = payload['vehicle_id']
        ts = payload['timestamp']
        
        # 2. Misbehavior Detection
        mb_input = {
            'sender': vid,
            'time': ts,
            'pos_x': payload['lon'], # using lon/lat for x/y proxy
            'pos_y': payload['lat'],
            'speed': payload['speed']
        }
        mb_res = self.misbehavior_detector.process_message(mb_input)
        if mb_res['is_misbehavior']:
            self.bus.publish("dashboard/events", {"event_type": "misbehavior_detected", "vehicle_id": vid, "details": mb_res})
            return
            
        tier = None
        confidence = 0.0
        
        # 3. Model Inference (Crash / SOS / Ambulance)
        if payload.get('role') == 'emergency_vehicle':
            tier = PriorityTier.TIER_1_AMBULANCE
            confidence = 1.0
        elif payload.get('sos_active'):
            sos_features = payload.get('sos_features', {})
            sos_input = TrustScorerInput(
                trust_score=sos_features.get('trust_score', 0.5),
                heading_to_hospital_deg=sos_features.get('heading_to_hospital_deg', 180.0),
                kinematic_urgency_score=sos_features.get('kinematic_urgency_score', 0.0),
                model_1_crash_flag=False,
                model_2_spoof_flag=mb_res['is_misbehavior'],
                device_id=vid,
                speed_kmh=sos_features.get('speed_kmh', payload.get('speed', 0.0)),
            )
            sos_res = self.trust_scorer.score(sos_input)
            if sos_res.is_genuine:
                tier = PriorityTier.TIER_3_CIVILIAN_SOS
                confidence = sos_res.final_score
        else:
            # Check for crash
            imu = np.array(payload['imu_data'])
            crash_res = self.crash_detector.predict(imu, use_deep_learning=True)
            if crash_res['crash_detected']:
                tier = PriorityTier.TIER_2_CIVILIAN_CRASH
                confidence = crash_res['confidence']
                
        if tier is not None:
            if vid not in self.active_requests:
                req = EmergencyRequest(
                    request_id=f"req_{vid}",
                    vehicle_id=vid,
                    tier=tier,
                    timestamp=ts,
                    confidence=confidence,
                    route=["rsu_intersection"],
                    direction=payload.get('direction', 'N'),
                    eta=5.0
                )
                self.active_requests[vid] = req
                self.bus.publish("dashboard/events", {
                    "event_type": "request_created",
                    "vehicle_id": vid,
                    "tier": tier.name,
                    "confidence": confidence
                })
                
    def step(self, dt):
        if not self.active_requests:
            self.signal_controller.reset_emergency()
            return
            
        # Update aging
        req_list = list(self.active_requests.values())
        self.aging_scheduler.update_wait_times(req_list, dt)
        
        # Resolve conflicts
        granted, delayed = self.conflict_resolver.resolve(req_list, self.aging_scheduler)
        
        if granted:
            primary = granted[0]
            self.signal_controller.set_emergency(primary.direction)
            self.bus.publish("dashboard/events", {
                "event_type": "arbitration_decision",
                "granted": [r.vehicle_id for r in granted],
                "delayed": [r.vehicle_id for r in delayed],
                "primary_direction": primary.direction,
                "primary_tier": primary.tier.name
            })
