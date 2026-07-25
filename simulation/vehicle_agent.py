import time
from pki.vehicle_cert import VehicleCredentials
from pki.message_signer import MessageSigner
from simulation.physics import update_position, simulate_normal_imu, simulate_crash_imu

class VehicleAgent:
    def __init__(self, vehicle_id, ca_instance, bus, lat, lon, speed, heading, role="vehicle", direction="N"):
        self.vehicle_id = vehicle_id
        self.bus = bus
        self.lat = lat
        self.lon = lon
        self.speed = speed
        self.heading = heading
        self.direction = direction
        self.state = "NORMAL"
        self.role = role
        
        self.credentials = VehicleCredentials(vehicle_id, role=role)
        self.credentials.request_certificate(ca_instance)
        self.signer = MessageSigner(self.credentials)
        
        # State modifiers
        self.sos_active = False
        self.sos_features = {}
        
    def set_state(self, new_state):
        self.state = new_state
        if new_state == "SOS":
            self.sos_active = True
            # Good SOS features to get high score
            self.sos_features = {
                'heading_to_hospital_deg': 15.0,
                'distance_to_hospital_km': 2.5,
                'speed_kmh': self.speed,
                'speed_vs_traffic_ratio': 2.0,
                'is_moving': True,
                'trust_score': 0.9,
                'registration_match': True
            }
            
    def step(self, dt, current_time):
        # Update kinematic state
        if self.state == "CRASH":
            self.speed = max(0, self.speed - 30 * dt) # Decelerate quickly
        elif self.state == "SPOOFING":
            self.speed = 300 # Fake overspeed
            self.lat += 0.01 # Fake teleport
        
        self.lat, self.lon = update_position(self.lat, self.lon, self.speed, self.heading, dt)
        
        # Generate IMU
        if self.state == "CRASH":
            imu_data = simulate_crash_imu()
        else:
            imu_data = simulate_normal_imu()
            
        # Create BSM Payload
        payload = {
            'vehicle_id': self.vehicle_id,
            'timestamp': current_time,
            'lat': self.lat,
            'lon': self.lon,
            'speed': self.speed / 3.6, # convert to m/s
            'heading': self.heading,
            'direction': self.direction,
            'imu_data': imu_data,
            'sos_active': self.sos_active,
            'sos_features': self.sos_features,
            'role': self.role
        }
        
        # Sign payload
        signed_msg = self.signer.sign_message(payload)
        
        # Publish to bus
        self.bus.publish(f"v2x/bsm/{self.vehicle_id}", signed_msg)
