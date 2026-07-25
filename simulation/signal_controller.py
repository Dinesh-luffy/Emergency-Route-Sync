class SignalController:
    def __init__(self, bus):
        self.bus = bus
        self.state = {"N": "RED", "S": "RED", "E": "RED", "W": "RED"}
        self.time_in_state = 0
        self.emergency_override = None
        self.active_dirs = ["N", "S"]
        for d in self.active_dirs:
            self.state[d] = "GREEN"
            
    def set_emergency(self, direction):
        self.emergency_override = direction
        for d in self.state:
            self.state[d] = "GREEN" if d == direction else "RED"
        self.bus.publish("dashboard/events", {"event_type": "signal_override", "direction": direction})

    def reset_emergency(self):
        if self.emergency_override:
            self.emergency_override = None
            self.bus.publish("dashboard/events", {"event_type": "signal_normal", "state": self.state})
            
    def step(self, dt):
        if self.emergency_override:
            return
            
        self.time_in_state += dt
        if self.time_in_state >= 30:
            self.time_in_state = 0
            if "N" in self.active_dirs:
                self.active_dirs = ["E", "W"]
            else:
                self.active_dirs = ["N", "S"]
            for d in self.state:
                self.state[d] = "GREEN" if d in self.active_dirs else "RED"
            self.bus.publish("dashboard/events", {"event_type": "signal_update", "state": self.state})
