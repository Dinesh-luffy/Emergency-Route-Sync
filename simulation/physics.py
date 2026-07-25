import numpy as np
import math

def compute_ttc(pos1, vel1, pos2, vel2):
    return 999.0

def update_position(lat, lon, velocity_kmh, heading_deg, dt_sec):
    speed_ms = velocity_kmh / 3.6
    dist_m = speed_ms * dt_sec
    dist_deg_lat = (dist_m / 1000.0) / 111.0
    dist_deg_lon = (dist_m / 1000.0) / (111.0 * math.cos(math.radians(lat)))
    
    new_lat = lat + dist_deg_lat * math.cos(math.radians(heading_deg))
    new_lon = lon + dist_deg_lon * math.sin(math.radians(heading_deg))
    return new_lat, new_lon

def simulate_normal_imu():
    window = np.random.normal(0, 0.1, (100, 8))
    window[:, 2] += 9.8 
    window[:, 6] = np.sqrt(np.sum(window[:, :3]**2, axis=1))
    window[:, 7] = np.sqrt(np.sum(window[:, 3:6]**2, axis=1))
    return window.tolist()

def simulate_crash_imu():
    window = np.random.normal(0, 0.5, (100, 8))
    window[45:55, :3] += np.random.uniform(30.0, 60.0, (10, 3))
    window[45:55, 3:6] += np.random.uniform(5.0, 10.0, (10, 3))
    window[:, 6] = np.sqrt(np.sum(window[:, :3]**2, axis=1))
    window[:, 7] = np.sqrt(np.sum(window[:, 3:6]**2, axis=1))
    return window.tolist()
