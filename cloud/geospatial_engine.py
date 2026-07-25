import math
from geopy.distance import geodesic

def haversine_distance(lat1, lon1, lat2, lon2):
    """Returns distance in km between two coordinates."""
    return geodesic((lat1, lon1), (lat2, lon2)).kilometers

def calculate_bearing(lat1, lon1, lat2, lon2):
    """
    Calculates the bearing from point 1 to point 2.
    Returns bearing in degrees (0-360), where 0 is North.
    """
    lat1_rad = math.radians(lat1)
    lon1_rad = math.radians(lon1)
    lat2_rad = math.radians(lat2)
    lon2_rad = math.radians(lon2)

    d_lon = lon2_rad - lon1_rad

    x = math.sin(d_lon) * math.cos(lat2_rad)
    y = math.cos(lat1_rad) * math.sin(lat2_rad) - (math.sin(lat1_rad) * math.cos(lat2_rad) * math.cos(d_lon))

    initial_bearing = math.atan2(x, y)
    initial_bearing = math.degrees(initial_bearing)
    return (initial_bearing + 360) % 360

def heading_deviation(current_heading, target_bearing):
    """
    Calculates the shortest angular distance between the vehicle's 
    current heading and the bearing to the target (0-180 degrees).
    """
    diff = abs(current_heading - target_bearing) % 360
    if diff > 180:
        diff = 360 - diff
    return diff

def is_emergency_velocity(speed_kmh, context='urban'):
    """
    Checks if the vehicle is driving at emergency speeds.
    """
    from cloud.config import URBAN_EMERGENCY_SPEED_MIN, HIGHWAY_EMERGENCY_SPEED_MIN
    if context == 'urban':
        return speed_kmh >= URBAN_EMERGENCY_SPEED_MIN
    return speed_kmh >= HIGHWAY_EMERGENCY_SPEED_MIN

def devices_in_radius(center_lat, center_lon, devices_dict, radius_km):
    """
    devices_dict: {device_id: {'lat': lat, 'lon': lon, ...}}
    Returns a list of device_ids within the radius.
    """
    nearby = []
    for d_id, data in devices_dict.items():
        if 'lat' in data and 'lon' in data:
            dist = haversine_distance(center_lat, center_lon, data['lat'], data['lon'])
            if dist <= radius_km:
                nearby.append(d_id)
    return nearby
