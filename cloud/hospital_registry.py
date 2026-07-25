import os
import json
import overpy
from cloud.geospatial_engine import haversine_distance, calculate_bearing, heading_deviation

class HospitalRegistry:
    def __init__(self, cache_file="hospitals_cache.json"):
        # We store the cache inside the cloud module dir
        self.cache_file = os.path.join(os.path.dirname(__file__), cache_file)
        self.hospitals = [] # List of dicts: {'id': id, 'name': name, 'lat': lat, 'lon': lon}

    def load_from_json(self):
        """Load hospitals from local JSON cache."""
        if os.path.exists(self.cache_file):
            try:
                with open(self.cache_file, 'r', encoding='utf-8') as f:
                    self.hospitals = json.load(f)
                print(f"[HospitalRegistry] Loaded {len(self.hospitals)} hospitals from cache.")
                return True
            except Exception as e:
                print(f"[HospitalRegistry] Error loading cache: {e}")
        return False

    def save_to_json(self):
        """Save current hospitals to local JSON cache."""
        try:
            with open(self.cache_file, 'w', encoding='utf-8') as f:
                json.dump(self.hospitals, f, indent=4)
            print(f"[HospitalRegistry] Saved {len(self.hospitals)} hospitals to cache.")
        except Exception as e:
            print(f"[HospitalRegistry] Error saving cache: {e}")

    def load_from_osm(self, city_name="Hyderabad, India"):
        """
        Queries OpenStreetMap Overpass API for hospitals in a given city.
        Caches the result locally.
        """
        print(f"[HospitalRegistry] Querying OSM for hospitals in '{city_name}'... (This may take a moment)")
        api = overpy.Overpass()
        
        # Overpass QL query to find hospitals in the given area
        # We use a broad searchArea to capture nodes, ways, and relations tagged as amenity=hospital
        city_search = city_name.split(',')[0]
        query = f"""
        area[name~"{city_search}", i]->.searchArea;
        (
          node["amenity"="hospital"](area.searchArea);
          way["amenity"="hospital"](area.searchArea);
          relation["amenity"="hospital"](area.searchArea);
        );
        out center;
        """
        
        try:
            result = api.query(query)
            hospitals = []
            
            # Nodes are singular points
            for node in result.nodes:
                name = node.tags.get("name", "Unknown Hospital")
                hospitals.append({"id": f"node_{node.id}", "name": name, "lat": float(node.lat), "lon": float(node.lon)})
                
            # Ways are polygons (buildings), we use their center
            for way in result.ways:
                name = way.tags.get("name", "Unknown Hospital")
                hospitals.append({"id": f"way_{way.id}", "name": name, "lat": float(way.center_lat), "lon": float(way.center_lon)})
                
            if hospitals:
                self.hospitals = hospitals
                self.save_to_json()
                return True
            else:
                print("[HospitalRegistry] OSM returned zero hospitals.")
                return False
        except Exception as e:
            print(f"[HospitalRegistry] Error querying OSM: {e}")
            return False

    def get_fallback_hospitals(self):
        """Load a hardcoded set of hospitals if OSM and Cache fail."""
        self.hospitals = [
            {"id": "h1", "name": "Apollo Hospitals Jubilee Hills", "lat": 17.4239, "lon": 78.4116},
            {"id": "h2", "name": "Care Hospitals Banjara Hills", "lat": 17.4156, "lon": 78.4483},
            {"id": "h3", "name": "Yashoda Hospitals Somajiguda", "lat": 17.4265, "lon": 78.4597}
        ]
        print("[HospitalRegistry] Loaded fallback hospitals.")

    def initialize(self, city_name="Hyderabad, India"):
        """Main entry point to populate the registry."""
        if not self.load_from_json():
            if not self.load_from_osm(city_name):
                self.get_fallback_hospitals()

    def find_nearest(self, lat, lon, n=3):
        """Returns the n nearest hospitals with distance and bearing."""
        if not self.hospitals:
            return []
            
        results = []
        for h in self.hospitals:
            dist = haversine_distance(lat, lon, h['lat'], h['lon'])
            bearing = calculate_bearing(lat, lon, h['lat'], h['lon'])
            results.append({
                'hospital': h,
                'distance_km': dist,
                'bearing_deg': bearing
            })
            
        # Sort by distance
        results.sort(key=lambda x: x['distance_km'])
        return results[:n]

    def is_heading_toward_hospital(self, lat, lon, heading_deg, threshold_angle=30.0):
        """
        Checks if the given heading is directed toward the nearest hospital.
        Returns: (is_heading_toward: bool, closest_hospital: dict, deviation: float)
        """
        nearest = self.find_nearest(lat, lon, n=1)
        if not nearest:
            return False, None, 180.0
            
        target = nearest[0]
        dev = heading_deviation(heading_deg, target['bearing_deg'])
        
        return (dev <= threshold_angle), target['hospital'], dev
