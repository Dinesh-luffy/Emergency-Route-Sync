import pytest
import os
from cloud.geospatial_engine import haversine_distance, calculate_bearing, heading_deviation, is_emergency_velocity
from cloud.hospital_registry import HospitalRegistry

def test_haversine():
    # Hyd to Secunderabad roughly
    dist = haversine_distance(17.3850, 78.4867, 17.4399, 78.4983)
    assert dist > 1.0 and dist < 10.0

def test_heading_deviation():
    assert heading_deviation(10, 20) == 10
    assert heading_deviation(350, 10) == 20
    assert heading_deviation(90, 270) == 180

def test_emergency_velocity():
    assert is_emergency_velocity(65, 'urban') == True
    assert is_emergency_velocity(50, 'urban') == False
    assert is_emergency_velocity(95, 'highway') == True

def test_hospital_registry_fallback():
    reg = HospitalRegistry("dummy_cache.json")
    reg.get_fallback_hospitals()
    assert len(reg.hospitals) == 3
    
    # Test heading toward
    # Apollo is at 17.4239, 78.4116
    # Let's say we are directly south of it at 17.4000, 78.4116
    # Heading North (0 deg) should be toward it.
    is_toward, hosp, dev = reg.is_heading_toward_hospital(17.4000, 78.4116, 0.0)
    assert is_toward == True
    assert dev < 5.0

    # If we head South (180 deg), it should be false
    is_toward_south, _, _ = reg.is_heading_toward_hospital(17.4000, 78.4116, 180.0)
    assert is_toward_south == False
