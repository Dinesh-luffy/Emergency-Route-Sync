import pytest
import time
from arbitration.priority import PriorityTier, EmergencyRequest
from arbitration.aging import AgingScheduler
from arbitration.conflict_resolver import ConflictResolver

def test_priority_scores_by_tier():
    """Verify that lower tier number (higher priority class) leads to higher base score."""
    req_t1 = EmergencyRequest("r1", "v1", PriorityTier.TIER_1_AMBULANCE, time.time(), 1.0, ["edge1"], "N", 10.0, severity=5.0)
    req_t2 = EmergencyRequest("r2", "v2", PriorityTier.TIER_2_CIVILIAN_CRASH, time.time(), 1.0, ["edge1"], "N", 10.0)
    req_t3 = EmergencyRequest("r3", "v3", PriorityTier.TIER_3_CIVILIAN_SOS, time.time(), 1.0, ["edge1"], "N", 10.0)
    
    # T1 score (Base 10000 + 1000 + 250 = 11250)
    # T2 score (Base 8000 + 1000 = 9000)
    # T3 score (Base 6000 + 1000 = 7000)
    assert req_t1.get_priority_score() > req_t2.get_priority_score()
    assert req_t2.get_priority_score() > req_t3.get_priority_score()

def test_confidence_and_severity_scoring():
    """Verify confidence and severity affect priority scores within the same tier."""
    # Within Tier 1: higher severity wins
    req_t1_low_sev = EmergencyRequest("r1", "v1", PriorityTier.TIER_1_AMBULANCE, time.time(), 1.0, ["edge1"], "N", 10.0, severity=1.0)
    req_t1_high_sev = EmergencyRequest("r2", "v2", PriorityTier.TIER_1_AMBULANCE, time.time(), 1.0, ["edge1"], "N", 10.0, severity=9.0)
    assert req_t1_high_sev.get_priority_score() > req_t1_low_sev.get_priority_score()
    
    # Within Tier 2: higher confidence wins
    req_t2_low_conf = EmergencyRequest("r3", "v3", PriorityTier.TIER_2_CIVILIAN_CRASH, time.time(), 0.2, ["edge1"], "N", 10.0)
    req_t2_high_conf = EmergencyRequest("r4", "v4", PriorityTier.TIER_2_CIVILIAN_CRASH, time.time(), 0.9, ["edge1"], "N", 10.0)
    assert req_t2_high_conf.get_priority_score() > req_t2_low_conf.get_priority_score()

def test_aging_increments_score():
    """Verify that waiting increments wait_time and priority score."""
    req = EmergencyRequest("r1", "v1", PriorityTier.TIER_3_CIVILIAN_SOS, time.time(), 0.8, ["edge1"], "N", 10.0)
    scheduler = AgingScheduler(aging_factor=5.0)
    
    initial_score = req.get_priority_score(scheduler.aging_factor)
    
    # Update wait times by 10 seconds
    scheduler.update_wait_times([req], dt=10.0)
    assert req.wait_time_seconds == 10.0
    
    new_score = req.get_priority_score(scheduler.aging_factor)
    # 10s * 5.0 points/sec = 50 points increase
    assert new_score == initial_score + 50.0

def test_non_overlapping_routes_compatible():
    """Verify that requests on different roads do not conflict."""
    req1 = EmergencyRequest("r1", "v1", PriorityTier.TIER_2_CIVILIAN_CRASH, time.time(), 1.0, ["road_north"], "N", 10.0)
    req2 = EmergencyRequest("r2", "v2", PriorityTier.TIER_2_CIVILIAN_CRASH, time.time(), 1.0, ["road_east"], "E", 10.0)
    
    resolver = ConflictResolver()
    assert resolver.are_compatible(req1, req2) is True

def test_same_direction_compatible():
    """Verify that requests approaching from the same direction can merge (compatible)."""
    req1 = EmergencyRequest("r1", "v1", PriorityTier.TIER_2_CIVILIAN_CRASH, time.time(), 1.0, ["junction_center"], "N", 10.0)
    req2 = EmergencyRequest("r2", "v2", PriorityTier.TIER_3_CIVILIAN_SOS, time.time(), 0.8, ["junction_center"], "N", 20.0)
    
    resolver = ConflictResolver()
    # Share spatial path and direction is N -> compatible
    assert resolver.are_compatible(req1, req2) is True

def test_conflict_resolution_tier_wins():
    """Verify that in a conflicting intersection, higher priority class wins."""
    # N and E approaches conflict
    req_crash = EmergencyRequest("r1", "v_crash", PriorityTier.TIER_2_CIVILIAN_CRASH, time.time(), 0.9, ["junction_center"], "N", 5.0)
    req_sos = EmergencyRequest("r2", "v_sos", PriorityTier.TIER_3_CIVILIAN_SOS, time.time(), 0.9, ["junction_center"], "E", 5.0)
    
    resolver = ConflictResolver()
    scheduler = AgingScheduler()
    
    granted, delayed = resolver.resolve([req_crash, req_sos], scheduler)
    
    assert len(granted) == 1
    assert granted[0].vehicle_id == "v_crash"
    assert len(delayed) == 1
    assert delayed[0].vehicle_id == "v_sos"

def test_conflict_resolution_tiebreak_timestamp():
    """Verify that if scores are equal, the earlier request wins (FIFO)."""
    now = time.time()
    req_earlier = EmergencyRequest("r1", "v1", PriorityTier.TIER_2_CIVILIAN_CRASH, now - 10, 0.8, ["junction"], "N", 5.0)
    req_later = EmergencyRequest("r2", "v2", PriorityTier.TIER_2_CIVILIAN_CRASH, now, 0.8, ["junction"], "E", 5.0)
    
    resolver = ConflictResolver()
    scheduler = AgingScheduler()
    
    granted, delayed = resolver.resolve([req_earlier, req_later], scheduler)
    
    assert granted[0].vehicle_id == "v1"
    assert delayed[0].vehicle_id == "v2"

def test_starvation_prevention_via_aging():
    """Verify that a waiting low-priority request eventually wins over a new high-priority request."""
    now = time.time()
    # High-priority request (Tier 2, score = 8000 + 1000 = 9000)
    req_high = EmergencyRequest("r_high", "v_high", PriorityTier.TIER_2_CIVILIAN_CRASH, now, 1.0, ["junction"], "N", 5.0)
    
    # Low-priority request (Tier 3, base score = 6000 + 500 = 6500)
    req_low = EmergencyRequest("r_low", "v_low", PriorityTier.TIER_3_CIVILIAN_SOS, now - 600, 0.5, ["junction"], "E", 5.0)
    
    scheduler = AgingScheduler(aging_factor=10.0) # 10 points per second
    
    # Simulate low-priority request waiting for 300 seconds
    scheduler.update_wait_times([req_low], dt=300.0)
    
    # Low-priority request new score: 6500 + (300 * 10) = 9500 (which exceeds 9000!)
    resolver = ConflictResolver()
    granted, delayed = resolver.resolve([req_high, req_low], scheduler)
    
    assert granted[0].vehicle_id == "v_low"
    assert delayed[0].vehicle_id == "v_high"
