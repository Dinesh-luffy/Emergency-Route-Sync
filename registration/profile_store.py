"""
profile_store.py — SQLite-backed Medical Profile Storage

Stores registered medical profiles for civilian SOS verification.
A valid medical registration significantly boosts SOS trust scores.
"""

import os
import json
import sqlite3
import time
from datetime import datetime, timezone

DB_DIR = os.path.join(os.path.dirname(__file__), "..", "data")
DB_PATH = os.path.join(DB_DIR, "profiles.db")


class ProfileStore:
    """
    SQLite-backed store for vehicle/driver medical profiles.
    
    Each profile links a vehicle_id to:
    - Owner name and contact
    - Medical conditions (e.g., pregnancy, cardiac risk)
    - Emergency contacts
    - Preferred hospitals
    - Registration timestamp and expiry
    """

    def __init__(self, db_path=None):
        self.db_path = db_path or DB_PATH
        os.makedirs(os.path.dirname(self.db_path), exist_ok=True)
        self._init_db()

    def _init_db(self):
        """Create tables if they don't exist."""
        with sqlite3.connect(self.db_path) as conn:
            conn.execute("""
                CREATE TABLE IF NOT EXISTS medical_profiles (
                    vehicle_id TEXT PRIMARY KEY,
                    owner_name TEXT NOT NULL,
                    contact_phone TEXT,
                    medical_conditions TEXT,
                    emergency_contacts TEXT,
                    preferred_hospitals TEXT,
                    blood_type TEXT,
                    created_at REAL NOT NULL,
                    expires_at REAL,
                    is_active INTEGER DEFAULT 1
                )
            """)
            conn.execute("""
                CREATE TABLE IF NOT EXISTS sos_history (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    vehicle_id TEXT NOT NULL,
                    timestamp REAL NOT NULL,
                    sos_type TEXT,
                    was_genuine INTEGER,
                    arrived_at_hospital INTEGER,
                    hospital_name TEXT,
                    response_time_sec REAL,
                    notes TEXT,
                    FOREIGN KEY (vehicle_id) REFERENCES medical_profiles(vehicle_id)
                )
            """)
            conn.commit()

    def register_profile(self, vehicle_id, owner_name, contact_phone=None,
                         medical_conditions=None, emergency_contacts=None,
                         preferred_hospitals=None, blood_type=None,
                         validity_days=365):
        """
        Register or update a medical profile for a vehicle.
        
        Args:
            vehicle_id: Unique vehicle identifier
            owner_name: Owner's name
            contact_phone: Contact number
            medical_conditions: List of conditions (e.g., ["pregnancy", "cardiac"])
            emergency_contacts: List of dicts with name/phone
            preferred_hospitals: List of hospital names/IDs
            blood_type: Blood type string
            validity_days: Profile validity in days (default 1 year)
        
        Returns:
            dict with registration details
        """
        now = time.time()
        expires = now + (validity_days * 86400) if validity_days else None

        with sqlite3.connect(self.db_path) as conn:
            conn.execute("""
                INSERT OR REPLACE INTO medical_profiles 
                (vehicle_id, owner_name, contact_phone, medical_conditions,
                 emergency_contacts, preferred_hospitals, blood_type,
                 created_at, expires_at, is_active)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, 1)
            """, (
                vehicle_id,
                owner_name,
                contact_phone,
                json.dumps(medical_conditions or []),
                json.dumps(emergency_contacts or []),
                json.dumps(preferred_hospitals or []),
                blood_type,
                now,
                expires
            ))
            conn.commit()

        return {
            "vehicle_id": vehicle_id,
            "owner_name": owner_name,
            "registered_at": datetime.fromtimestamp(now, tz=timezone.utc).isoformat(),
            "expires_at": datetime.fromtimestamp(expires, tz=timezone.utc).isoformat() if expires else None,
            "status": "active"
        }

    def get_profile(self, vehicle_id):
        """Retrieve a medical profile. Returns None if not found or expired."""
        with sqlite3.connect(self.db_path) as conn:
            conn.row_factory = sqlite3.Row
            row = conn.execute(
                "SELECT * FROM medical_profiles WHERE vehicle_id = ?",
                (vehicle_id,)
            ).fetchone()

        if not row:
            return None

        profile = dict(row)
        # Deserialize JSON fields
        for field in ['medical_conditions', 'emergency_contacts', 'preferred_hospitals']:
            try:
                profile[field] = json.loads(profile[field]) if profile[field] else []
            except (json.JSONDecodeError, TypeError):
                profile[field] = []

        # Check expiry
        if profile.get('expires_at') and profile['expires_at'] < time.time():
            profile['is_active'] = 0
            profile['status'] = 'expired'
        else:
            profile['status'] = 'active' if profile['is_active'] else 'deactivated'

        return profile

    def has_active_registration(self, vehicle_id):
        """
        Quick check: does this vehicle have an active, non-expired medical registration?
        This is used by the SOS Trust Scorer as the `registration_match` feature.
        
        Returns:
            bool: True if active registration exists
        """
        profile = self.get_profile(vehicle_id)
        if not profile:
            return False
        return profile['is_active'] == 1 and profile.get('status') == 'active'

    def has_matching_condition(self, vehicle_id, claimed_condition):
        """
        Check if the vehicle's registered medical conditions match the claimed
        emergency type. E.g., claiming "labor" when registered with "pregnancy".
        
        Returns:
            (bool, float): (match_found, relevance_score 0-1)
        """
        profile = self.get_profile(vehicle_id)
        if not profile or not profile.get('medical_conditions'):
            return False, 0.0

        conditions = profile['medical_conditions']
        
        # Condition matching rules
        condition_map = {
            "labor": ["pregnancy", "high_risk_pregnancy", "obstetric"],
            "cardiac": ["cardiac", "heart_disease", "arrhythmia", "angina"],
            "respiratory": ["asthma", "copd", "respiratory"],
            "allergic": ["anaphylaxis", "severe_allergy", "allergy"],
            "diabetic": ["diabetes", "diabetic_emergency"],
            "seizure": ["epilepsy", "seizure_disorder"],
            "trauma": [],  # Any condition matches trauma (universal)
            "general": [],  # General SOS always matches
        }

        claimed_lower = claimed_condition.lower() if claimed_condition else "general"
        matching_conditions = condition_map.get(claimed_lower, [])

        # Trauma and general always get a base match
        if claimed_lower in ("trauma", "general"):
            return True, 0.5

        for cond in conditions:
            if cond.lower() in matching_conditions or claimed_lower in cond.lower():
                return True, 1.0

        return False, 0.0

    def record_sos_event(self, vehicle_id, sos_type="general", was_genuine=None,
                         arrived_at_hospital=None, hospital_name=None,
                         response_time_sec=None, notes=None):
        """Record an SOS event for trust score tracking."""
        with sqlite3.connect(self.db_path) as conn:
            conn.execute("""
                INSERT INTO sos_history 
                (vehicle_id, timestamp, sos_type, was_genuine, arrived_at_hospital,
                 hospital_name, response_time_sec, notes)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?)
            """, (
                vehicle_id, time.time(), sos_type, was_genuine,
                arrived_at_hospital, hospital_name, response_time_sec, notes
            ))
            conn.commit()

    def get_sos_history(self, vehicle_id, days=30):
        """Get SOS history for a vehicle within the last N days."""
        cutoff = time.time() - (days * 86400)
        with sqlite3.connect(self.db_path) as conn:
            conn.row_factory = sqlite3.Row
            rows = conn.execute(
                "SELECT * FROM sos_history WHERE vehicle_id = ? AND timestamp > ? ORDER BY timestamp DESC",
                (vehicle_id, cutoff)
            ).fetchall()
        return [dict(r) for r in rows]

    def get_sos_count(self, vehicle_id, days=30):
        """Count SOS events in the last N days."""
        return len(self.get_sos_history(vehicle_id, days))

    def deactivate_profile(self, vehicle_id):
        """Deactivate a medical profile (soft delete)."""
        with sqlite3.connect(self.db_path) as conn:
            conn.execute(
                "UPDATE medical_profiles SET is_active = 0 WHERE vehicle_id = ?",
                (vehicle_id,)
            )
            conn.commit()

    def list_active_profiles(self):
        """List all active profiles."""
        now = time.time()
        with sqlite3.connect(self.db_path) as conn:
            conn.row_factory = sqlite3.Row
            rows = conn.execute(
                "SELECT vehicle_id, owner_name, medical_conditions, created_at FROM medical_profiles WHERE is_active = 1 AND (expires_at IS NULL OR expires_at > ?)",
                (now,)
            ).fetchall()
        results = []
        for r in rows:
            d = dict(r)
            try:
                d['medical_conditions'] = json.loads(d['medical_conditions']) if d['medical_conditions'] else []
            except (json.JSONDecodeError, TypeError):
                d['medical_conditions'] = []
            results.append(d)
        return results
