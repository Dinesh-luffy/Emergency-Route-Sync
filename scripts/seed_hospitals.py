#!/usr/bin/env python3
"""
Hospital Seeding Script - Imports hospitals from OpenStreetMap for Indian cities.

Run after database migrations: python scripts/seed_hospitals.py
"""
import asyncio
import logging
import sys
from pathlib import Path

# Add project root to path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import overpy
from sqlalchemy import text
from sqlalchemy.ext.asyncio import create_async_engine, AsyncSession
from sqlalchemy.orm import sessionmaker

from app.core.config import settings
from app.models.database_models import Hospital

logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")
logger = logging.getLogger(__name__)

# Major Indian cities to seed
CITIES = [
    "Hyderabad, India",
    "Delhi, India",
    "Mumbai, India",
    "Bangalore, India",
    "Chennai, India",
    "Kolkata, India",
    "Pune, India",
    "Ahmedabad, India",
]

# Fallback hospitals if OSM fails
FALLBACK_HOSPITALS = {
    "Hyderabad, India": [
        {"name": "Apollo Hospitals Jubilee Hills", "lat": 17.4239, "lon": 78.4116, "type": "general", "trauma": True, "cardiac": True, "maternity": True},
        {"name": "Care Hospitals Banjara Hills", "lat": 17.4156, "lon": 78.4483, "type": "general", "trauma": True, "cardiac": True, "maternity": False},
        {"name": "Yashoda Hospitals Somajiguda", "lat": 17.4265, "lon": 78.4597, "type": "general", "trauma": True, "cardiac": True, "maternity": True},
        {"name": "Continental Hospital Gachibowli", "lat": 17.4453, "lon": 78.3489, "type": "general", "trauma": True, "cardiac": True, "maternity": True},
        {"name": "KIMS Hospitals Kondapur", "lat": 17.4621, "lon": 78.3548, "type": "general", "trauma": True, "cardiac": False, "maternity": True},
    ],
    "Delhi, India": [
        {"name": "AIIMS New Delhi", "lat": 28.5672, "lon": 77.2100, "type": "general", "trauma": True, "cardiac": True, "maternity": True},
        {"name": "Apollo Hospitals Delhi", "lat": 28.5562, "lon": 77.2567, "type": "general", "trauma": True, "cardiac": True, "maternity": True},
        {"name": "Max Super Speciality Saket", "lat": 28.5245, "lon": 77.2066, "type": "general", "trauma": True, "cardiac": True, "maternity": True},
        {"name": "Fortis Escorts Heart Institute", "lat": 28.5502, "lon": 77.2583, "type": "cardiac", "trauma": False, "cardiac": True, "maternity": False},
    ],
    "Mumbai, India": [
        {"name": "Tata Memorial Hospital", "lat": 19.0176, "lon": 72.8562, "type": "general", "trauma": False, "cardiac": False, "maternity": False},
        {"name": "Kokilaben Dhirubhai Ambani Hospital", "lat": 19.1273, "lon": 72.8274, "type": "general", "trauma": True, "cardiac": True, "maternity": True},
        {"name": "Lilavati Hospital", "lat": 19.0596, "lon": 72.8295, "type": "general", "trauma": True, "cardiac": True, "maternity": True},
        {"name": "Hinduja Hospital Mahim", "lat": 19.0390, "lon": 72.8378, "type": "general", "trauma": True, "cardiac": True, "maternity": True},
    ],
    "Bangalore, India": [
        {"name": "Manipal Hospital Old Airport Road", "lat": 12.9456, "lon": 77.6412, "type": "general", "trauma": True, "cardiac": True, "maternity": True},
        {"name": "Apollo Hospitals Bannerghatta", "lat": 12.8972, "lon": 77.5923, "type": "general", "trauma": True, "cardiac": True, "maternity": True},
        {"name": "Fortis Hospital Cunningham Road", "lat": 12.9833, "lon": 77.5933, "type": "general", "trauma": True, "cardiac": True, "maternity": True},
        {"name": "Narayana Health City", "lat": 12.8810, "lon": 77.5987, "type": "cardiac", "trauma": False, "cardiac": True, "maternity": False},
    ],
    "Chennai, India": [
        {"name": "Apollo Hospitals Greams Road", "lat": 13.0604, "lon": 80.2496, "type": "general", "trauma": True, "cardiac": True, "maternity": True},
        {"name": "Fortis Malar Hospital", "lat": 13.0067, "lon": 80.2206, "type": "general", "trauma": True, "cardiac": True, "maternity": True},
        {"name": "MIOT International", "lat": 12.9789, "lon": 80.1658, "type": "general", "trauma": True, "cardiac": True, "maternity": True},
    ],
    "Kolkata, India": [
        {"name": "Apollo Gleneagles Kolkata", "lat": 22.5333, "lon": 88.3917, "type": "general", "trauma": True, "cardiac": True, "maternity": True},
        {"name": "Fortis Hospital Anandapur", "lat": 22.4856, "lon": 88.4231, "type": "general", "trauma": True, "cardiac": True, "maternity": True},
        {"name": "AMRI Hospital Dhakuria", "lat": 22.5037, "lon": 88.3639, "type": "general", "trauma": True, "cardiac": True, "maternity": False},
    ],
    "Pune, India": [
        {"name": "Ruby Hall Clinic", "lat": 18.5289, "lon": 73.8845, "type": "general", "trauma": True, "cardiac": True, "maternity": True},
        {"name": "Jehangir Hospital", "lat": 18.5312, "lon": 73.8832, "type": "general", "trauma": True, "cardiac": True, "maternity": True},
        {"name": "Sahyadri Hospital Hadapsar", "lat": 18.5089, "lon": 73.9260, "type": "general", "trauma": True, "cardiac": True, "maternity": True},
    ],
    "Ahmedabad, India": [
        {"name": "Apollo Hospitals Gandhinagar", "lat": 23.2230, "lon": 72.6509, "type": "general", "trauma": True, "cardiac": True, "maternity": True},
        {"name": "Sterling Hospital Ahmedabad", "lat": 23.0395, "lon": 72.5622, "type": "general", "trauma": True, "cardiac": True, "maternity": True},
        {"name": "Zydus Hospital", "lat": 23.0445, "lon": 72.5723, "type": "general", "trauma": True, "cardiac": False, "maternity": True},
    ],
}


async def query_osm_hospitals(city_name: str) -> list:
    """Query OpenStreetMap Overpass API for hospitals in a city."""
    logger.info(f"Querying OSM for hospitals in '{city_name}'...")
    api = overpy.Overpass()

    city_search = city_name.split(",")[0]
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

        for node in result.nodes:
            name = node.tags.get("name", "Unknown Hospital")
            hospitals.append({
                "name": name,
                "lat": float(node.lat),
                "lon": float(node.lon),
                "type": node.tags.get("healthcare:speciality", "general"),
                "trauma": "emergency" in node.tags.get("healthcare:speciality", "").lower(),
                "cardiac": "cardiology" in node.tags.get("healthcare:speciality", "").lower(),
                "maternity": "maternity" in node.tags.get("healthcare:speciality", "").lower(),
            })

        for way in result.ways:
            name = way.tags.get("name", "Unknown Hospital")
            hospitals.append({
                "name": name,
                "lat": float(way.center_lat),
                "lon": float(way.center_lon),
                "type": way.tags.get("healthcare:speciality", "general"),
                "trauma": "emergency" in way.tags.get("healthcare:speciality", "").lower(),
                "cardiac": "cardiology" in way.tags.get("healthcare:speciality", "").lower(),
                "maternity": "maternity" in way.tags.get("healthcare:speciality", "").lower(),
            })

        logger.info(f"OSM returned {len(hospitals)} hospitals for {city_name}")
        return hospitals

    except Exception as e:
        logger.error(f"OSM query failed for {city_name}: {e}")
        return []


async def seed_hospitals():
    """Main seeding function."""
    # Create async engine
    engine = create_async_engine(settings.DATABASE_URL, echo=False)
    async_session = sessionmaker(engine, class_=AsyncSession, expire_on_commit=False)

    logger.info("Starting hospital seeding...")

    async with async_session() as session:
        # Check if already seeded
        result = await session.execute(text("SELECT COUNT(*) FROM ers.hospitals"))
        count = result.scalar()
        if count > 0:
            logger.info(f"Hospitals already seeded ({count} found). Skipping.")
            return

        all_hospitals = []

        # Try OSM first for each city
        for city in CITIES:
            osm_hospitals = await query_osm_hospitals(city)
            if osm_hospitals:
                for h in osm_hospitals:
                    h["city"] = city
                all_hospitals.extend(osm_hospitals)
            else:
                # Use fallback
                logger.info(f"Using fallback hospitals for {city}")
                for h in FALLBACK_HOSPITALS.get(city, []):
                    h["city"] = city
                    all_hospitals.append(h)

        # Deduplicate by name + location (within 100m)
        unique_hospitals = []
        seen = set()
        for h in all_hospitals:
            key = (h["name"], round(h["lat"], 4), round(h["lon"], 4))
            if key not in seen:
                seen.add(key)
                unique_hospitals.append(h)

        logger.info(f"Inserting {len(unique_hospitals)} unique hospitals...")

        # Insert into database
        for h in unique_hospitals:
            hospital = Hospital(
                external_id=f"osm_{hash(h['name'] + str(h['lat']))}",
                name=h["name"],
                lat=h["lat"],
                lon=h["lon"],
                hospital_type=h.get("type", "general"),
                has_er=True,
                has_trauma_center=h.get("trauma", False),
                has_cardiac_unit=h.get("cardiac", False),
                has_maternity=h.get("maternity", False),
                accepts_ambulance=True,
                is_active=True,
            )
            session.add(hospital)

        await session.commit()
        logger.info(f"Successfully seeded {len(unique_hospitals)} hospitals!")

    await engine.dispose()


async def verify_seeding():
    """Verify the seeding worked."""
    engine = create_async_engine(settings.DATABASE_URL, echo=False)
    async_session = sessionmaker(engine, class_=AsyncSession, expire_on_commit=False)

    async with async_session() as session:
        result = await session.execute(text("""
            SELECT name, lat, lon, hospital_type, has_trauma_center, has_cardiac_unit, has_maternity
            FROM ers.hospitals ORDER BY name
        """))
        for row in result.all():
            logger.info(f"  {row.name}: ({row.lat:.6f}, {row.lon:.6f}) | type={row.hospital_type} | trauma={row.has_trauma_center} cardiac={row.has_cardiac_unit} maternity={row.has_maternity}")

    await engine.dispose()


if __name__ == "__main__":
    asyncio.run(seed_hospitals())
    asyncio.run(verify_seeding())