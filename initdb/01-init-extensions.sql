-- Emergency Route Sync - PostGIS Initialization
-- This runs automatically when the PostGIS container starts

-- Enable PostGIS extension
CREATE EXTENSION IF NOT EXISTS postgis;
CREATE EXTENSION IF NOT EXISTS postgis_topology;
CREATE EXTENSION IF NOT EXISTS fuzzystrmatch;
CREATE EXTENSION IF NOT EXISTS postgis_tiger_geocoder;

-- Create schema for our application
CREATE SCHEMA IF NOT EXISTS ers;

-- Set search path
ALTER DATABASE emergency_route_sync SET search_path TO ers, public;

-- Grant permissions
GRANT ALL ON SCHEMA ers TO ers_user;
GRANT ALL ON SCHEMA public TO ers_user;