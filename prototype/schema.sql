-- PostgreSQL + PostGIS schema (used by docker-compose; local runs use SQLite via SQLAlchemy create_all)
CREATE EXTENSION IF NOT EXISTS postgis;
CREATE TABLE IF NOT EXISTS facility (
  id SERIAL PRIMARY KEY, name TEXT UNIQUE NOT NULL, lat DOUBLE PRECISION, lon DOUBLE PRECISION,
  beds JSON NOT NULL, source TEXT DEFAULT 'ASSUMED',
  geom geography(Point,4326) GENERATED ALWAYS AS (ST_SetSRID(ST_MakePoint(lon, lat),4326)::geography) STORED);
CREATE INDEX IF NOT EXISTS facility_geom_idx ON facility USING GIST (geom);
CREATE TABLE IF NOT EXISTS capacity_update (
  id SERIAL PRIMARY KEY, facility_id INT REFERENCES facility(id), ts TIMESTAMP DEFAULT now(),
  reported_at TIMESTAMP, free JSON NOT NULL);
CREATE INDEX IF NOT EXISTS capacity_update_idx ON capacity_update (facility_id, ts DESC);
CREATE TABLE IF NOT EXISTS referral (
  id SERIAL PRIMARY KEY, created TIMESTAMP DEFAULT now(), need TEXT, origin TEXT,
  facility_id INT REFERENCES facility(id), status TEXT DEFAULT 'active');
