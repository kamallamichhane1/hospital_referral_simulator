"""Persistence (SQLAlchemy). DATABASE_URL: sqlite for local runs, postgresql+psycopg2 (PostGIS) in docker."""
import os, datetime as dt
from sqlalchemy import create_engine, Column, Integer, Float, String, DateTime, ForeignKey, JSON
from sqlalchemy.orm import declarative_base, sessionmaker

URL = os.environ.get("DATABASE_URL", "sqlite:///./prototype.db")
engine = create_engine(URL, connect_args={"check_same_thread": False} if URL.startswith("sqlite") else {})
Session = sessionmaker(engine, expire_on_commit=False)
Base = declarative_base()


def _utcnow():
    """Current UTC time as a naive datetime for the timezone-less database columns."""
    return dt.datetime.now(dt.timezone.utc).replace(tzinfo=None)


class Facility(Base):
    __tablename__ = "facility"
    id = Column(Integer, primary_key=True)
    name = Column(String, unique=True)
    lat = Column(Float); lon = Column(Float)
    beds = Column(JSON)                      # {"general": n, "icu": n, "obstetric": n}  staffed capacity
    source = Column(String, default="ASSUMED")


class CapacityUpdate(Base):                  # full history is retained (plan s3.5)
    __tablename__ = "capacity_update"
    id = Column(Integer, primary_key=True)
    facility_id = Column(Integer, ForeignKey("facility.id"), index=True)
    ts = Column(DateTime, default=_utcnow, index=True)      # server receipt time
    reported_at = Column(DateTime)
    free = Column(JSON)


class Referral(Base):
    __tablename__ = "referral"
    id = Column(Integer, primary_key=True)
    created = Column(DateTime, default=_utcnow)
    need = Column(String); origin = Column(String)
    facility_id = Column(Integer, ForeignKey("facility.id"))
    status = Column(String, default="active")      # active | accepted | rejected


def init():
    Base.metadata.create_all(engine)
