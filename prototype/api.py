"""Referral API (FastAPI + Pydantic). Run: uvicorn api:app --app-dir prototype   (or python start.py)
Facilities come from the database (synthetic seed, or the register via load_register.py)."""
import sys, os, math, datetime as dt
from contextlib import asynccontextmanager
sys.path.insert(0, os.path.dirname(__file__))
from typing import Optional, List
from fastapi import FastAPI, HTTPException, Query
from pydantic import BaseModel, Field, model_validator
from sqlalchemy import text
import store, seed, recommender, routing
from recommender import NEEDS
from referral_sim_core import ORIGINS, _hav
from predictors_io import load_predictors

@asynccontextmanager
async def lifespan(_app):
    seed.seed()
    yield


app = FastAPI(title="Gandaki referral recommender (prototype, synthetic data)", lifespan=lifespan)
ORIGIN_XY = {o[0]: (o[1], o[2]) for o in ORIGINS}
FHIR = "http://example.org/fhir/StructureDefinition/"
_forecast_predictor = None


class FreeBeds(BaseModel):
    general: int = Field(ge=0); icu: int = Field(ge=0); obstetric: int = Field(ge=0)


class CapacityIn(BaseModel):
    facility_id: int
    reported_at: Optional[dt.datetime] = None
    free: FreeBeds


class RecommendIn(BaseModel):
    need: str
    origin: str
    strategy: str = "S3"
    rejected: List[int] = []
    from_facility: Optional[int] = None       # set after a rejection: re-referral starts from there

    @model_validator(mode="after")
    def _check(self):
        if self.need not in NEEDS:
            raise ValueError(f"need must be one of {list(NEEDS)}")
        if self.origin not in ORIGIN_XY:
            raise ValueError("unknown origin")
        if self.strategy not in ("S3", "S3-soft", "S4h"):
            raise ValueError("strategy must be one of S3, S3-soft, S4h")
        return self


class ReferralIn(BaseModel):
    need: str
    origin: str
    facility_id: int


def _facs(s):
    return [dict(id=f.id, name=f.name, lat=f.lat, lon=f.lon, beds=f.beds, source=f.source)
            for f in s.query(store.Facility).order_by(store.Facility.id)]


def _facs_with_state(s):
    """Include the latest free-bed report and its age for each facility."""
    now = store._utcnow()
    facilities = []
    for facility in _facs(s):
        update = (
            s.query(store.CapacityUpdate)
            .filter_by(facility_id=facility["id"])
            .order_by(store.CapacityUpdate.ts.desc())
            .first()
        )
        facilities.append(
            dict(
                facility,
                free=update.free if update else None,
                reported_age_h=(
                    round((now - update.ts).total_seconds() / 3600.0, 2)
                    if update
                    else None
                ),
            )
        )
    return facilities


def _state(s, need):
    """Latest reports, report ages and in-flight referrals per facility, for one bed type."""
    reported, inflight = {}, {}
    report_ages = {}
    now = store._utcnow()
    for f in s.query(store.Facility).all():
        u = s.query(store.CapacityUpdate).filter_by(facility_id=f.id).order_by(store.CapacityUpdate.ts.desc()).first()
        if u:
            reported[f.id] = u.free[need]
            report_ages[f.id] = max(0.0, (now - u.ts).total_seconds() / 3600.0)
        since = u.ts if u else dt.datetime.min
        inflight[f.id] = s.query(store.Referral).filter(store.Referral.facility_id == f.id, store.Referral.need == need,
                                                        store.Referral.status == "active", store.Referral.created >= since).count()
    return reported, inflight, report_ages


@app.get("/health")
def health():
    return {"ok": True, "db": store.engine.dialect.name}


@app.get("/origins")
def origins():
    """Return referring places with their coordinates."""
    return [dict(name=name, lat=xy[0], lon=xy[1]) for name, xy in ORIGIN_XY.items()]


@app.get("/facilities")
def facilities():
    with store.Session() as s:
        return _facs_with_state(s)


@app.get("/facilities/nearby")
def nearby(lat: float, lon: float, km: float = Query(50, gt=0)):
    """Facilities within km of a point. PostGIS ST_DWithin on PostgreSQL; haversine fallback on SQLite."""
    with store.Session() as s:
        if store.engine.dialect.name == "postgresql":
            rows = s.execute(text("SELECT id, name, ST_Distance(geom, ST_MakePoint(:lon,:lat)::geography)/1000.0 AS km FROM facility "
                                  "WHERE ST_DWithin(geom, ST_MakePoint(:lon,:lat)::geography, :m) ORDER BY km"),
                             dict(lat=lat, lon=lon, m=km * 1000)).all()
            return [dict(id=r[0], name=r[1], km=round(r[2], 2)) for r in rows]
        out = [dict(id=f["id"], name=f["name"], km=round(_hav((lat, lon), (f["lat"], f["lon"])), 2)) for f in _facs(s)]
        return sorted([o for o in out if o["km"] <= km], key=lambda o: o["km"])


@app.post("/capacity-updates", status_code=201)
def post_capacity(u: CapacityIn):
    with store.Session() as s:
        f = s.get(store.Facility, u.facility_id)
        if not f:
            raise HTTPException(404, "unknown facility")
        for k, v in u.free.model_dump().items():       # reject invalid updates (more free beds than staffed beds)
            if v > f.beds[k]:
                raise HTTPException(422, f"{k}: {v} free beds exceeds staffed capacity {f.beds[k]}")
        row = store.CapacityUpdate(facility_id=f.id, reported_at=u.reported_at, free=u.free.model_dump())
        s.add(row); s.commit()
        return {"id": row.id, "received": row.ts.isoformat()}


@app.post("/recommend")
def recommend(q: RecommendIn):
    with store.Session() as s:
        facs = _facs(s)
        reported, inflight, report_ages = _state(s, q.need)
    start = ORIGIN_XY[q.origin]
    if q.from_facility is not None:
        f0 = next((f for f in facs if f["id"] == q.from_facility), None)
        if f0:
            start = (f0["lat"], f0["lon"])
    matrix = routing.load_matrix()
    fn = recommender.haversine_hours
    if matrix:
        fn = routing.make_travel_fn(matrix, {v: k for k, v in ORIGIN_XY.items()}, {(f["lat"], f["lon"]): f["name"] for f in facs})
    predictor = None
    if q.strategy == "S4h":
        global _forecast_predictor
        if _forecast_predictor is None:
            try:
                _forecast_predictor = load_predictors()
            except FileNotFoundError as error:
                raise HTTPException(
                    503,
                    "S4h forecaster is not trained. Run `python train_forecaster.py` before selecting S4h.",
                ) from error
        predictor = _forecast_predictor
    nepal_time = dt.datetime.now(dt.timezone.utc) + dt.timedelta(hours=5, minutes=45)
    hour_of_day = nepal_time.hour + nepal_time.minute / 60.0 + nepal_time.second / 3600.0
    return recommender.rank_db(
        q.need,
        start,
        facs,
        reported,
        inflight,
        rejected=set(q.rejected),
        travel_fn=fn,
        strategy=q.strategy,
        report_ages=report_ages,
        predictor=predictor,
        hour_of_day=hour_of_day,
    )


@app.post("/referrals", status_code=201)
def create_referral(r: ReferralIn):
    with store.Session() as s:
        if not s.get(store.Facility, r.facility_id):
            raise HTTPException(404, "unknown facility")
        row = store.Referral(need=r.need, origin=r.origin, facility_id=r.facility_id)
        s.add(row); s.commit()
        return fhir_service_request(row)


@app.post("/referrals/{rid}/outcome")
def outcome(rid: int, accepted: bool):
    with store.Session() as s:
        row = s.get(store.Referral, rid)
        if not row:
            raise HTTPException(404)
        row.status = "accepted" if accepted else "rejected"; s.commit()
        return {"id": rid, "status": row.status}


# ---- FHIR R4-shaped views (checked with fhir.resources R4B in test_fhir.py; SANER profile not validated) -------------
def fhir_service_request(r):
    return {"resourceType": "ServiceRequest", "id": str(r.id), "status": "active" if r.status == "active" else "completed",
            "intent": "order", "code": {"text": f"{r.need} bed referral"},
            "subject": {"display": "anonymous (no patient data stored)"},
            "requester": {"display": r.origin}, "locationReference": [{"reference": f"Location/{r.facility_id}"}]}


def _location(f, u):
    loc = {"resourceType": "Location", "id": str(f.id), "status": "active", "name": f.name, "mode": "instance",
           "physicalType": {"coding": [{"system": "http://terminology.hl7.org/CodeSystem/location-physical-type", "code": "bu"}]},
           "position": {"longitude": f.lon, "latitude": f.lat},
           "extension": [{"url": FHIR + f"staffed-beds-{k}", "valueInteger": int(v)} for k, v in f.beds.items()]}
    if u:
        loc["extension"] += [{"url": FHIR + f"free-beds-{k}", "valueInteger": int(v)} for k, v in u.free.items()]
    return loc


@app.get("/fhir/Location/{fid}")
def fhir_location(fid: int):
    with store.Session() as s:
        f = s.get(store.Facility, fid)
        if not f:
            raise HTTPException(404)
        u = s.query(store.CapacityUpdate).filter_by(facility_id=fid).order_by(store.CapacityUpdate.ts.desc()).first()
        return _location(f, u)


@app.get("/fhir/Location")
def fhir_locations():
    with store.Session() as s:
        ents = []
        for f in s.query(store.Facility).order_by(store.Facility.id):
            u = s.query(store.CapacityUpdate).filter_by(facility_id=f.id).order_by(store.CapacityUpdate.ts.desc()).first()
            ents.append({"resource": _location(f, u)})
        return {"resourceType": "Bundle", "type": "searchset", "total": len(ents), "entry": ents}


@app.get("/fhir/HealthcareService/{fid}")
def fhir_service(fid: int):
    with store.Session() as s:
        f = s.get(store.Facility, fid)
        if not f:
            raise HTTPException(404)
        names = {"general": "General inpatient", "icu": "Intensive care", "obstetric": "Obstetric inpatient"}
        return {"resourceType": "HealthcareService", "id": str(f.id), "active": True,
                "location": [{"reference": f"Location/{f.id}"}], "name": f"{f.name} inpatient services",
                "type": [{"text": names[k]} for k, v in f.beds.items() if v > 0]}
