import sys, os, tempfile
os.environ["DATABASE_URL"] = os.environ.get("TEST_DATABASE_URL", f"sqlite:///{tempfile.mkdtemp()}/f.db")
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, 'prototype')); sys.path.insert(0, HERE)
from fastapi.testclient import TestClient
from fhir.resources.R4B.location import Location
from fhir.resources.R4B.servicerequest import ServiceRequest
from fhir.resources.R4B.healthcareservice import HealthcareService
from fhir.resources.R4B.bundle import Bundle
import api


def test_fhir_resources_validate_against_r4b():
    with TestClient(api.app) as c:
        c.post("/capacity-updates", json=dict(facility_id=1, free=dict(general=5, icu=1, obstetric=2)))
        loc = Location.model_validate(c.get("/fhir/Location/1").json())
        assert loc.name and any("free-beds-icu" in e.url for e in loc.extension)
        Bundle.model_validate(c.get("/fhir/Location").json())
        HealthcareService.model_validate(c.get("/fhir/HealthcareService/1").json())
        sr = c.post("/referrals", json=dict(need="icu", origin="Gorkha", facility_id=1)).json()
        ServiceRequest.model_validate(sr)
