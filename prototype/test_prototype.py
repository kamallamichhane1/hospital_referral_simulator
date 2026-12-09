import sys, os, tempfile, random
os.environ["DATABASE_URL"] = os.environ.get("TEST_DATABASE_URL", f"sqlite:///{tempfile.mkdtemp()}/t.db")
HERE = os.path.dirname(__file__)
sys.path.insert(0, HERE); sys.path.insert(0, os.path.join(HERE, '..'))
from fastapi.testclient import TestClient
from referral_sim_core import *
import recommender, api


def test_recommender_matches_simulator_choice():
    """Same decision as Sim.choose (S3) on random states -> evaluated rule == served rule."""
    rnd = random.Random(0)
    cfg = Config(N=6, compliance=0.8)
    for _ in range(300):
        ti, o = rnd.randrange(3), rnd.randrange(NO)
        sim = Sim(cfg, 1, "S3")
        sim.ptype, sim.comply, sim.rej = [ti], [0.0], [0]
        sim.rep_free = [[rnd.randint(0, CAP[d][t]) for t in range(3)] for d in range(ND)]
        sim.intr = [[rnd.randint(0, 3) for t in range(3)] for d in range(ND)]
        sim.inflt = [[rnd.randint(0, 3) for t in range(3)] for d in range(ND)]
        sim.rep_time = [0.0] * ND
        d_sim, _ = sim.choose(0, o, 10.0)
        rep = {d: sim.rep_free[d][ti] for d in range(ND)}
        fl = {d: sim.intr[d][ti] + sim.inflt[d][ti] for d in range(ND)}
        ranked = recommender.rank(list(recommender.NEEDS)[ti], o, rep, fl)
        assert all(row["reason"] for row in ranked)
        best = ranked[0]["dest"]
        assert best == d_sim


def test_reason_text_explains_capacity_and_penalty():
    assert "no free bed estimated" in recommender.reason_text(0)
    assert "+48 h penalty" in recommender.reason_text(0)
    assert recommender.reason_text(1) == "about 1 free bed estimated"
    assert recommender.reason_text(2) == "about 2 free beds estimated"


def test_api_flow():
    with TestClient(api.app) as c:
        fac = c.get("/facilities").json(); assert len(fac) == 8
        ok = c.post("/capacity-updates", json=dict(facility_id=0, free=dict(general=100, icu=2, obstetric=5)))
        assert ok.status_code == 201
        bad = c.post("/capacity-updates", json=dict(facility_id=0, free=dict(general=9999, icu=0, obstetric=0)))
        assert bad.status_code == 422                                     # more free than staffed
        assert c.post("/recommend", json=dict(need="bogus", origin="Gorkha")).status_code == 422
        r = c.post("/recommend", json=dict(need="icu", origin="Gorkha")).json()
        assert r and all(x["name"] and x["reason"] for x in r) and r == sorted(r, key=lambda x: x["score"])
        ref = c.post("/referrals", json=dict(need="icu", origin="Gorkha", facility_id=r[0]["dest"]))
        assert ref.status_code == 201 and ref.json()["resourceType"] == "ServiceRequest"
        assert c.get("/fhir/Location/0").json()["resourceType"] == "Location"
        r2 = c.post("/recommend", json=dict(need="icu", origin="Gorkha", rejected=[r[0]["dest"]])).json()
        assert r[0]["dest"] not in [x["dest"] for x in r2]


def test_rank_db_equals_core_rank_on_synthetic_network():
    from recommender import rank, rank_db
    facs = [dict(id=i, name=d[0], lat=d[1], lon=d[2], beds=dict(general=d[3][0], icu=d[3][1], obstetric=d[3][2])) for i, d in enumerate(DESTS)]
    rnd = random.Random(1)
    for _ in range(100):
        need, o = rnd.choice(list(recommender.NEEDS)), rnd.randrange(NO)
        ti = recommender.NEEDS[need]
        rep = {d: rnd.randint(0, CAP[d][ti]) for d in range(ND)}; fl = {d: rnd.randint(0, 3) for d in range(ND)}
        a = rank(need, o, rep, fl); b = rank_db(need, (ORIGINS[o][1], ORIGINS[o][2]), facs, rep, fl)
        assert [x["dest"] for x in a] == [x["dest"] for x in b]


def test_s3_soft_rank_db_matches_simulator_choice():
    rnd = random.Random(2)
    cfg = Config(N=6, compliance=0.8)
    sim = Sim(cfg, 2, "S3-soft")
    ti, origin, now = 0, 3, 5.0
    sim.ptype, sim.comply, sim.rej = [ti], [0.0], [0]
    sim.rep_free = [[rnd.randint(0, CAP[d][t]) for t in range(3)] for d in range(ND)]
    sim.intr = [[rnd.randint(0, 3) for t in range(3)] for d in range(ND)]
    sim.inflt = [[rnd.randint(0, 3) for t in range(3)] for d in range(ND)]
    sim.rep_time = [0.0] * ND
    expected, _ = sim.choose(0, origin, now)

    facilities = [
        dict(id=i, name=d[0], lat=d[1], lon=d[2],
             beds=dict(general=d[3][0], icu=d[3][1], obstetric=d[3][2]))
        for i, d in enumerate(DESTS)
    ]
    reported = {d: sim.rep_free[d][ti] for d in range(ND)}
    inflight = {d: sim.intr[d][ti] + sim.inflt[d][ti] for d in range(ND)}
    ranked = recommender.rank_db(
        "general", (ORIGINS[origin][1], ORIGINS[origin][2]), facilities,
        reported, inflight, cfg=cfg, strategy="S3-soft",
    )
    assert ranked[0]["dest"] == expected


def test_s4h_rank_db_matches_simulator_choice():
    class FakeBooster:
        def predict_proba(self, rows):
            free_fraction = rows[0][5]
            probability = min(0.95, max(0.05, 0.15 + 0.8 * free_fraction))
            return [[1.0 - probability, probability]]

    class FakePredictor:
        def __init__(self):
            self.hgb = FakeBooster()
            self._memo = {}

    rnd = random.Random(3)
    cfg = Config(N=6, compliance=0.8)
    predictor = FakePredictor()
    sim = Sim(cfg, 3, "S4h", pred=predictor)
    ti, origin, now = 0, 3, 5.0
    sim.ptype, sim.comply, sim.rej = [ti], [0.0], [0]
    sim.rep_free = [[rnd.randint(0, CAP[d][t]) for t in range(3)] for d in range(ND)]
    sim.intr = [[rnd.randint(0, 3) for t in range(3)] for d in range(ND)]
    sim.inflt = [[rnd.randint(0, 3) for t in range(3)] for d in range(ND)]
    sim.rep_time = [0.0] * ND
    expected, _ = sim.choose(0, origin, now)

    facilities = [
        dict(id=i, name=d[0], lat=d[1], lon=d[2],
             beds=dict(general=d[3][0], icu=d[3][1], obstetric=d[3][2]))
        for i, d in enumerate(DESTS)
    ]
    reported = {d: sim.rep_free[d][ti] for d in range(ND)}
    inflight = {d: sim.intr[d][ti] + sim.inflt[d][ti] for d in range(ND)}
    ranked = recommender.rank_db(
        "general", (ORIGINS[origin][1], ORIGINS[origin][2]), facilities,
        reported, inflight, cfg=cfg, strategy="S4h", report_ages={d: now for d in range(ND)},
        predictor=predictor, hour_of_day=now,
    )
    assert ranked[0]["dest"] == expected
    assert "probability" in ranked[0]["reason"]


def test_api_accepts_s4h_strategy_with_loaded_model():
    class FakeBooster:
        def predict_proba(self, rows):
            return [[0.4, 0.6]]

    class FakePredictor:
        def __init__(self):
            self.hgb = FakeBooster()
            self._memo = {}

    previous = api._forecast_predictor
    api._forecast_predictor = FakePredictor()
    try:
        with TestClient(api.app) as client:
            response = client.post(
                "/recommend",
                json=dict(need="general", origin="Gorkha", strategy="S4h"),
            )
        assert response.status_code == 200
        assert response.json() and "estimated probability" in response.json()[0]["reason"]
    finally:
        api._forecast_predictor = previous


def test_nearby_and_osrm_matrix_parse():
    import routing
    with TestClient(api.app) as c:
        r = c.get("/facilities/nearby", params=dict(lat=28.21, lon=83.99, km=10)).json()
        assert r and r[0]["km"] <= 10
    class R:
        def raise_for_status(self): pass
        def json(self): return {"durations": [[3600.0, 7200.0]]}
    m = routing.osrm_table("http://x", [("A", 28.0, 84.0)], [("H1", 28.1, 84.1), ("H2", 28.2, 84.2)], get=lambda *a, **k: R())
    assert m == {("A", "H1"): 1.0, ("A", "H2"): 2.0}


def test_origins_state_and_reason():
    """Dashboard contract: origins, latest facility reports, and recommendation explanations."""
    with TestClient(api.app) as c:
        origins = c.get("/origins").json()
        assert [item["name"] for item in origins] == [item[0] for item in ORIGINS]
        assert all("lat" in item and "lon" in item for item in origins)
        posted = c.post(
            "/capacity-updates",
            json=dict(facility_id=1, free=dict(general=7, icu=0, obstetric=1)),
        )
        assert posted.status_code == 201
        facility = next(item for item in c.get("/facilities").json() if item["id"] == 1)
        assert facility["free"]["general"] == 7
        assert 0 <= facility["reported_age_h"] < 0.05
        recommendations = c.post(
            "/recommend",
            json=dict(need="general", origin=ORIGINS[0][0]),
        ).json()
        assert recommendations and all(item["reason"] for item in recommendations)
