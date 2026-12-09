"""Recommender used by the API. Ranking formula is the simulator's S3 rule (stale report minus in-flight
patients, hard penalty when the estimate is below 1+reserve); test_prototype.py asserts it picks the same
hospital as Sim.choose, so what is evaluated is what is served."""
import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))
from referral_sim_core import (
    Config,
    TYPES,
    TIDX,
    CAP,
    ORIGINS,
    DESTS,
    NO,
    ND,
    BASE_TT,
    PROVIDERS,
    forecast_free_probability,
)

CFG = Config()
NEEDS = {"general": 0, "icu": 1, "obstetric": 2}


def reason_text(est, cfg=CFG):
    """Explain the availability estimate and any full-capacity penalty."""
    if est < 1 + cfg.reserve:
        return f"no free bed estimated: +{cfg.pen:g} h penalty"
    return f"about {int(est)} free bed{'s' if int(est) != 1 else ''} estimated"


def travel_hours(origin_idx, dest_idx, cfg=CFG):
    return BASE_TT[origin_idx][NO + dest_idx] * cfg.k_inflate + cfg.comm_delay_min / 60.0


def rank(need, origin_idx, reported_free, in_flight, rejected=(), cfg=CFG, node=None):
    """reported_free/in_flight: dict {dest_idx: int} for the requested bed type. Returns best-first list."""
    ti = NEEDS[need]
    node = origin_idx if node is None else node          # node: origin index, or NO+dest after a rejection
    out = []
    for d in PROVIDERS[TYPES[ti]]:
        if d in rejected:
            continue
        tt = BASE_TT[node][NO + d] * cfg.k_inflate + cfg.comm_delay_min / 60.0
        est = reported_free.get(d, CAP[d][ti]) - in_flight.get(d, 0)
        score = tt + (cfg.pen if est < 1 + cfg.reserve else 0.0)
        out.append(dict(dest=d, name=DESTS[d][0], travel_h=round(tt, 2), est_free=est, score=round(score, 3),
                        reason=reason_text(est, cfg)))
    return sorted(out, key=lambda r: (r["score"], r["dest"]))


# ---- database-driven ranking (same score as rank(); facilities come from the DB, not the core arrays) -------------
from referral_sim_core import _hav, DETOUR, SPEED


def haversine_hours(o_xy, d_xy):
    """Default road-time estimate: great-circle x terrain factor / mean speed (before k_inflate and comms delay)."""
    return _hav(o_xy, d_xy) * DETOUR / SPEED


def rank_db(
    need,
    origin_xy,
    facilities,
    reported,
    inflight,
    rejected=(),
    cfg=CFG,
    travel_fn=haversine_hours,
    strategy="S3",
    report_ages=None,
    predictor=None,
    hour_of_day=0.0,
):
    """Rank DB facilities with S3, S3-soft, or the S4h forecast score."""
    if strategy not in ("S3", "S3-soft", "S4h"):
        raise ValueError(f"unsupported recommendation strategy: {strategy}")
    if strategy == "S4h" and predictor is None:
        raise ValueError("S4h requires a loaded forecaster")
    report_ages = report_ages or {}
    ti = NEEDS[need]
    out = []
    for f in facilities:
        if f["id"] in rejected or f["beds"].get(need, 0) <= 0:
            continue
        tt = travel_fn(origin_xy, (f["lat"], f["lon"])) * cfg.k_inflate + cfg.comm_delay_min / 60.0
        est = reported.get(f["id"], f["beds"][need]) - inflight.get(f["id"], 0)
        if strategy == "S3":
            score = tt + (cfg.pen if est < 1 + cfg.reserve else 0.0)
            reason = reason_text(est, cfg)
        elif strategy == "S3-soft":
            free_share = min(1.0, max(0.0, est / f["beds"][need]))
            score = tt + cfg.pen * (1.0 - free_share)
            reason = f"{free_share:.0%} of staffed capacity estimated free (soft score)"
        else:
            probability = forecast_free_probability(
                predictor,
                reported.get(f["id"], f["beds"][need]),
                report_ages.get(f["id"], 0.0),
                tt,
                inflight.get(f["id"], 0),
                f["beds"][need],
                (hour_of_day + tt) % 24,
                f["id"] * 3 + ti,
            )
            score = tt + cfg.pen * (1.0 - probability)
            reason = f"{probability:.0%} estimated probability of at least one free bed"
        out.append(dict(dest=f["id"], name=f["name"], travel_h=round(tt, 2), est_free=est, score=round(score, 3),
                        reason=reason))
    return sorted(out, key=lambda r: (r["score"], r["dest"]))
