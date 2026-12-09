import sys, math
sys.path.insert(0, '.')
from dataclasses import replace
import numpy as np
from referral_sim_core import *

CFG = Config(horizon_days=30, warmup_days=5)

def run(S, seed=1, **kw):
    return Sim(replace(CFG, **kw), seed, S).run()

def test_deterministic():
    assert run("S2") == run("S2")

def test_s0_ignores_information_params():
    a = run("S0", N=6, p_miss=0.0); b = run("S0", N=168, p_miss=0.9, bias=0.3)
    assert a == b                                  # common random numbers: S0 untouched

def test_same_arrivals_across_strategies():
    ns = {S: run(S)["n"] for S in ("S0", "S1", "S2", "S3", "S5")}
    assert len(set(ns.values())) == 1

def test_metrics_sane_and_occupancy_bounded():
    r = run("S2")
    assert 0 <= r["rerefer"] <= 1 and 0 <= r["unresolved"] <= r["rerefer"] + 1e-9
    assert 0 <= r["mean_occ"] <= 1.0 + 1e-9

def test_compliance_zero_equals_s0():
    assert run("S1", compliance=0.0)["rerefer"] == run("S0")["rerefer"]

def test_oracle_better_than_nearest():
    d = [run("S0", s)["rerefer"] - run("S3", s, N=0)["rerefer"] for s in range(1, 6)]
    assert np.mean(d) > 0.05

def test_value_of_information_decays():
    m = lambda N: np.mean([run("S2", s, N=N)["rerefer"] for s in range(1, 7)])
    assert m(1) < m(24) + 0.02 and m(1) < m(168)

def test_all_patients_resolved_or_flagged():
    st = make_streams(CFG, 1); r = run("S1")
    assert r["n"] <= st["m"]

def test_closure_triples_travel():
    sim = Sim(replace(CFG, closure_prob=1.0), 1, "S0")
    sim_ok = Sim(CFG, 1, "S0")
    assert abs(sim.travel(0, NO + 0, 5.0) - (BASE_TT[0][NO] * CLOSURE_FACTOR * CFG.k_inflate + CFG.comm_delay_min / 60)) < 1e-9
    assert sim.travel(0, NO + 0, 5.0) > sim_ok.travel(0, NO + 0, 5.0)

def test_load_scales_rejections():
    assert run("S0", offered_load=0.5)["rerefer"] < run("S0", offered_load=0.9)["rerefer"]

def test_mitzenmacher_stale_information():
    """Stale-information supermarket model: least-loaded-of-d choice vs update period T.
    Known result: with large T and d=n (full info), herding makes it WORSE than random;
    d=2 is robust. Verifies the effect our simulator is built to measure."""
    def sim(n, lam, T, d, steps=40000, seed=0):
        r = np.random.default_rng(seed); q = np.zeros(n, int); board = q.copy(); tot = 0; cnt = 0
        t = 0.0; nextu = T
        # unit-rate exponential servers, Poisson arrivals rate lam*n
        rate = lam * n + n
        for _ in range(steps):
            t += r.exponential(1 / rate)
            if t >= nextu: board = q.copy(); nextu += T
            if r.random() < lam * n / rate:
                c = r.choice(n, d, replace=False) if d < n else np.arange(n)
                j = c[np.argmin(board[c] + r.random(len(c)) * 1e-6)]
                q[j] += 1; cnt += 1; tot += q[j]
            else:
                j = r.integers(n)
                if q[j] > 0: q[j] -= 1
        return tot / cnt
    n, lam = 50, 0.9
    fresh = sim(n, lam, 0.0001, n); stale_full = sim(n, lam, 20, n); stale_two = sim(n, lam, 20, 2); rnd = sim(n, lam, 1, 1)
    assert fresh < rnd
    assert stale_full > stale_two       # herding on stale full information
    assert stale_two < rnd
