import sys
sys.path.insert(0, '.')
from dataclasses import replace
from referral_sim_core import *
from referral_sim_simpy import SimPySim

CFG = Config(horizon_days=30, warmup_days=5)


def both(S, seed=1, **kw):
    cfg = replace(CFG, **kw)
    return Sim(cfg, seed, S).run(), SimPySim(cfg, seed, S).run()


def close(a, b, tol=1e-6):
    assert a.keys() == b.keys()
    for k in a:
        assert abs(a[k] - b[k]) <= tol * max(1.0, abs(a[k])), (k, a[k], b[k])


def test_engines_match_all_strategies():
    for S, kw in [("S0", {}), ("S1", {}), ("S2", {}), ("S3", {}), ("S3", {"N": 0}), ("S5", {}), ("S2", {"p_miss": 0.3})]:
        close(*both(S, **kw))


def test_engines_match_with_closures():
    close(*both("S3", closure_prob=0.1))
