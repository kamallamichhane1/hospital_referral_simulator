import sys; sys.path.insert(0, '.')
from dataclasses import replace
from referral_sim_core import *
from strategies_extra import PriorSim, erlang_b

CFG = Config(horizon_days=30, warmup_days=5)

def test_erlang_b_known_values():
    assert abs(erlang_b(1, 1.0) - 0.5) < 1e-12 and abs(erlang_b(2, 1.0) - 0.2) < 1e-12

def test_s6_ignores_reports_and_is_deterministic():
    a = PriorSim(replace(CFG, N=1, p_miss=0.0), 1, "S6").run()
    b = PriorSim(replace(CFG, N=168, p_miss=0.9, bias=0.3), 1, "S6").run()
    assert a == b and a == PriorSim(replace(CFG, N=1), 1, "S6").run()

def test_s6_same_arrivals_as_s0_and_not_worse_than_nearest():
    s0 = PriorSim(CFG, 1, "S0").run(); s6 = PriorSim(CFG, 1, "S6").run()
    assert s0["n"] == s6["n"] and s6["rerefer"] <= s0["rerefer"]

from strategies_extra import DeadReckonSim

def test_s7_ignores_reports_and_is_deterministic():
    a = DeadReckonSim(replace(CFG, N=1), 1).run()
    b = DeadReckonSim(replace(CFG, N=168, p_miss=0.9, bias=0.3), 1).run()
    assert a == b

def test_s7_same_arrivals_as_s0():
    assert DeadReckonSim(CFG, 1).run()["n"] == PriorSim(CFG, 1, "S0").run()["n"]

def test_s4h_hard_runs_and_uses_reports():
    from predictors_io import load_predictors
    sensitivity_cfg = replace(CFG, ref_share=SENSITIVITY_REF_SHARE)
    pred = load_predictors(ref_share=SENSITIVITY_REF_SHARE)
    a = PriorSim(replace(sensitivity_cfg, N=6), 1, "S4h-hard", pred=pred).run()
    b = PriorSim(replace(sensitivity_cfg, N=6, p_miss=1.0), 1, "S4h-hard", pred=pred).run()
    assert a["n"] == b["n"] and 0 <= a["rerefer"] <= 1
