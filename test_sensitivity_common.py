import sys; sys.path.insert(0, '.')
from dataclasses import replace
import referral_sim_core as core
from referral_sim_core import Config
from referral_sim_simpy import SimPySim
from sensitivity_common import bed_scale, make_cfg

def test_bed_scale_restores_and_holds_demand_constant():
    before = [r[:] for r in core.CAP]
    base = replace(Config(), horizon_days=20, warmup_days=3)
    n1 = SimPySim(make_cfg(base, 1.0, 0.7), 1, "S0").run()["n"]
    with bed_scale(0.5):
        assert core.CAP[0][0] == round(before[0][0] * 0.5)
        n2 = SimPySim(make_cfg(base, 0.5, 0.7), 1, "S0").run()["n"]
    assert core.CAP == before
    assert abs(n1 - n2) / n1 < 0.1          # same absolute referral demand (up to rounding of bed counts)
