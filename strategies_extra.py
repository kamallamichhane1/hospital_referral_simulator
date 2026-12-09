"""Extra strategies.

S4h-hard = LightGBM forecast with S3's hard-threshold scoring (separates forecasting from the scoring rule).
S3-soft = S3's report-based free-bed estimate with a continuous free-capacity fraction score, no forecaster.
S6 = static-prior baseline: NO capacity reports and no in-flight tracking. Each hospital pool is scored by
P(at least one bed free) from an Erlang-B loss model at the configured offered load, using the same soft rule
as S4g/S4h (score = travel + pen * (1 - P_free)). It separates 'knowing the network layout' from
'knowing today's capacity'. Implementation: runs as S4g internally (same scoring branch), est_free overridden.
"""
import math
from referral_sim_core import *
from referral_sim_simpy import SimPySim


def erlang_b(c, A):
    b = 1.0
    for k in range(1, c + 1):
        b = A * b / (k + A * b)
    return b


class PriorSim(SimPySim):
    def __init__(self, cfg, seed, strategy, pred=None, **kw):
        self.label = strategy
        self.tau = kw.pop("tau", 0.5)
        alias = {"S6": "S4g", "S4h-hard": "S3"}.get(strategy, strategy)
        super().__init__(cfg, seed, alias, pred=pred, **kw)
        self._prior = {(d, ti): 1.0 - erlang_b(CAP[d][ti], cfg.offered_load * CAP[d][ti])
                       for d in range(ND) for ti in range(3) if CAP[d][ti] > 0}

    def est_free(self, d, ti, now, tt):
        if self.label == "S6":
            return self._prior[(d, ti)]
        if self.label == "S4h-hard":                   # LightGBM probability, but scored with S3's hard-threshold rule
            self.S = "S4h"
            try:
                p = super().est_free(d, ti, now, tt)
            finally:
                self.S = "S3"
            return p / self.tau                        # est < 1 + reserve  <=>  P(free) < tau (reserve = 0)
        return super().est_free(d, ti, now, tt)


class DeadReckonSim(PriorSim):
    """S7 = dead reckoning from the recommender's OWN referral log; no hospital reports at all.

    Estimated occupancy of a pool = offered_load * capacity (static mean) + (decayed count of patients this
    system admitted there - their long-run expected count). Counts decay with the pool's mean length of stay.
    Patients who ignore the recommendation and direct admissions are invisible to it. Same hard-threshold rule
    as S2/S3, so S3 - S7 isolates the value of hospital reports (not of the scoring rule).
    Runs as S3 internally with N=0 (no reporter processes); est_free overridden.
    """
    def __init__(self, cfg, seed, strategy="S7", pred=None, **kw):
        from dataclasses import replace
        super().__init__(replace(cfg, N=0), seed, "S3", pred=pred, **kw)
        self.label = "S7"
        self._seen = {}; self._load = {}; self._t = {}

    def est_free(self, d, ti, now, tt):
        key = (d, ti)
        L = LOS_DAYS[TYPES[ti]] * 24.0 * self.cfg.los_scale
        total = self.inflt[d][ti]                      # cumulative: no reports ever reset it
        new = total - self._seen.get(key, 0)
        dt = now - self._t.get(key, 0.0)
        load = self._load.get(key, 0.0) * math.exp(-dt / L) + new
        self._seen[key], self._load[key], self._t[key] = total, load, now
        rate = total / max(now, 1.0)                   # own admissions per hour, learned online
        deviation = load - rate * L
        occ = self.cfg.offered_load * CAP[d][ti] + deviation + self.intr[d][ti]
        return CAP[d][ti] - occ
