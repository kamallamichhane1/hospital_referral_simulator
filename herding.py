"""Herding index. Among first-choice referral decisions grouped into WINDOW-hour windows (windows with at
least MIN_N decisions), the mean share of decisions that go to the single most-chosen hospital.
Herding on stale information shows up as a higher index than under S0 (nearest) and S3 live."""
import numpy as np
from referral_sim_core import *
from referral_sim_simpy import SimPySim

WINDOW, MIN_N = 6.0, 8


def herd_index(times, dests, window=WINDOW, min_n=MIN_N):
    times, dests = np.asarray(times), np.asarray(dests)
    if len(times) == 0:
        return float("nan")
    shares = []
    for w in np.unique((times // window).astype(int)):
        d = dests[(times // window).astype(int) == w]
        if len(d) >= min_n:
            shares.append(np.bincount(d).max() / len(d))
    return float(np.mean(shares)) if shares else float("nan")


class HerdSim(SimPySim):
    """Records (time, destination) of every first-choice decision made after warm-up."""
    def run(self):
        self.dec_t, self.dec_d = [], []
        out = super().run()
        out["herd"] = herd_index(self.dec_t, self.dec_d)
        return out

    def choose(self, pid, node, now):
        d, tt = super().choose(pid, node, now)
        if node < NO and d >= 0 and now >= self.cfg.warmup_days * 24.0:
            self.dec_t.append(now); self.dec_d.append(d)
        return d, tt
