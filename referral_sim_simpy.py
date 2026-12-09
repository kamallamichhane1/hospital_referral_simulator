"""SimPy engine for the referral simulator.

Only the event loop is replaced. Random streams (make_streams), decision rules
(Sim.choose / Sim.est_free) and metrics (Sim.metrics) are inherited unchanged
from referral_sim_core, so results match the heap engine (see test_simpy_engine.py).
"""
import numpy as np
import simpy
from referral_sim_core import *


class SimPySim(Sim):
    def _area_to(self, d, ti, now):
        """Integrate occupancy up to `now` (post-warmup only), as in the heap engine."""
        if now >= self.W:
            self.area[d][ti] += self.occ[d][ti] * (now - max(self.last[d][ti], self.W))
        self.last[d][ti] = now

    # ---- processes ------------------------------------------------------
    def _discharge(self, env, d, ti, los):
        yield env.timeout(los)
        self._area_to(d, ti, env.now)
        self.occ[d][ti] -= 1

    def _referral(self, env, pid):
        cfg, st = self.cfg, self.st
        yield env.timeout(self.t0[pid] - env.now)
        ti = self.ptype[pid]
        tracked = False
        node = st["porig"][pid]
        d, tt = self.choose(pid, node, env.now)
        if d < 0:
            self.outcome[pid] = 3; self.t_end[pid] = env.now + cfg.board_pen
            return
        self.road[pid] += tt
        if self.comply[pid] < cfg.compliance and self.S != "S0":
            tracked = True; self.intr[d][ti] += 1
        while True:
            yield env.timeout(tt)
            if tracked:
                self.intr[d][ti] -= 1
            if self.occ[d][ti] < CAP[d][ti]:
                self._area_to(d, ti, env.now)
                self.occ[d][ti] += 1
                if tracked:
                    self.inflt[d][ti] += 1
                self.outcome[pid] = 1 if self.nrej[pid] == 0 else 2
                self.t_end[pid] = env.now
                env.process(self._discharge(env, d, ti, self.los[pid]))
                return
            self.rej[pid] |= 1 << d
            self.nrej[pid] += 1
            if self.nrej[pid] >= cfg.max_rejects:
                self.outcome[pid] = 3; self.t_end[pid] = env.now + cfg.board_pen
                return
            d2, tt = self.choose(pid, NO + d, env.now)
            if d2 < 0:
                self.outcome[pid] = 3; self.t_end[pid] = env.now + cfg.board_pen
                return
            self.road[pid] += tt
            if tracked:
                self.intr[d2][ti] += 1
            d = d2

    def _direct(self, env, d, ti, times, loss):
        for t, ls in zip(times, loss):
            yield env.timeout(t - env.now)
            if self.occ[d][ti] < CAP[d][ti]:
                self._area_to(d, ti, env.now)
                self.occ[d][ti] += 1
                env.process(self._discharge(env, d, ti, ls))
            else:
                self.direct_loss += 1

    def _reporter(self, env, d, H):
        cfg, st = self.cfg, self.st
        N = cfg.N
        yield env.timeout(st["phase"][d] * N)
        slot = 0
        while env.now < H:
            if not (slot < len(st["rep_u"][d]) and st["rep_u"][d][slot] < cfg.p_miss):
                for ti in range(3):
                    c = CAP[d][ti]
                    if c:
                        v = c - self.occ[d][ti] + cfg.bias * c
                        self.rep_free[d][ti] = int(min(max(round(v), 0), c))
                self.rep_time[d] = env.now
                for ti in range(3):
                    self.inflt[d][ti] = 0
            slot += 1
            yield env.timeout(N)

    def _probe(self, env, t, pool, h):
        """Training-data probe: log features now, label after h hours."""
        yield env.timeout(t - env.now)
        d, ti = pool
        c = CAP[d][ti]
        age = env.now - self.rep_time[d]
        row = feat_vec(self.rep_free[d][ti], age, h, self.intr[d][ti] + self.inflt[d][ti], c, (env.now + h) % 24, ti)
        k = len(self.logrows)
        self.logrows.append([row, None])
        yield env.timeout(h)
        self.logrows[k][1] = 1 if self.occ[d][ti] < CAP[d][ti] else 0

    # ---- run ------------------------------------------------------------
    def run(self):
        cfg, st = self.cfg, self.st
        H = cfg.horizon_days * 24.0
        self.W = W = cfg.warmup_days * 24.0
        m = st["m"]
        self.ptype, self.los, self.comply = st["ptype"], st["los"], st["comply"]
        self.t0 = st["times"]
        self.rej = [0] * m
        self.nrej = [0] * m
        self.t_end = [None] * m
        self.road = [0.0] * m
        self.outcome = [0] * m
        self.occ = [[0] * 3 for _ in range(ND)]
        self.intr = [[0] * 3 for _ in range(ND)]
        self.inflt = [[0] * 3 for _ in range(ND)]
        self.rep_free = [[CAP[d][ti] for ti in range(3)] for d in range(ND)]
        self.rep_time = [0.0] * ND
        self.last = [[0.0] * 3 for _ in range(ND)]
        self.area = [[0.0] * 3 for _ in range(ND)]
        self.direct_loss = 0

        env = simpy.Environment()
        for pid in range(m):
            env.process(self._referral(env, pid))
        for (d, ti, tts, lss) in st["direct"]:
            if tts:
                env.process(self._direct(env, d, ti, tts, lss))
        if cfg.N > 0 and self.S not in ("S0", "S1"):
            for d in range(ND):
                env.process(self._reporter(env, d, H))
        if self.log:
            r = st["r_prb"]
            tp = np.sort(r.random(int(H)) * H)
            pools = [(d, ti) for d in range(ND) for ti in range(3) if CAP[d][ti] > 0]
            ch = r.integers(len(pools), size=len(tp))
            hh = r.uniform(0.5, 12.0, size=len(tp))
            for t, c, h in zip(tp.tolist(), ch.tolist(), hh.tolist()):
                env.process(self._probe(env, t, pools[c], h))
        env.run()
        for d in range(ND):
            for ti in range(3):
                if CAP[d][ti] and H > self.last[d][ti]:
                    self.area[d][ti] += self.occ[d][ti] * (H - max(self.last[d][ti], W))
        return self.metrics(self.t0, self.t_end, self.road, self.outcome, self.nrej, W, H, self.direct_loss)
