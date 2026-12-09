"""Event-driven referral simulator for Gandaki-shaped hospital network.

All network values are ASSUMED/illustrative (see README); the code is the
same module the prototype recommender imports for ranking logic.
"""
import math, heapq
import numpy as np
from dataclasses import dataclass, replace, fields

TYPES = ("G", "I", "O")          # general, ICU, obstetric
TIDX = {t: i for i, t in enumerate(TYPES)}
LOS_DAYS = {"G": 3.6, "I": 4.0, "O": 2.5}   # G from national mean 3.6; I, O assumed

# (name, lat, lon, referral weight)  -- approximate coordinates, ASSUMED
ORIGINS = [
    ("Jomsom (Mustang)", 28.78, 83.72, 0.05),
    ("Chame (Manang)", 28.55, 84.24, 0.02),
    ("Beni (Myagdi)", 28.35, 83.57, 0.15),
    ("Kusma (Parbat)", 28.22, 83.68, 0.15),
    ("Gorkha", 28.00, 84.63, 0.25),
    ("Besisahar (Lamjung)", 28.23, 84.38, 0.20),
    ("Burtibang (Baglung)", 28.40, 83.28, 0.18),
]
# (name, lat, lon, staffed beds per type G, I, O) -- beds ASSUMED from licensed x staffed share
DESTS = [
    ("PoAHS Pokhara", 28.21, 83.99, (300, 10, 40)),
    ("Manipal Pokhara", 28.20, 83.97, (350, 40, 40)),
    ("Gandaki Medical College", 28.23, 84.00, (250, 20, 30)),
    ("Dhaulagiri Baglung", 28.27, 83.59, (70, 4, 15)),
    ("Madhyabindu Nawalpur", 27.65, 84.12, (60, 0, 10)),
    ("Damauli Tanahun", 27.97, 84.28, (35, 0, 8)),
    ("Syangja Putlibazar", 28.10, 83.88, (40, 0, 8)),
    ("MCH Pokhara", 28.20, 83.98, (0, 0, 25)),
]
NO, ND = len(ORIGINS), len(DESTS)
NN = NO + ND
CAP = [list(d[3]) for d in DESTS]
PROVIDERS = {t: [d for d in range(ND) if CAP[d][TIDX[t]] > 0] for t in TYPES}
DETOUR, SPEED = 1.8, 25.0
CLOSURE_FACTOR = 3.0   # ASSUMED: closed link => detour/clearance triples travel time      # ASSUMED terrain factor and mean speed (km/h)
REGISTER_REF_SHARE = 0.10
SENSITIVITY_REF_SHARE = 0.40
REF_SHARES = (REGISTER_REF_SHARE, SENSITIVITY_REF_SHARE)


def _hav(a, b):
    R = 6371.0
    la1, lo1, la2, lo2 = map(math.radians, (a[0], a[1], b[0], b[1]))
    h = math.sin((la2 - la1) / 2) ** 2 + math.cos(la1) * math.cos(la2) * math.sin((lo2 - lo1) / 2) ** 2
    return 2 * R * math.asin(math.sqrt(h))


_pts = [(o[1], o[2]) for o in ORIGINS] + [(d[1], d[2]) for d in DESTS]
BASE_TT = [[(_hav(_pts[i], _pts[j]) * DETOUR / SPEED if i != j else 0.0) for j in range(NN)] for i in range(NN)]


@dataclass(frozen=True)
class Config:
    horizon_days: float = 60.0
    warmup_days: float = 10.0
    offered_load: float = 0.70     # a: offered load ratio per bed pool
    ref_share: float = REGISTER_REF_SHARE  # phi: register-base share of offered load that is referral traffic
    los_scale: float = 1.0
    cv_los: float = 1.0
    diurnal_amp: float = 0.30
    k_inflate: float = 1.30
    comm_delay_min: float = 30.0
    compliance: float = 0.80
    N: float = 6.0                 # reporting interval, hours; 0 = live
    p_miss: float = 0.0
    bias: float = 0.0              # additive, fraction of pool capacity
    top_k: int = 3
    closure_prob: float = 0.0      # per link-day
    pen: float = 48.0              # hours of penalty for an apparently full hospital
    max_rejects: int = 3
    reserve: float = 0.0           # safety margin: require est. free >= 1+reserve (S1,S2,S3,S5)
    board_pen: float = 12.0        # hours added when referral chain is unresolved


STREAM_KEYS = ("horizon_days", "offered_load", "ref_share", "los_scale", "cv_los", "diurnal_amp", "closure_prob")
_STREAM_CACHE = {}


def _lognorm_params(mean, cv):
    s2 = math.log(1 + cv * cv)
    return math.log(mean) - s2 / 2, math.sqrt(s2)


def make_streams(cfg, seed):
    key = (seed,) + tuple(getattr(cfg, k) for k in STREAM_KEYS)
    if key in _STREAM_CACHE:
        return _STREAM_CACHE[key]
    ss = np.random.SeedSequence(seed)
    r_ref, r_dir, r_rep, r_clo, r_cmp, r_prb = [np.random.default_rng(s) for s in ss.spawn(6)]
    H = cfg.horizon_days * 24.0
    a, phi = cfg.offered_load, cfg.ref_share
    Lh = {t: LOS_DAYS[t] * 24.0 * cfg.los_scale for t in TYPES}
    Bt = {t: sum(CAP[d][TIDX[t]] for d in range(ND)) for t in TYPES}
    lam = {t: phi * a * Bt[t] / Lh[t] for t in TYPES}
    Lam = sum(lam.values())
    amp = cfg.diurnal_amp
    n = r_ref.poisson(Lam * (1 + amp) * H)
    times = np.sort(r_ref.random(n) * H)
    keep = r_ref.random(n) < (1 + amp * np.sin(2 * np.pi * (times - 8) / 24)) / (1 + amp)
    times = times[keep]
    m = len(times)
    ptype = r_ref.choice(3, size=m, p=[lam[t] / Lam for t in TYPES])
    porig = r_ref.choice(NO, size=m, p=[o[3] for o in ORIGINS])
    los = np.empty(m)
    for ti, t in enumerate(TYPES):
        idx = np.where(ptype == ti)[0]
        mu, sg = _lognorm_params(Lh[t], cfg.cv_los)
        los[idx] = r_ref.lognormal(mu, sg, size=len(idx))
    comply = r_cmp.random(m)
    direct = []
    for d in range(ND):
        for ti, t in enumerate(TYPES):
            c = CAP[d][ti]
            if c == 0:
                continue
            mu_rate = (1 - phi) * a * c / Lh[t]
            k = r_dir.poisson(mu_rate * H)
            tt = np.sort(r_dir.random(k) * H)
            mu, sg = _lognorm_params(Lh[t], cfg.cv_los)
            ls = r_dir.lognormal(mu, sg, size=k)
            direct.append((d, ti, tt.tolist(), ls.tolist()))
    ndays = int(math.ceil(cfg.horizon_days)) + 2
    clo = r_clo.random((ndays, NN, NN)) < cfg.closure_prob
    clo = np.triu(clo, 1)
    clo = (clo | clo.transpose(0, 2, 1)).tolist() if cfg.closure_prob > 0 else None
    nslots = 800
    rep_u = r_rep.random((ND, nslots)).tolist()
    phase = r_rep.random(ND).tolist()
    probes = None
    st = dict(times=times.tolist(), ptype=ptype.tolist(), porig=porig.tolist(), los=los.tolist(),
              comply=comply.tolist(), direct=direct, clo=clo, rep_u=rep_u, phase=phase, r_prb=r_prb, m=m)
    if len(_STREAM_CACHE) > 80:
        _STREAM_CACHE.clear()
    _STREAM_CACHE[key] = st
    return st


class Predictors:
    """Forecast helpers learned from training simulations (see experiments)."""
    def __init__(self):
        self.fbar = None        # long-run mean free beds per pool
        self.lr = None          # (mean, scale, coef, intercept)
        self.hgb = None
        self._memo = {}


def feat_vec(rep, age, delta, adj, cap, hod, ti):
    frac = 1 - rep / cap
    ang = 2 * math.pi * hod / 24
    return [rep, age, delta, adj, cap, frac, math.sin(ang), math.cos(ang),
            1.0 if ti == 0 else 0.0, 1.0 if ti == 1 else 0.0, 1.0 if ti == 2 else 0.0]


def forecast_free_probability(pred, rep, age, delta, adj, cap, hod, pool_key):
    """Use the same half-hour and three-hour feature buckets for simulation and API forecasts."""
    key = (rep, int(age * 2), int(delta * 2), adj, pool_key, int(hod // 3))
    memo = pred._memo
    if key not in memo:
        features = feat_vec(
            rep,
            (key[1] + 0.5) / 2,
            (key[2] + 0.5) / 2,
            adj,
            cap,
            key[5] * 3 + 1.5,
            pool_key % 3,
        )
        memo[key] = float(pred.hgb.predict_proba([features])[0][1])
    return memo[key]


class Sim:
    def __init__(self, cfg, seed, strategy, pred=None, log=False, strat_seed=None):
        self.cfg, self.seed, self.S = cfg, seed, strategy
        self.st = make_streams(cfg, seed)
        self.pred = pred
        self.log = log
        self.rs = np.random.default_rng(10_000_000 + seed * 7 + (strat_seed or 0))
        self.logrows = []

    # ------------------------------------------------------------------
    def travel(self, i, j, now):
        clo = self.st["clo"]
        f = CLOSURE_FACTOR if (clo is not None and clo[min(int(now // 24), len(clo) - 1)][i][j]) else 1.0
        return BASE_TT[i][j] * f * self.cfg.k_inflate + self.cfg.comm_delay_min / 60.0

    def est_free(self, d, ti, now, tt):
        """Estimated usable free beds at arrival for strategy-specific information."""
        S = self.S
        if S == "S1" or (S in ("S2", "S5") and self.cfg.N == 0):
            return CAP[d][ti] - self.occ[d][ti]          # live, blind to in-flight patients
        if S in ("S3", "S3-soft") and self.cfg.N == 0:
            return CAP[d][ti] - self.occ[d][ti] - self.intr[d][ti]   # oracle: live + in-flight
        live0 = self.cfg.N == 0
        rep = CAP[d][ti] - self.occ[d][ti] if live0 else self.rep_free[d][ti]
        if S in ("S2", "S5", "S4p"):
            return rep
        adj = rep - self.intr[d][ti] - (0 if live0 else self.inflt[d][ti])
        if S in ("S3", "S3-soft"):
            return adj
        age = 0.0 if live0 else now - self.rep_time[d]
        if S == "S4a":
            L = LOS_DAYS[TYPES[ti]] * 24 * self.cfg.los_scale
            fb = self.pred.fbar[d][ti]
            e = fb + (adj - fb) * math.exp(-(age + tt) / L)
            return min(max(e, 0.0), CAP[d][ti])
        # S4g (logistic) / S4h (hist gradient boosting): return probability of >=1 free
        c = CAP[d][ti]
        a_adj = self.intr[d][ti] + (0 if live0 else self.inflt[d][ti])
        hod = (now + tt) % 24
        if S == "S4g":
            v = feat_vec(rep, age, tt, a_adj, c, hod, ti)
            mu, sc, w, b = self.pred.lr
            z = b + sum(((x - m) / s) * wi for x, m, s, wi in zip(v, mu, sc, w))
            return 1.0 / (1.0 + math.exp(-z))
        return forecast_free_probability(self.pred, rep, age, tt, a_adj, c, hod, d * 3 + ti)

    def choose(self, pid, node, now):
        S, cfg = self.S, self.cfg
        ti = self.ptype[pid]
        mask = self.rej[pid]
        cands = []
        for d in PROVIDERS[TYPES[ti]]:
            if (mask >> d) & 1:
                continue
            tt = self.travel(node, NO + d, now)
            if tt == math.inf:
                continue
            cands.append((tt, d))
        if not cands:
            return -1, 0.0
        nearest = min(cands)
        if S == "S0" or self.comply[pid] >= cfg.compliance:
            return nearest[1], nearest[0]
        if S in ("S3-soft", "S4a", "S4g", "S4h"):
            best = None
            for tt, d in cands:
                e = self.est_free(d, ti, now, tt)
                if S == "S3-soft":
                    p_free = min(1.0, max(0.0, e / CAP[d][ti]))
                    sc = tt + cfg.pen * (1 - p_free)
                elif S == "S4a":
                    sc = tt + cfg.pen * (1 - min(1.0, e))
                else:
                    sc = tt + cfg.pen * (1 - e)
                if best is None or sc < best[0]:
                    best = (sc, tt, d)
            return best[2], best[1]
        if S == "S5":
            feas = sorted((tt, d) for tt, d in cands if self.est_free(d, ti, now, tt) >= 1 + cfg.reserve)
            if feas:
                top = feas[:cfg.top_k]
                tt, d = top[int(self.rs.integers(len(top)))]
                return d, tt
            return nearest[1], nearest[0]
        best = None
        for tt, d in cands:
            e = self.est_free(d, ti, now, tt)
            sc = tt + (cfg.pen if e < 1 + cfg.reserve else 0.0)
            if best is None or sc < best[0]:
                best = (sc, tt, d)
        return best[2], best[1]

    # ------------------------------------------------------------------
    def run(self):
        cfg, st = self.cfg, self.st
        H = cfg.horizon_days * 24.0
        W = cfg.warmup_days * 24.0
        m = st["m"]
        self.ptype, self.los = st["ptype"], st["los"]
        self.comply = st["comply"]
        self.rej = [0] * m
        nrej = [0] * m
        t0 = st["times"]
        t_end = [None] * m
        road = [0.0] * m
        outcome = [0] * m
        self.occ = [[0] * 3 for _ in range(ND)]
        self.intr = [[0] * 3 for _ in range(ND)]
        self.inflt = [[0] * 3 for _ in range(ND)]
        self.rep_free = [[CAP[d][ti] for ti in range(3)] for d in range(ND)]
        self.rep_time = [0.0] * ND
        last = [[0.0] * 3 for _ in range(ND)]
        area = [[0.0] * 3 for _ in range(ND)]
        direct_loss = 0
        occ, intr, inflt = self.occ, self.intr, self.inflt
        tracked = [False] * m
        heap = []
        push, pop = heapq.heappush, heapq.heappop
        seq = 0
        for pid in range(m):
            heap.append((t0[pid], seq, 0, pid, 0)); seq += 1
        for (d, ti, tts, lss) in st["direct"]:
            for tt, ls in zip(tts, lss):
                heap.append((tt, seq, 3, d * 3 + ti, ls)); seq += 1
        N = cfg.N
        if N > 0 and self.S not in ("S0", "S1"):
            for d in range(ND):
                t = st["phase"][d] * N
                slot = 0
                while t < H:
                    heap.append((t, seq, 4, d, slot)); seq += 1
                    t += N; slot += 1
        if self.log:
            r = st["r_prb"]
            tp = np.sort(r.random(int(H)) * H)
            pools = [(d, ti) for d in range(ND) for ti in range(3) if CAP[d][ti] > 0]
            ch = r.integers(len(pools), size=len(tp))
            hh = r.uniform(0.5, 12.0, size=len(tp))
            for tpi, c, h in zip(tp.tolist(), ch.tolist(), hh.tolist()):
                heap.append((tpi, seq, 5, c, h)); seq += 1
        heapq.heapify(heap)
        pools_l = [(d, ti) for d in range(ND) for ti in range(3) if CAP[d][ti] > 0]
        rep_u = st["rep_u"]
        p_miss, bias = cfg.p_miss, cfg.bias
        pending_labels = {}
        while heap:
            now, _, typ, a, b = pop(heap)
            if typ == 0:                         # referral decision at origin
                pid = a
                d, tt = self.choose(pid, st["porig"][pid], now)
                if d < 0:
                    outcome[pid] = 3; t_end[pid] = now + cfg.board_pen; continue
                ti = self.ptype[pid]
                road[pid] += tt
                if self.comply[pid] < cfg.compliance and self.S != "S0":
                    tracked[pid] = True; intr[d][ti] += 1
                seq += 1; push(heap, (now + tt, seq, 1, pid, d))
            elif typ == 1:                       # arrival at hospital
                pid, d = a, b
                ti = self.ptype[pid]
                if tracked[pid]:
                    intr[d][ti] -= 1
                if occ[d][ti] < CAP[d][ti]:
                    if now >= W:
                        area[d][ti] += occ[d][ti] * (now - max(last[d][ti], W))
                    elif last[d][ti] < W:
                        pass
                    last[d][ti] = now
                    occ[d][ti] += 1
                    if tracked[pid]:
                        inflt[d][ti] += 1
                    outcome[pid] = 1 if nrej[pid] == 0 else 2
                    t_end[pid] = now
                    seq += 1; push(heap, (now + self.los[pid], seq, 2, d * 3 + ti, 0))
                else:
                    self.rej[pid] |= 1 << d
                    nrej[pid] += 1
                    if nrej[pid] >= cfg.max_rejects:
                        outcome[pid] = 3; t_end[pid] = now + cfg.board_pen; continue
                    d2, tt = self.choose(pid, NO + d, now)
                    if d2 < 0:
                        outcome[pid] = 3; t_end[pid] = now + cfg.board_pen; continue
                    road[pid] += tt
                    if tracked[pid]:
                        intr[d2][ti] += 1
                    seq += 1; push(heap, (now + tt, seq, 1, pid, d2))
            elif typ == 2:                       # discharge
                d, ti = divmod(a, 3)
                if now >= W:
                    area[d][ti] += occ[d][ti] * (now - max(last[d][ti], W))
                last[d][ti] = now
                occ[d][ti] -= 1
            elif typ == 3:                       # direct admission
                d, ti = divmod(a, 3)
                if occ[d][ti] < CAP[d][ti]:
                    if now >= W:
                        area[d][ti] += occ[d][ti] * (now - max(last[d][ti], W))
                    last[d][ti] = now
                    occ[d][ti] += 1
                    seq += 1; push(heap, (now + b, seq, 2, a, 0))
                else:
                    direct_loss += 1
            elif typ == 4:                       # capacity report
                d, slot = a, b
                if slot < len(rep_u[d]) and rep_u[d][slot] < p_miss:
                    continue
                for ti in range(3):
                    c = CAP[d][ti]
                    if c:
                        v = c - occ[d][ti] + bias * c
                        self.rep_free[d][ti] = int(min(max(round(v), 0), c))
                self.rep_time[d] = now
                for ti in range(3):
                    inflt[d][ti] = 0
            elif typ == 5:                       # probe (training data)
                d, ti = pools_l[a]
                c = CAP[d][ti]
                age = now - self.rep_time[d]
                row = feat_vec(self.rep_free[d][ti], age, b, intr[d][ti] + inflt[d][ti], c, (now + b) % 24, ti)
                seq += 1; push(heap, (now + b, seq, 6, len(self.logrows), d * 3 + ti))
                self.logrows.append([row, None])
            elif typ == 6:                       # label
                d, ti = divmod(b, 3)
                self.logrows[a][1] = 1 if occ[d][ti] < CAP[d][ti] else 0
        # finalize
        for d in range(ND):
            for ti in range(3):
                if CAP[d][ti] and H > last[d][ti]:
                    area[d][ti] += occ[d][ti] * (H - max(last[d][ti], W))
        self.area = area
        return self.metrics(t0, t_end, road, outcome, nrej, W, H, direct_loss)

    def metrics(self, t0, t_end, road, outcome, nrej, W, H, direct_loss):
        idx = [i for i, t in enumerate(t0) if W <= t < H and outcome[i] != 0]
        n = len(idx)
        if n == 0:
            return {}
        tta = np.array([t_end[i] - t0[i] for i in idx])
        rr = np.array([1.0 if nrej[i] > 0 else 0.0 for i in idx])
        un = np.array([1.0 if outcome[i] == 3 else 0.0 for i in idx])
        rd = np.array([road[i] for i in idx])
        ob = [i for i in idx if self.ptype[i] == 2]
        ob_ok = np.mean([1.0 if (outcome[i] != 3 and t_end[i] - t0[i] <= 6.0) else 0.0 for i in ob]) if ob else float("nan")
        dur = H - W
        occf = []
        for d in range(ND):
            for ti in range(3):
                if CAP[d][ti]:
                    occf.append(self.area[d][ti] / dur / CAP[d][ti])
        occf = np.array(occf)
        return dict(n=n, rerefer=float(rr.mean()), unresolved=float(un.mean()), tta_mean=float(tta.mean()),
                    tta_p95=float(np.percentile(tta, 95)), road_mean=float(rd.mean()),
                    mean_occ=float(occf.mean()), occ_cv=float(occf.std() / occf.mean()) if occf.mean() > 0 else 0.0,
                    ob_6h=float(ob_ok), direct_loss=direct_loss)
