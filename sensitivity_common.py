"""Helpers for sensitivity runs. Bed counts are module-level in referral_sim_core (CAP), so a bed scale is applied by
temporarily rescaling CAP in place (core file untouched) and clearing the stream cache. Demand is held constant in
absolute terms: effective offered_load = nominal_load / bed_scale (fewer beds -> proportionally higher load)."""
from contextlib import contextmanager
from dataclasses import replace
import referral_sim_core as core


@contextmanager
def bed_scale(b):
    orig = [row[:] for row in core.CAP]
    for d in range(core.ND):
        for ti in range(3):
            if orig[d][ti] > 0:
                core.CAP[d][ti] = max(1, int(round(orig[d][ti] * b)))
    core._STREAM_CACHE.clear()
    try:
        yield
    finally:
        for d in range(core.ND):
            core.CAP[d][:] = orig[d]
        core._STREAM_CACHE.clear()


def make_cfg(base, beds=1.0, load=0.7, **kw):
    return replace(base, offered_load=load / beds, **kw)
