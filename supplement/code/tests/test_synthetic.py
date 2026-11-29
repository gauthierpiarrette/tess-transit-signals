"""Offline checks on synthetic light curves: inject a known signal, confirm the verdict.

Run with:  .venv/bin/python -m pytest tests -q
"""
import numpy as np
import pytest

from newstars.lightcurve import LightCurve
from newstars.pipeline import analyze
from newstars.search import same_signal

STAR = {"rad": 1.0, "mass": 1.0}
NOISE = 1500e-6  # per 10-minute point, typical of Tmag ~12.5


def synthetic(seed: int = 1, starts=(0.0, 27.4, 705.0, 732.4)) -> LightCurve:
    """Four sectors over two years, two 12.5-day orbits each, white noise, flat star."""
    rng = np.random.default_rng(seed)
    cadence = 10.0 / 1440.0
    t, sector, edge = [], [], []
    for i, s0 in enumerate(starts):
        for orbit in range(2):
            seg = s0 + orbit * 13.7 + np.arange(0.5, 12.5, cadence)
            t.append(seg); sector.append(np.full(len(seg), i + 1))
            edge.append(np.minimum(seg - seg[0], seg[-1] - seg) + 0.5)
    t, sector, edge = np.concatenate(t), np.concatenate(sector), np.concatenate(edge)
    n = len(t)
    f = 1.0 + rng.normal(0, NOISE, n)
    return LightCurve(t=t, f=f, e=np.full(n, NOISE), fs=f.copy(), fl=f.copy(), x=rng.normal(0, 1e-3, n),
                      y=rng.normal(0, 1e-3, n), sector=sector, dt=np.full(n, cadence), edge=edge)


def inject(lc: LightCurve, period, t0, dur_hours, depth, every: int = 1, offset: int = 0) -> None:
    """Add box-shaped dips. `every`/`offset` restrict them to a subset of epochs."""
    epoch = np.round((lc.t - t0) / period).astype(int)
    hit = (np.abs(lc.t - t0 - epoch * period) < dur_hours / 48.0) & (epoch % every == offset)
    for arr in (lc.f, lc.fs, lc.fl):
        arr[hit] -= depth


def test_recovers_injected_planet():
    lc = synthetic()
    inject(lc, 3.7123, 1.3, 2.6, 5000e-6)
    rec = analyze(lc, STAR)
    assert rec["disposition"] == "PC", rec["flags"]
    assert abs(rec["period"] / 3.7123 - 1) < 2e-3
    assert 0.6 < rec["rp_rjup"] < 0.8          # sqrt(0.005) * 9.73 = 0.69
    assert rec["n_transits"] >= 10


def test_secondary_eclipse_means_binary():
    lc = synthetic(seed=2)
    inject(lc, 4.2, 1.0, 3.0, 9000e-6)
    inject(lc, 4.2, 1.0 + 2.1, 3.0, 4000e-6)   # shallower eclipse half an orbit later
    rec = analyze(lc, STAR)
    assert rec["disposition"] == "EB", (rec["disposition"], rec["flags"], rec["period"])


def test_alternating_depths_mean_binary():
    lc = synthetic(seed=3)
    inject(lc, 2.3, 0.9, 2.5, 9000e-6, every=2, offset=0)
    inject(lc, 2.3, 0.9, 2.5, 4500e-6, every=2, offset=1)
    rec = analyze(lc, STAR)
    assert rec["disposition"] == "EB", (rec["disposition"], rec["flags"], rec["period"])


def test_stellar_sized_companion_is_binary():
    lc = synthetic(seed=4)
    inject(lc, 5.1, 2.0, 3.5, 60000e-6)        # 6% deep on a Sun-like star: 2.4 Jupiter radii
    rec = analyze(lc, STAR)
    assert rec["disposition"] == "EB", (rec["disposition"], rec["flags"])


@pytest.mark.parametrize("seed", [5, 6, 7])
def test_pure_noise_gives_no_candidate(seed):
    rec = analyze(synthetic(seed=seed), STAR)
    assert rec["disposition"] == "LOW", (rec["disposition"], rec.get("snr"), rec.get("period"))


def test_single_deep_event_is_not_a_candidate():
    lc = synthetic(seed=8)
    hit = np.abs(lc.t - 6.0) < 0.08
    for arr in (lc.f, lc.fs, lc.fl):
        arr[hit] -= 12000e-6
    rec = analyze(lc, STAR)
    assert rec["disposition"] != "PC", (rec["disposition"], rec["flags"], rec.get("period"))


def test_off_target_signal_is_rejected():
    lc = synthetic(seed=9)
    inject(lc, 3.1, 1.1, 2.5, 5000e-6)
    epoch = np.round((lc.t - 1.1) / 3.1)
    hit = np.abs(lc.t - 1.1 - epoch * 3.1) < 2.5 / 48.0
    lc.fl[hit] -= 9000e-6                       # 2.8x deeper in the large aperture
    rec = analyze(lc, STAR)
    assert rec["disposition"] == "OFF", (rec["disposition"], rec["flags"])


def test_harmonics_and_aliases_are_one_signal():
    assert same_signal(16.80497, 3.36101)       # 5x
    assert same_signal(0.67221, 3.36101)        # 1/5
    assert same_signal(2.71235, 2.69237)        # multi-year alias, 0.7% apart
    assert not same_signal(4.10, 3.36)
