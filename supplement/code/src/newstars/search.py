"""Box Least Squares transit search over the full multi-year baseline.

All sectors of a star are searched coherently, which is where this pipeline
gains sensitivity over the per-sector searches run by the mission pipelines.
"""
from __future__ import annotations

import numpy as np
from astropy.timeseries import BoxLeastSquares

from .lightcurve import LightCurve, rebin

DUR_FRACS = np.array([0.3, 0.45, 0.65, 0.9, 1.25])


def expected_duration(period: float | np.ndarray, rho: float = 1.0):
    """Duration (days) of a central transit on a circular orbit; rho in solar units."""
    return 0.0758 * np.asarray(period) ** (1.0 / 3.0) * rho ** (-1.0 / 3.0)


def stellar_density(star: dict) -> float:
    """Mean stellar density in solar units from catalogue radius and mass (1.0 if unknown)."""
    try:
        rad = float(star.get("rad"))
    except (TypeError, ValueError):
        return 1.0
    if not np.isfinite(rad) or rad <= 0:
        return 1.0
    try:
        mass = float(star.get("mass"))
    except (TypeError, ValueError):
        mass = np.nan
    if not np.isfinite(mass) or mass <= 0:
        mass = rad**1.25  # main-sequence mass-radius relation when the catalogue has no mass
    return float(np.clip(mass / rad**3, 0.05, 60.0))


def _chunks(pmin: float, pmax: float, factor: float = 1.5):
    p = pmin
    while p < pmax * 0.999:
        q = min(p * factor, pmax)
        yield p, q
        p = q


def periodogram(t, f, e, rho: float, pmin: float, pmax: float, min_dur: float, oversample: int = 4):
    """Coarse BLS periodogram. Returns period, snr, depth, duration, t0 arrays."""
    bls = BoxLeastSquares(t, f, dy=e)
    baseline = float(t.max() - t.min())
    out = [[] for _ in range(5)]
    for p1, p2 in _chunks(pmin, pmax):
        dexp = float(expected_duration(np.sqrt(p1 * p2), rho))
        durs = np.unique(np.clip(dexp * DUR_FRACS, min_dur, 0.2 * p1))
        # Frequency step: transit-time drift across the baseline stays a fraction of the duration.
        df = 0.5 * float(expected_duration(p2, rho)) / (p2 * baseline)
        freqs = np.arange(1.0 / p2, 1.0 / p1, df)
        if len(freqs) == 0:
            continue
        res = bls.power(1.0 / freqs, durs, objective="likelihood", oversample=oversample)
        for store, key in zip(out, ("period", "depth_snr", "depth", "duration", "transit_time")):
            store.append(np.asarray(getattr(res, key), dtype=float))
    period, snr, depth, dur, t0 = (np.concatenate(o) for o in out)
    order = np.argsort(period)
    return period[order], snr[order], depth[order], dur[order], t0[order]


# Period ratios at which one signal reappears: integer multiples and fractions, plus the common mixed ones.
HARMONICS = tuple(sorted({float(n) for n in range(1, 9)} | {1.0 / n for n in range(2, 9)}
                         | {1.5, 2.0 / 3.0, 2.5, 0.4, 4.0 / 3.0, 0.75, 5.0 / 3.0, 0.6}))
PERIOD_BANDS = ((0.5, 3.0), (3.0, 10.0), (10.0, 31.0))
# Multi-year gaps turn every real signal into a comb of alias periods a fraction of a
# percent apart. At an alias the events only partly line up, so the dip looks shallower
# and a binary can pass for a planet. Anything within 2.5% of a harmonic is one signal.
ALIAS_TOL = 0.025


def same_signal(p: float, q: float, tol: float = ALIAS_TOL) -> bool:
    r = p / q
    if any(abs(r / h - 1.0) < tol for h in HARMONICS):
        return True
    # High integer multiples: a 1-day signal has harmonics all through the 10-30 day band.
    big = max(r, 1.0 / r)
    n = round(big)
    return 9 <= n <= 30 and abs(big / n - 1.0) < min(tol, 0.3 / n)


def top_peaks(period, snr, depth, n: int = 3):
    """Indices of the strongest distinct positive-depth peaks.

    Takes the global top `n`, then adds the best peak of any period band not yet
    represented, so a long-period artifact cannot hide a short-period planet.
    """
    score = np.where((depth > 0) & np.isfinite(snr), snr, -np.inf)
    order = np.argsort(score)[::-1]
    order = order[np.isfinite(score[order])]
    picked: list[int] = []

    def take(indices, limit):
        count = 0
        for i in indices:
            if any(same_signal(period[i], period[j]) for j in picked):
                continue
            picked.append(int(i))
            count += 1
            if count >= limit:
                break

    take(order[:3000], n)
    for lo, hi in PERIOD_BANDS:
        if any(lo <= period[j] < hi for j in picked):
            continue
        in_band = order[(period[order] >= lo) & (period[order] < hi)]
        take(in_band[:1500], 1)
    return picked


def refine(lc: LightCurve, period: float, duration: float, rho: float, min_dur: float):
    """Fine local search around a coarse peak on the full-resolution data."""
    baseline = lc.baseline
    dexp = float(expected_duration(period, rho))
    half_width = 3.0 * 0.5 * dexp / baseline  # +-3 coarse steps, as a fractional period
    periods = period * (1.0 + np.linspace(-half_width, half_width, 241))
    durs = np.unique(np.clip(duration * np.linspace(0.6, 1.6, 9), min_dur, 0.2 * period))
    bls = BoxLeastSquares(lc.t, lc.f, dy=lc.e)
    res = bls.power(periods, durs, objective="likelihood", oversample=10)
    i = int(np.argmax(res.power))
    return {
        "period": float(res.period[i]),
        "t0": float(res.transit_time[i]),
        "duration": float(res.duration[i]),
        "depth": float(res.depth[i]),
        "bls_snr": float(res.depth_snr[i]),
    }


def search(lc: LightCurve, rho: float = 1.0, pmin: float = 0.5, pmax_cap: float = 30.0, n_peaks: int = 3):
    """Run the two-step search. Returns (list of refined peaks, summary dict) or (None, summary)."""
    t, f, e = rebin(lc, 30.0)
    # Need at least two transits within the observed time, so cap the period accordingly.
    pmax = min(pmax_cap, 0.5 * lc.obs_days)
    summary = {"pmin": pmin, "pmax": pmax, "n_coarse": int(len(t))}
    if pmax <= pmin * 1.5 or len(t) < 200:
        return None, summary
    min_dur_coarse = 2.0 * float(np.median(np.diff(t)[np.diff(t) < 0.1])) if len(t) > 2 else 0.04
    period, snr, depth, dur, _ = periodogram(t, f, e, rho, pmin, pmax, min_dur=min_dur_coarse)
    good = np.isfinite(snr)
    med = float(np.median(snr[good]))
    mad = 1.4826 * float(np.median(np.abs(snr[good] - med)))
    summary.update(n_periods=int(len(period)), snr_floor=med, snr_scatter=mad)
    min_dur_fine = 2.0 * float(np.median(lc.dt))
    peaks = []
    for i in top_peaks(period, snr, depth, n=n_peaks):
        r = refine(lc, float(period[i]), float(dur[i]), rho, min_dur_fine)
        r["sde"] = (float(snr[i]) - med) / mad if mad > 0 else np.nan
        r["coarse_period"] = float(period[i])
        peaks.append(r)
    return (peaks or None), summary
