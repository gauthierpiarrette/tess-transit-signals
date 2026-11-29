"""Physical fits to one candidate: what the shape of the dip and the rest of the orbit say.

Two questions a box-shaped search cannot answer:

1. *Does the transit's shape fit this star?* How long a transit lasts, and how long it takes
   to get in and out, are set by the density of the star being crossed. Fitting a physical
   transit model yields that density from the light curve alone; if it disagrees with the
   catalogued density, the dip belongs to a different star.
2. *How heavy is the companion?* A star-mass companion on a one-day orbit raises tides on its
   host and makes it brighten and fade twice per orbit. A planet is too light to do that.
   The size of that ripple, or the lack of one, puts a ceiling on the companion's mass.
"""
from __future__ import annotations

import numpy as np

from .lightcurve import LightCurve, _bin_by_key, _mad_sigma, prepare

G_CGS, RHO_SUN, DAY = 6.674e-8, 1.41, 86400.0
M_SUN_IN_M_JUP = 1047.6
LD_TESS = (0.31, 0.28)          # quadratic limb darkening for a ~5900 K dwarf in the TESS band
LD_SIGMA = 0.10
FIT_WINDOW = 3.0                # durations either side of mid-transit used in the fit
TIDAL_MAX_PERIOD = 4.0          # days; beyond this the ripple is slower than the trends that must be removed


def a_over_rs(period: float, rho: float) -> float:
    """Orbital distance in stellar radii from period (days) and stellar density (solar units)."""
    return float((G_CGS * (period * DAY) ** 2 * rho * RHO_SUN / (3.0 * np.pi)) ** (1.0 / 3.0))


def limb_darkening(teff: float | None) -> tuple[float, float]:
    """Rough TESS-band quadratic coefficients as a function of temperature (Claret 2017 trend)."""
    if teff is None or not np.isfinite(teff):
        return LD_TESS
    t = float(np.clip(teff, 3500.0, 8000.0))
    u1 = float(np.interp(t, [3500, 4500, 5500, 6500, 8000], [0.30, 0.48, 0.36, 0.25, 0.17]))
    u2 = float(np.interp(t, [3500, 4500, 5500, 6500, 8000], [0.32, 0.20, 0.26, 0.30, 0.28]))
    return u1, u2


def reference_density(star: dict) -> tuple[float, float]:
    """Best independent estimate of the star's mean density (solar units) and its log-uncertainty.

    The TESS Input Catalog and Gaia derive mass and radius differently and can disagree by
    tens of percent. When both exist, the reference is their geometric mean and the
    uncertainty is widened to cover both.
    """
    rho_tic = float(star["mass"]) / float(star["rad"]) ** 3
    rho_gaia = star.get("rho_gaia")
    if rho_gaia is None or not np.isfinite(rho_gaia) or rho_gaia <= 0:
        return rho_tic, 0.30
    lo, hi = sorted((np.log(rho_tic), np.log(float(rho_gaia))))
    return float(np.exp(0.5 * (lo + hi))), float(max(0.30, 0.5 * (hi - lo) + 0.15))


class TransitData:
    """Points to be compared with a transit model, grouped by exposure time so each gets the right time-averaging."""

    def __init__(self, t: np.ndarray, f: np.ndarray, e: np.ndarray, dt: np.ndarray):
        self.t, self.f, self.e, self.dt = t, f, e, dt
        minutes = np.round(dt * 1440.0)                  # exposure length to the nearest minute: 10 or 30
        self.groups = [(np.flatnonzero(minutes == v), float(np.median(dt[minutes == v]))) for v in np.unique(minutes)]
        assert sum(len(i) for i, _ in self.groups) == len(t)
        self._models: list | None = None

    @classmethod
    def near_transit(cls, lc: LightCurve, period: float, t0: float, dur: float, beta: float = 1.0) -> "TransitData":
        ph = (lc.t - t0 + 0.5 * period) % period - 0.5 * period
        sel = np.abs(ph) < FIT_WINDOW * dur
        # Per-sector errors from the scatter of the points just outside transit, which is what the
        # model is actually compared against; never smaller than the whole-sector estimate.
        e = lc.e.copy()
        for s in np.unique(lc.sector):
            m = sel & (lc.sector == s) & (np.abs(ph) > 1.3 * dur)
            if m.sum() >= 30:
                e[lc.sector == s] = max(float(np.std(lc.f[m])), float(np.median(lc.e[lc.sector == s])))
        return cls(lc.t[sel], lc.f[sel], e[sel] * beta, lc.dt[sel])

    def model(self, t0, period, k, b, rho, u1, u2) -> np.ndarray:
        import batman

        a = a_over_rs(period, rho)
        p = batman.TransitParams()
        p.t0, p.per, p.rp, p.a = t0, period, k, a
        p.inc = float(np.degrees(np.arccos(np.clip(b / a, 0.0, 1.0))))
        p.ecc, p.w, p.u, p.limb_dark = 0.0, 90.0, [u1, u2], "quadratic"
        if self._models is None:
            self._models = []
            for idx, dt in self.groups:
                n = int(np.clip(round(dt * 1440.0 / 2.0), 1, 15))    # sub-samples about 2 minutes apart
                self._models.append(batman.TransitModel(p, self.t[idx], supersample_factor=n, exp_time=dt))
        out = np.ones_like(self.t)
        for (idx, _), m in zip(self.groups, self._models):
            out[idx] = m.light_curve(p)
        return out


def red_noise_factor(lc: LightCurve, period: float, t0: float, dur: float, bin_minutes: float = 60.0) -> float:
    """How much noisier hour-long averages are than independent points would be (Winn et al. 2008)."""
    ph = (lc.t - t0 + 0.5 * period) % period - 0.5 * period
    out = np.abs(ph) > 1.2 * dur
    betas = []
    for s in np.unique(lc.sector):
        m = out & (lc.sector == s)
        if m.sum() < 200:
            continue
        r, t = lc.f[m] - 1.0, lc.t[m]
        key = np.floor((t - t.min()) / (bin_minutes / 1440.0)).astype(int)
        n_per = max(int(round(bin_minutes / 1440.0 / np.median(lc.dt[m]))), 1)
        if n_per < 2:
            continue
        cnt = np.bincount(key)
        full = cnt >= n_per - 1
        binned = (np.bincount(key, weights=r) / np.maximum(cnt, 1))[full & (cnt > 0)]
        if len(binned) < 20:
            continue
        betas.append(_mad_sigma(binned) / (_mad_sigma(r) / np.sqrt(n_per)))
    return float(max(np.median(betas), 1.0)) if betas else 1.0


def fit_transit(lc: LightCurve, cand: dict, star: dict, density_prior: bool, nwalkers: int = 36, nsteps: int = 3500,
                seed: int = 7, pool=None) -> dict:
    """Posterior for a physical transit model, with or without the catalogued stellar density as a prior.

    Parameters: mid-time, period, radius ratio k, impact parameter b, ln(stellar density),
    two limb-darkening coefficients. Errors are inflated by the measured red-noise factor.
    """
    import emcee

    period, t0, dur = cand["period"], cand["t0"], cand["duration"]
    beta = red_noise_factor(lc, period, t0, dur)
    data = TransitData.near_transit(lc, period, t0, dur, beta=beta)
    # Centre the ephemeris on the data so mid-time and period are uncorrelated.
    n_mid = round((np.median(data.t) - t0) / period)
    tref = t0 + n_mid * period
    rho_cat, ln_rho_sig = reference_density(star)
    ln_rho_cat = np.log(rho_cat)
    u1c, u2c = limb_darkening(star.get("teff"))
    span = max(data.t.max() - data.t.min(), 30.0)

    def lnprob(p):
        tc, per, k, b, lnrho, u1, u2 = p
        if not (0.005 < k < 0.6 and 0.0 <= b < 1.0 + k and -4.0 < lnrho < 3.5):
            return -np.inf
        if not (u1 > 0 and u1 + u2 < 1 and u1 + 2 * u2 > 0):
            return -np.inf
        if abs(tc - tref) > 0.1 or abs(per - period) > 0.2 * dur / (span / period) * 5:
            return -np.inf
        lp = -0.5 * (((u1 - u1c) / LD_SIGMA) ** 2 + ((u2 - u2c) / LD_SIGMA) ** 2)
        if density_prior:
            lp += -0.5 * ((lnrho - ln_rho_cat) / ln_rho_sig) ** 2
        m = data.model(tc, per, k, b, np.exp(lnrho), u1, u2)
        return lp - 0.5 * float((((data.f - m) / data.e) ** 2).sum())

    rng = np.random.default_rng(seed)
    k0 = float(np.sqrt(max(cand.get("depth_masked_ppm") or cand["depth_ppm"], 50.0) * 1e-6)) * 1.1
    start = np.array([tref, period, k0, 0.5, ln_rho_cat, u1c, u2c])
    scale = np.array([2e-4, 2e-7, 0.005, 0.15, 0.2, 0.03, 0.03])
    p0 = start + scale * rng.standard_normal((nwalkers, len(start)))
    p0[:, 3] = np.abs(p0[:, 3])
    sampler = emcee.EnsembleSampler(nwalkers, len(start), lnprob, pool=pool)
    sampler._random.seed(int(seed))          # emcee draws its moves from its own generator; without this, runs differ
    sampler.run_mcmc(p0, nsteps, progress=False)
    chain3 = sampler.get_chain(discard=nsteps // 2, thin=5)
    lnp2 = sampler.get_log_prob(discard=nsteps // 2, thin=5)
    # Walkers occasionally get stranded in a far-off, far worse region; they are not samples of the posterior.
    walker_med = np.median(lnp2, axis=0)
    alive = walker_med > walker_med.max() - 15.0
    chain = chain3[:, alive].reshape(-1, chain3.shape[-1])
    lnp = lnp2[:, alive].ravel()
    best = chain[np.argmax(lnp)]
    tc, per, k, b, lnrho, u1, u2 = chain.T
    rho = np.exp(lnrho)
    a = (G_CGS * (per * DAY) ** 2 * rho * RHO_SUN / (3.0 * np.pi)) ** (1.0 / 3.0)
    with np.errstate(invalid="ignore"):
        t14 = per / np.pi * np.arcsin(np.clip(np.sqrt(np.clip((1 + k) ** 2 - b**2, 0, None)) / a, 0, 1)) * 24.0
        t23 = per / np.pi * np.arcsin(np.clip(np.sqrt(np.clip((1 - k) ** 2 - b**2, 0, None)) / a, 0, 1)) * 24.0
    best_model = data.model(*best[:3], best[3], np.exp(best[4]), best[5], best[6])
    chi2 = float((((data.f - best_model) / data.e) ** 2).sum())

    def q(v):
        lo, med, hi = np.percentile(v, [16, 50, 84])
        return dict(median=float(med), minus=float(med - lo), plus=float(hi - med))

    rstar = float(star["rad"])
    try:
        tau = float(np.max(sampler.get_autocorr_time(tol=0)))
    except Exception:  # noqa: BLE001
        tau = float("nan")
    return dict(
        density_prior=density_prior, beta=beta, n_points=int(len(data.t)), chi2=chi2,
        chi2_white=chi2 * beta**2, tref=float(tref), autocorr_steps=tau,
        t0=q(tc), period=q(per), k=q(k), b=q(b), rho=q(rho), a_rs=q(a), t14_hours=q(t14), t23_hours=q(t23),
        depth_ppm=q(k**2 * 1e6), rp_rjup=q(k * rstar * 9.731), rp_rearth=q(k * rstar * 109.1),
        rho_ratio=q(rho / rho_cat), rho_catalog=rho_cat, rho_catalog_ln_sigma=ln_rho_sig,
        rho_tension_sigma=float(abs(np.median(lnrho) - ln_rho_cat) / np.hypot(ln_rho_sig, np.std(lnrho))),
        n_walkers_kept=int(alive.sum()), p_grazing=float(np.mean(b > 1 - k)),
        k_upper95=float(np.percentile(k, 95)), rp_rjup_upper95=float(np.percentile(k, 95) * rstar * 9.731),
        rp_rjup_lower05=float(np.percentile(k, 5) * rstar * 9.731),
        best=dict(t0=float(best[0]), period=float(best[1]), k=float(best[2]), b=float(best[3]),
                  rho=float(np.exp(best[4])), u1=float(best[5]), u2=float(best[6])),
        chain=chain, data=data,
    )


def template_depths(lc: LightCurve, fit: dict) -> dict:
    """Depth of the same-shaped dip in subsets of the data and at other orbital phases.

    Uses the best-fit transit shape as a template and solves for its amplitude: in each
    sector, in odd and in even transits, and half an orbit later (where a second star would
    be eclipsed in turn). Uncertainties include the red-noise factor.
    """
    b = fit["best"]
    period, t0, beta = b["period"], b["t0"], fit["beta"]
    width = 2.5 * fit["t14_hours"]["median"] / 24.0
    # Depth of the fitted model at mid-transit, as observed with 10-minute exposures. Amplitudes are
    # quoted on this scale, so they can be compared directly with depths read off the light curve.
    grid = b["t0"] + np.linspace(-0.5, 0.5, 201) * width
    dense = TransitData(grid, np.ones_like(grid), np.ones_like(grid), np.full_like(grid, 10.0 / 1440.0))
    peak = float(1.0 - dense.model(t0, period, b["k"], b["b"], b["rho"], b["u1"], b["u2"]).min())

    def measure(mask, shift=0.0):
        """Amplitude of the template (1 = as deep as the fitted transit) placed `shift` days after transit."""
        if mask.sum() < 20:
            return None
        d = TransitData(lc.t[mask] - shift, lc.f[mask], lc.e[mask] * beta, lc.dt[mask])
        shape = 1.0 - d.model(t0, period, b["k"], b["b"], b["rho"], b["u1"], b["u2"])
        if shape.max() <= 0 or peak <= 0:
            return None
        shape = shape / peak                             # unit template: amplitude is then the mid-transit depth
        w, y = 1.0 / d.e**2, 1.0 - d.f
        a11, a12, a22 = (w * shape * shape).sum(), (w * shape).sum(), w.sum()   # template + constant baseline
        det = a11 * a22 - a12**2
        amp = ((w * shape * y).sum() * a22 - (w * y).sum() * a12) / det
        return dict(depth_ppm=float(amp * 1e6), depth_err_ppm=float(np.sqrt(a22 / det) * 1e6), n=int(mask.sum()))

    def near(shift):
        return np.abs((lc.t - t0 - shift + 0.5 * period) % period - 0.5 * period) < width

    out: dict = {"model_depth_ppm": peak * 1e6}
    on = near(0.0)
    out["all"] = measure(on)
    out["sectors"] = {int(s): measure(on & (lc.sector == s)) for s in np.unique(lc.sector)}
    epoch = np.round((lc.t - t0) / period).astype(int)
    out["odd"], out["even"] = measure(on & (epoch % 2 == 1)), measure(on & (epoch % 2 == 0))
    if out["odd"] and out["even"]:
        d = out["odd"]["depth_ppm"] - out["even"]["depth_ppm"]
        s = float(np.hypot(out["odd"]["depth_err_ppm"], out["even"]["depth_err_ppm"]))
        out["odd_even_diff_ppm"], out["odd_even_sigma"] = float(d), float(abs(d) / s)
    out["secondary"] = measure(near(0.5 * period), shift=0.5 * period)
    # Control: the same template at phases where nothing should happen shows the real noise level.
    ctrl = [measure(near(x * period), shift=x * period) for x in (0.2, 0.26, 0.32, 0.38, 0.62, 0.68, 0.74, 0.8)]
    vals = [c["depth_ppm"] for c in ctrl if c]
    out["control_depths_ppm"] = [float(v) for v in vals]
    out["control_rms_ppm"] = float(np.sqrt(np.mean(np.square(vals)))) if len(vals) >= 4 else None
    return out


def epoch_depths(lc: LightCurve, fit: dict, period: float | None = None, t0: float | None = None) -> list[dict]:
    """Depth of the fitted dip shape at every predicted transit time that the data cover.

    With `period` and `t0` the same dip shape (same duration) is laid on a different ephemeris,
    which is how alternative periods are tested.
    """
    b = fit["best"]
    P, T0 = (period or b["period"]), (t0 if t0 is not None else b["t0"])
    t14 = fit["t14_hours"]["median"] / 24.0
    width = 2.5 * t14
    grid = np.linspace(-width, width, 801)
    dense = TransitData(b["t0"] + grid, np.ones_like(grid), np.ones_like(grid), np.full_like(grid, 10.0 / 1440.0))
    shape = 1.0 - dense.model(b["t0"], b["period"], b["k"], b["b"], b["rho"], b["u1"], b["u2"])
    if shape.max() <= 0:
        return []
    shape /= shape.max()
    out = []
    for e in np.arange(np.ceil((lc.t.min() - T0) / P), np.floor((lc.t.max() - T0) / P) + 1):
        tc = T0 + e * P
        sel = np.abs(lc.t - tc) < width
        if sel.sum() < 12:
            continue
        dt = lc.t[sel] - tc
        cadence = float(np.median(lc.dt[sel]))
        inside = np.abs(dt) < 0.5 * t14
        covered = inside.sum() >= 0.6 * t14 / cadence and (dt < -0.5 * t14).sum() >= 4 and (dt > 0.5 * t14).sum() >= 4
        tpl = np.interp(dt, grid, shape)
        w, y = 1.0 / (lc.e[sel] * fit["beta"]) ** 2, 1.0 - lc.f[sel]
        a11, a12, a22 = (w * tpl * tpl).sum(), (w * tpl).sum(), w.sum()
        det = a11 * a22 - a12**2
        if det <= 0 or a11 <= 0:
            continue
        amp = ((w * tpl * y).sum() * a22 - (w * y).sum() * a12) / det
        out.append(dict(epoch=int(e), time=float(tc), sector=int(np.median(lc.sector[sel])), depth_ppm=float(amp * 1e6),
                        err_ppm=float(np.sqrt(a22 / det) * 1e6), covered=bool(covered)))
    return out


MISSING_SIGMA = 4.0      # a covered transit this far below the others' depth is not there
SEEN_SIGMA = 4.0         # a single transit this significant has been seen on its own


def missing_transits(lc: LightCurve, fit: dict, min_period: float = 1.0, max_listed: int = 40) -> dict:
    """Are all predicted transits really there, and if not, which periods remain possible?

    A search over few transits can stitch two real dips and a noise blip into a period. If a
    transit the period predicts falls on good data and is absent, the period is wrong. The
    real dips then fix only the time between them; the true period is that interval divided
    by a whole number, and each such period is kept unless it too predicts a transit that the
    data show is not there.
    """
    events = epoch_depths(lc, fit)
    seen = [e for e in events if e["covered"] and e["depth_ppm"] / e["err_ppm"] >= SEEN_SIGMA]
    if len(seen) < 2:
        return dict(events=events, n_seen=len(seen), missing=[], aliases=None)
    ref = float(np.median([e["depth_ppm"] for e in seen]))

    def absent(e):
        return e["covered"] and (ref - e["depth_ppm"]) / e["err_ppm"] > MISSING_SIGMA and e["depth_ppm"] < 0.5 * ref

    missing = [e for e in events if absent(e)]
    out = dict(events=events, n_seen=len(seen), n_predicted=sum(e["covered"] for e in events), reference_depth_ppm=ref,
               missing=missing, aliases=None)
    if not missing:
        return out
    times = np.array(sorted(e["time"] for e in seen))
    span = times[-1] - times[0]
    t14 = fit["t14_hours"]["median"] / 24.0
    allowed = []
    for n in range(1, int(span / min_period) + 1):
        p = span / n
        if np.any(np.abs((times - times[0] + 0.5 * p) % p - 0.5 * p) > 0.25 * t14):     # every real dip must fall on it
            continue
        if any(absent(e) for e in epoch_depths(lc, fit, period=p, t0=times[0])):
            continue
        allowed.append(p)
    rho_fit, p_fit = fit["rho"]["median"], fit["best"]["period"]
    rho_ref, sig = fit["rho_catalog"], fit["rho_catalog_ln_sigma"]
    # At fixed dip duration the implied stellar density scales with the period.
    fits_star = [p for p in allowed if abs(np.log(rho_fit * p / p_fit / rho_ref)) < 2.0 * sig]
    out["aliases"] = dict(interval_days=float(span), n_allowed=len(allowed), longest=float(max(allowed)) if allowed else None,
                          shortest=float(min(allowed)) if allowed else None, allowed=[float(p) for p in allowed[:max_listed]],
                          fitting_star_density=[float(p) for p in fits_star[:max_listed]], n_fitting_star_density=len(fits_star))
    return out


# --- The rest of the orbit: tides, reflected light, Doppler beaming -------------------------------------

def _raw_series(raws: list[dict], bin_minutes: float = 30.0) -> list[tuple[np.ndarray, np.ndarray, int]]:
    """Undetrended flux, binned, split into uninterrupted stretches, each normalised to 1."""
    out = []
    for raw in sorted(raws, key=lambda r: r["sector"]):
        key_flux = "fraw" if np.isfinite(raw["fraw"]).mean() > 0.5 else "f"
        ok = (raw["q"] == 0) & np.isfinite(raw["t"]) & np.isfinite(raw[key_flux])
        if ok.sum() < 100:
            continue
        t, f, cad = raw["t"][ok], raw[key_flux][ok], raw["cad"][ok]
        order = np.argsort(t)
        t, f, cad = t[order], f[order], cad[order]
        dt = float(np.median(np.diff(t)))
        nbin = int(round(bin_minutes / (dt * 1440.0)))
        if nbin >= 2:
            t, f = _bin_by_key((cad - cad.min()) // nbin, [t, f], min_count=(nbin + 1) // 2)
        for seg in np.split(np.arange(len(t)), np.flatnonzero(np.diff(t) > 0.5) + 1):
            if len(seg) < 100:
                continue
            ts, fs = t[seg], f[seg]
            keep = (ts > ts[0] + 0.3) & (ts < ts[-1] - 0.3)       # thermal ramps at the start and end of each orbit
            if keep.sum() < 100:
                continue
            out.append((ts[keep], fs[keep] / np.median(fs[keep]), int(raw["sector"])))
    return out


def _harmonic_fit(series, period: float, t0: float, mask_fn, knot_days: float = 1.5, return_points: bool = False):
    """Fit slow trends (one polynomial per stretch) plus the first two harmonics of the orbit, jointly.

    Returns [cos, sin, cos2, sin2] coefficients in ppm, with phase zero at mid-transit.
    """
    cols_h, cols_p, ys = [], [], []
    for ts, fs, _ in series:
        m = mask_fn(ts)
        if m.sum() < 80:
            continue
        x = 2.0 * (ts[m] - ts[m].min()) / np.ptp(ts[m]) - 1.0
        order = int(max(2, round(np.ptp(ts[m]) / knot_days)))
        cols_p.append(np.polynomial.legendre.legvander(x, order))
        phi = 2.0 * np.pi * (ts[m] - t0) / period
        cols_h.append(np.column_stack([np.cos(phi), np.sin(phi), np.cos(2 * phi), np.sin(2 * phi)]))
        ys.append(fs[m] - 1.0)
    if not ys:
        return None
    n = sum(len(y) for y in ys)
    npoly = sum(c.shape[1] for c in cols_p)
    a = np.zeros((n, 4 + npoly))
    r = c = 0
    for h, p in zip(cols_h, cols_p):
        a[r:r + len(h), :4] = h
        a[r:r + len(h), 4 + c:4 + c + p.shape[1]] = p
        r += len(h); c += p.shape[1]
    y = np.concatenate(ys)
    good = np.ones(n, dtype=bool)
    for _ in range(3):                                            # clip flares and glitches
        coef, *_ = np.linalg.lstsq(a[good], y[good], rcond=None)
        res = y - a @ coef
        good = np.abs(res) < 4.0 * _mad_sigma(res[good])
    if return_points:
        # phase (0 = mid-transit) and flux with the slow trends removed but the orbital signal left in
        phase = (np.arctan2(a[:, 1], a[:, 0]) / (2.0 * np.pi)) % 1.0
        return coef[:4] * 1e6, phase[good], (y - a[:, 4:] @ coef[4:])[good] * 1e6
    return coef[:4] * 1e6


def phase_curve(raws: list[dict], cand: dict, star: dict, n_control: int = 80) -> dict:
    """Amplitude of the orbit-locked brightness changes, and the companion mass they allow.

    The uncertainty comes from repeating the identical fit at unrelated nearby periods: whatever
    amplitude turns up there is noise, with all the real correlated structure of the data in it.
    """
    period, t0, dur = cand["period"], cand["t0"], cand["duration"]
    if period > TIDAL_MAX_PERIOD:
        return {}
    knots = max(1.5, 1.2 * period)      # the trend model must be too stiff to follow the orbit itself
    series = _raw_series(raws)

    def mask_for(p):
        def fn(ts):
            ph = (ts - t0 + 0.5 * p) % p - 0.5 * p
            ph2 = (ts - t0) % p - 0.5 * p
            return (np.abs(ph) > 1.1 * dur) & (np.abs(ph2) > 1.1 * dur)   # leave out transit and occultation
        return fn

    fitted = _harmonic_fit(series, period, t0, mask_for(period), knot_days=knots, return_points=True)
    if fitted is None:
        return {}
    coef, phase_pts, flux_pts = fitted
    factors = np.concatenate([np.linspace(0.62, 0.93, n_control // 2), np.linspace(1.07, 1.75, n_control - n_control // 2)])
    factors = factors[(np.abs(factors * 2 - np.round(factors * 2)) > 0.03)]     # stay off 1:2 and 3:2 resonances
    ctrl = np.array([c for f in factors if (c := _harmonic_fit(series, period * f, t0, mask_for(period * f), knot_days=knots)) is not None])
    sig = ctrl.std(axis=0)

    ellip, beam, refl = -coef[2], coef[1], -coef[0]     # each defined so that a real companion makes it positive
    rho, _ = reference_density(star)
    a = a_over_rs(period, rho)
    u, g = 0.6, 0.35                                    # linear limb and gravity darkening, solar-type star, TESS band
    alpha = 0.15 * (15 + u) * (1 + g) / (3 - u)
    per_solar_mass = alpha / float(star["mass"]) / a**3 * 1e6       # ppm of tidal ripple per solar mass of companion
    mass = ellip / per_solar_mass
    mass_err = sig[2] / per_solar_mass
    upper = max(ellip, 0.0) + 3.0 * sig[2]
    # If the dips are really two near-equal stars eclipsing each other at twice the period, the tidal
    # ripple repeats once per searched period with its minima at the dips (the "reflection" term here).
    # Expected size if that pair were all the light there is: each star then has half the luminosity,
    # so 1/sqrt(2) of the catalogued radius, and together about 1.7 times the catalogued mass.
    a_twin = a_over_rs(2.0 * period, 1.7 * float(star["mass"]) / (float(star["rad"]) / np.sqrt(2.0)) ** 3)
    twin_expected = alpha / a_twin**3 * 1e6
    twin_fraction_upper = float(np.clip((max(refl, 0.0) + 3.0 * sig[0]) / twin_expected, 0.0, 1.0))
    # Doppler beaming: 4 K / c for a solar-type spectrum in a red band (spectral index ~ 3).
    k_ms_per_msun = 2.0 * np.pi * a * float(star["rad"]) * 6.957e8 / (period * DAY) / float(star["mass"])
    return dict(
        ellipsoidal_ppm=float(ellip), ellipsoidal_err_ppm=float(sig[2]),
        beaming_ppm=float(beam), beaming_err_ppm=float(sig[1]),
        reflection_ppm=float(refl), reflection_err_ppm=float(sig[0]),
        sin2_ppm=float(coef[3]), sin2_err_ppm=float(sig[3]),
        ellipsoidal_ppm_per_msun=float(per_solar_mass), a_rs_catalog=a,
        mass_msun=float(mass), mass_err_msun=float(mass_err),
        mass_upper_3sigma_msun=float(upper / per_solar_mass),
        mass_upper_3sigma_mjup=float(upper / per_solar_mass * M_SUN_IN_M_JUP),
        beaming_ppm_per_msun=float(4.0 * k_ms_per_msun / 2.998e8 * 1e6 * 0.9),
        twin_ripple_expected_ppm=float(twin_expected), twin_light_fraction_upper=twin_fraction_upper,
        n_control=int(len(ctrl)), n_points=int(sum(len(s[0]) for s in series)),
        control=ctrl, coef=coef, phase_pts=phase_pts, flux_pts=flux_pts,
    )


def masked_curve(raws: list[dict], cand: dict, window_days: float = 1.0) -> LightCurve | None:
    """Light curve detrended with the transits hidden from the filter, for shape fitting."""
    return prepare(raws, window_days=window_days, transit_mask=(cand["period"], cand["t0"], 2.4 * cand["duration"]))
