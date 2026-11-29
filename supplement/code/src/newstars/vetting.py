"""Diagnostics that separate transiting planets from the things that imitate them.

Most periodic dips are not planets: eclipsing binaries (on the target or
blended in the 21-arcsec TESS pixels), stellar variability, and instrument
systematics all produce them. Each test below targets one of those impostors.
"""
from __future__ import annotations

import numpy as np

from .lightcurve import LightCurve
from .search import expected_duration, stellar_density

R_SUN_IN_R_JUP = 9.731
R_SUN_IN_R_EARTH = 109.1

# Thresholds (kept in one place so they are easy to tune).
SNR_MIN = 8.0             # red-noise-aware signal-to-noise of the folded transit
SNR_MIN_TWO_TRANSITS = 12.0
SNR_MIN_WITHOUT_BEST = 7.1  # must stay significant with its strongest event removed (real signals: >= 7.6)
CONCENTRATION_Z = -4.0      # how far below a uniform signal the "without the strongest quarter" SNR may fall
SPACECRAFT_PERIODS = (13.7, 27.4)  # TESS orbit and sector length: artifacts repeat on these
SPACECRAFT_TOL = 0.04
SPACECRAFT_MAX_TRANSITS = 8
EDGE_DAYS = 1.0
RP_MAX_RJUP = 2.0         # ceiling for strongly irradiated companions; anything bigger is a star
RP_MAX_COOL_RJUP = 1.4    # ceiling for cool ones: only intense heating inflates a planet beyond this
TEQ_HOT, TEQ_COOL = 1500.0, 1000.0


def equilibrium_temperature(star: dict, period: float) -> float:
    """Zero-albedo equilibrium temperature of a companion on a circular orbit (K); NaN if Teff unknown."""
    try:
        teff = float(star.get("teff"))
    except (TypeError, ValueError):
        return np.nan
    if not np.isfinite(teff) or teff <= 0:
        return np.nan
    a_over_r = 4.2 * period ** (2.0 / 3.0) * stellar_density(star) ** (1.0 / 3.0)
    return float(teff * np.sqrt(0.5 / a_over_r))


def max_planet_radius(teq: float) -> float:
    """Largest plausible planet radius (R_Jup) at this temperature.

    Planets and brown dwarfs sit near 1 R_Jup. Hot Jupiters above about 1500 K are inflated, up to
    roughly 2; below about 1000 K nothing substellar is known much above 1.3. A cool companion
    larger than that is a small star.
    """
    if teq is None or not np.isfinite(teq):
        return RP_MAX_RJUP
    frac = float(np.clip((teq - TEQ_COOL) / (TEQ_HOT - TEQ_COOL), 0.0, 1.0))
    return RP_MAX_COOL_RJUP + frac * (RP_MAX_RJUP - RP_MAX_COOL_RJUP)
DEPTH_MAX_NO_RADIUS = 0.04
ODD_EVEN_SIGMA = 4.0
SECONDARY_SIGMA = 6.0     # real planets reached 5.6 by chance; binaries start just above 6
SECONDARY_HINT = 5.0
APERTURE_SIGMA = 3.5
APERTURE_RATIO = 2.0      # on-target transits are 0.9-1.75x deeper in the large aperture
APERTURE_EXTREME = 2.5
APERTURE_HINT = 1.6
CENTROID_SIGMA = 5.0
SOURCE_DIST_ARCSEC = 12.0  # real planets: implied source offset < 9"; blends: 16-25"
SOURCE_DIST_HINT = 6.0
PIXEL_ARCSEC = 21.0


def _phase(t, period, t0):
    """Time from the nearest mid-transit, in days, in [-P/2, P/2)."""
    return (t - t0 + 0.5 * period) % period - 0.5 * period


def box_depth(t, f, w, period, t0, dur):
    """Depth = local out-of-transit mean minus in-transit mean, with white-noise error."""
    ph = np.abs(_phase(t, period, t0))
    ok = np.isfinite(f)
    inn = ok & (ph < 0.5 * dur)
    out = ok & (ph > 0.75 * dur) & (ph < 3.0 * dur)
    if inn.sum() < 3 or out.sum() < 6:
        return np.nan, np.nan
    wi, wo = w[inn].sum(), w[out].sum()
    depth = (w[out] * f[out]).sum() / wo - (w[inn] * f[inn]).sum() / wi
    return float(depth), float(np.sqrt(1.0 / wi + 1.0 / wo))


def phase_scan(t, f, w, period, t0, dur, sub: int = 4):
    """Slide the transit box around the whole orbit.

    Returns the box depth at every phase offset (step dur/sub). Offset 0 is the
    detected transit; the scatter of the rest measures the real (red) noise on
    transit timescales, and any other significant dip is a secondary eclipse.
    """
    nb = max(int(round(period / (dur / sub))), 6 * sub)
    b = period / nb
    idx = np.floor(((t - t0 + 0.5 * dur) % period) / b).astype(np.int64) % nb
    sw = np.bincount(idx, weights=w, minlength=nb)
    swf = np.bincount(idx, weights=w * f, minlength=nb)
    cw = np.concatenate([[0.0], np.cumsum(np.tile(sw, 3))])
    cwf = np.concatenate([[0.0], np.cumsum(np.tile(swf, 3))])
    gap = 1
    # Baseline windows of up to 2.5 durations each side, shrunk when the orbit is too short to
    # leave a dozen comparison positions clear of the primary (short periods, wide dips).
    nbase = int(np.clip((nb - 12) // 2 - sub - gap, 2, 10))
    k = np.arange(nb) + nb

    def win(lo, hi):
        return cw[hi] - cw[lo], cwf[hi] - cwf[lo]

    w_in, wf_in = win(k, k + sub)
    w_l, wf_l = win(k - gap - nbase, k - gap)
    w_r, wf_r = win(k + sub + gap, k + sub + gap + nbase)
    w_b, wf_b = w_l + w_r, wf_l + wf_r
    with np.errstate(invalid="ignore", divide="ignore"):
        depth = wf_b / w_b - wf_in / w_in
        err = np.sqrt(1.0 / w_in + 1.0 / w_b)
    offset = np.arange(nb) * b  # days after the primary
    # Boxes whose baseline window touches the primary are biased; exclude them from statistics.
    reach = (sub + gap + nbase) * b
    clear = (offset > reach) & (offset < period - reach) & np.isfinite(depth)
    return offset, depth, err, clear


def per_transit(lc: LightCurve, period, t0, dur):
    """Depth and error of every individual transit event with adequate coverage."""
    ph = _phase(lc.t, period, t0)
    epoch = np.round((lc.t - t0) / period).astype(np.int64)
    epoch -= epoch.min()
    n = int(epoch.max()) + 1
    w = 1.0 / lc.e**2
    inn = np.abs(ph) < 0.5 * dur
    out = (np.abs(ph) > 0.75 * dur) & (np.abs(ph) < 3.0 * dur)
    wi = np.bincount(epoch[inn], weights=w[inn], minlength=n)
    wfi = np.bincount(epoch[inn], weights=(w * lc.f)[inn], minlength=n)
    cov = np.bincount(epoch[inn], weights=lc.dt[inn], minlength=n) / dur
    cnt_in = np.bincount(epoch[inn], minlength=n)
    wo = np.bincount(epoch[out], weights=w[out], minlength=n)
    wfo = np.bincount(epoch[out], weights=(w * lc.f)[out], minlength=n)
    cnt_out = np.bincount(epoch[out], minlength=n)
    edge = np.full(n, np.inf)
    np.minimum.at(edge, epoch[inn], lc.edge[inn])
    valid = (cov >= 0.5) & (cnt_in >= 2) & (cnt_out >= 4)
    with np.errstate(invalid="ignore", divide="ignore"):
        depth = wfo / wo - wfi / wi
        err = np.sqrt(1.0 / wi + 1.0 / wo)
    ids = np.flatnonzero(valid)
    return ids, depth[valid], err[valid], edge[valid]


def _wmean(v, e):
    w = 1.0 / e**2
    return float((w * v).sum() / w.sum()), float(1.0 / np.sqrt(w.sum()))


def characterize(lc: LightCurve, peak: dict, star: dict) -> dict:
    """Compute every vetting metric for one detected signal."""
    P, t0, dur = peak["period"], peak["t0"], peak["duration"]
    w = 1.0 / lc.e**2
    m: dict = dict(peak)

    depth, depth_err = box_depth(lc.t, lc.f, w, P, t0, dur)
    m["depth"] = depth
    m["depth_ppm"] = depth * 1e6
    m["q"] = dur / P

    # --- red-noise-aware significance, secondary eclipse, uniqueness -------------
    offset, scan, scan_err, clear = phase_scan(lc.t, lc.f, w, P, t0, dur)
    sigma_white = depth_err
    if clear.sum() >= 8:
        vals = scan[clear]
        sigma_red = 1.4826 * float(np.median(np.abs(vals - np.median(vals))))
        sigma = max(sigma_red, sigma_white)
        i_sec = int(np.flatnonzero(clear)[np.argmax(vals)])
        m["sec_sigma"] = float(scan[i_sec] / sigma)
        m["sec_depth_ppm"] = float(scan[i_sec] * 1e6)
        m["sec_phase"] = float(offset[i_sec] / P)
        m["pos_sigma"] = float(-np.min(vals) / sigma)  # strongest brightening
    else:
        sigma_red, sigma = np.nan, sigma_white
        m["sec_sigma"] = m["sec_depth_ppm"] = m["sec_phase"] = m["pos_sigma"] = np.nan
    m["snr"] = float(depth / sigma) if sigma and np.isfinite(sigma) else np.nan
    m["snr_white"] = float(depth / sigma_white) if sigma_white else np.nan
    m["red_noise_ratio"] = float(sigma_red / sigma_white) if np.isfinite(sigma_red) and sigma_white else np.nan

    # --- individual transits: count, consistency, odd/even ----------------------
    ids, d_i, e_i, edge_i = per_transit(lc, P, t0, dur)
    m["n_transits"] = int(len(ids))
    if len(ids) >= 2:
        ses2 = (d_i / e_i) ** 2
        m["max_event_frac"] = float(ses2.max() / ses2.sum())
        # Matched-filter view: the folded SNR is sum(d*w)/sqrt(sum(w)). Removing events and
        # recomputing shows how much of the detection rests on its strongest few.
        w_i = 1.0 / e_i**2
        contrib = d_i * w_i
        total = contrib.sum() / np.sqrt(w_i.sum())
        order = np.argsort(contrib)[::-1]

        def without(k: int) -> float:
            keep = order[k:]
            if len(keep) == 0 or total <= 0 or not np.isfinite(m["snr"]):
                return np.nan
            return float(m["snr"] * (contrib[keep].sum() / np.sqrt(w_i[keep].sum())) / total)

        m["snr_without_best"] = without(1)
        # Is the signal concentrated in a few events? Dropping the strongest quarter always costs
        # something, and a lot when single events are buried in noise (the "strongest" are then
        # just lucky draws). So compare with simulations of a uniform dip of the same mean depth
        # and this star's own per-event noise, instead of using a fixed ratio.
        m["concentration_z"] = np.nan
        if len(ids) >= 6 and total > 0:
            n_top = int(round(len(ids) / 4.0))

            def remaining(d):
                c = d * w_i
                keep = np.argsort(c)[::-1][n_top:]
                return c[keep].sum() / np.sqrt(w_i[keep].sum())

            scale = max(1.0, m["red_noise_ratio"]) if np.isfinite(m["red_noise_ratio"]) else 1.0
            mean_depth = contrib.sum() / w_i.sum()
            rng = np.random.default_rng(20261125)
            sims = np.array([remaining(mean_depth + scale * e_i * rng.standard_normal(len(ids))) for _ in range(300)])
            if sims.std() > 0:
                m["concentration_z"] = float((remaining(d_i) - sims.mean()) / sims.std())
        m["frac_dips"] = float(np.mean(d_i > 0))
        dbar, _ = _wmean(d_i, e_i)
        m["depth_chi2"] = float((((d_i - dbar) / e_i) ** 2).sum() / (len(ids) - 1))
        # Events hugging the ends of spacecraft orbits are often scattered-light or thermal ramps.
        # A real signal survives without them. (Counting them is not enough: a planet whose period
        # is commensurate with the 13.7-day orbit legitimately returns to the same orbit phase.)
        at_edge = edge_i < EDGE_DAYS
        m["n_edge"] = int(at_edge.sum())
        m["edge_frac"] = float(at_edge.mean())
        m["snr_without_edge"] = float(m["snr"] * np.sqrt(ses2[~at_edge].sum() / ses2.sum())) if np.isfinite(m["snr"]) else np.nan
        odd, even = ids % 2 == 1, ids % 2 == 0
        if odd.sum() >= 1 and even.sum() >= 1:
            do, eo = _wmean(d_i[odd], e_i[odd])
            de, ee = _wmean(d_i[even], e_i[even])
            scale = max(1.0, m["red_noise_ratio"]) if np.isfinite(m["red_noise_ratio"]) else 1.0
            m["odd_even_sigma"] = float(abs(do - de) / (np.hypot(eo, ee) * scale))
            m["odd_depth_ppm"], m["even_depth_ppm"] = do * 1e6, de * 1e6
        else:
            m["odd_even_sigma"] = np.nan
    else:
        m["max_event_frac"] = m["frac_dips"] = m["depth_chi2"] = m["edge_frac"] = m["odd_even_sigma"] = np.nan
        m["snr_without_best"] = m["snr_without_edge"] = m["concentration_z"] = np.nan
        m["n_edge"] = 0

    # --- aperture test: an off-target source gets deeper in a bigger aperture ----
    ds, es = box_depth(lc.t, lc.fs, w, P, t0, dur)
    dl, el = box_depth(lc.t, lc.fl, w, P, t0, dur)
    m["depth_small_ppm"], m["depth_large_ppm"] = ds * 1e6, dl * 1e6
    if np.isfinite(ds) and np.isfinite(dl) and ds > 0:
        scale = max(1.0, m["red_noise_ratio"]) if np.isfinite(m["red_noise_ratio"]) else 1.0
        m["aperture_ratio"] = float(dl / ds)
        m["aperture_sigma"] = float((dl - ds) / (np.hypot(es, el) * scale))
    else:
        m["aperture_ratio"] = m["aperture_sigma"] = np.nan

    # --- centroid shift during transit ------------------------------------------
    cx, ex = box_depth(lc.t, lc.x, np.ones_like(lc.t), P, t0, dur)
    cy, ey = box_depth(lc.t, lc.y, np.ones_like(lc.t), P, t0, dur)
    sx, sy = np.nanstd(lc.x), np.nanstd(lc.y)
    if np.isfinite(cx) and np.isfinite(cy) and sx > 0 and sy > 0:
        m["centroid_sigma"] = float(np.hypot(cx / (ex * sx), cy / (ey * sy)))
        m["centroid_shift_mpix"] = float(np.hypot(cx, cy) * 1e3)
        # Shift per unit depth = how far from the target the dimming source sits.
        m["source_dist_arcsec"] = float(np.hypot(cx, cy) / depth * PIXEL_ARCSEC) if depth > 0 else np.nan
    else:
        m["centroid_sigma"] = m["centroid_shift_mpix"] = m["source_dist_arcsec"] = np.nan

    # --- is it better described by a sinusoid (variability, contact binary)? -----
    ph = 2 * np.pi * (lc.t - t0) / P
    yv = lc.f * np.sqrt(w)
    chi_sine = np.inf
    for k in (1, 2, 3, 4):  # pulsators and contact binaries fold into several cycles per "orbit"
        A = np.column_stack([np.ones_like(ph), np.sin(k * ph), np.cos(k * ph)]) * np.sqrt(w)[:, None]
        coef, *_ = np.linalg.lstsq(A, yv, rcond=None)
        chi_sine = min(chi_sine, float(((yv - A @ coef) ** 2).sum()))
    inn = (np.abs(_phase(lc.t, P, t0)) < 0.5 * dur).astype(float)
    B = np.column_stack([np.ones_like(ph), inn]) * np.sqrt(w)[:, None]
    coefb, *_ = np.linalg.lstsq(B, yv, rcond=None)
    chi_box = float(((yv - B @ coefb) ** 2).sum())
    chi_flat = float((w * (lc.f - np.average(lc.f, weights=w)) ** 2).sum())
    m["sine_vs_box"] = float((chi_flat - chi_sine) / max(chi_flat - chi_box, 1e-12))

    # --- physical plausibility ---------------------------------------------------
    rad = star.get("rad")
    rad = float(rad) if rad is not None and np.isfinite(rad) and rad > 0 else np.nan
    m["rp_rjup"] = float(R_SUN_IN_R_JUP * rad * np.sqrt(max(depth, 0))) if np.isfinite(rad) else np.nan
    m["rp_rearth"] = float(R_SUN_IN_R_EARTH * rad * np.sqrt(max(depth, 0))) if np.isfinite(rad) else np.nan
    m["dur_hours"] = dur * 24.0
    m["teq_k"] = equilibrium_temperature(star, P)
    m["rp_max_rjup"] = max_planet_radius(m["teq_k"])
    m["dur_ratio"] = float(dur / expected_duration(P, stellar_density(star)))
    return m


REMEASURE_MIN_RATIO = 0.6
PHASE_AMP_PPM = 1500.0       # orbit-locked variation larger than this is not a planet's doing
PHASE_AMP_CONTRAST = 5.0     # ...provided it stands out from variability at other periods
CONTROL_PERIOD_FACTORS = (0.61, 0.69, 0.77, 0.87, 1.15, 1.29, 1.43, 1.61)


def _sine_amplitude(t, f, w, period: float) -> float:
    ph = 2 * np.pi * t / period
    A = np.column_stack([np.ones_like(ph), np.sin(ph), np.cos(ph)]) * np.sqrt(w)[:, None]
    coef, *_ = np.linalg.lstsq(A, f * np.sqrt(w), rcond=None)
    return float(np.hypot(coef[1], coef[2]))


def remeasure(raws: list[dict], cand: dict, star: dict) -> dict:
    """Second look at a surviving candidate, starting again from the undetrended flux.

    The search runs on light curves that were filtered without knowing where the transits
    are. That filtering does two things to a real eclipse: it makes it shallower, and it
    erases any brightness variation locked to the orbit. Both matter, because a deeper
    eclipse means a bigger companion, and a star that varies by a percent in step with
    the orbit has a stellar companion (tidally locked spots, tidal distortion, or
    reflected light), not a planet.
    """
    from .lightcurve import prepare

    P, t0, dur = cand["period"], cand["t0"], cand["duration"]
    mask = (P, t0, 1.6 * dur)
    out: dict = {}
    # 1. Depth with the transit excluded from the trend fit.
    lc = prepare(raws, window_days=1.0, transit_mask=mask)
    if lc is not None and len(lc) > 300:
        m = characterize(lc, {"period": P, "t0": t0, "duration": dur}, star)
        out.update(depth_masked_ppm=m["depth_ppm"], rp_rjup_masked=m["rp_rjup"], rp_rearth_masked=m["rp_rearth"])
    # 2. Variation locked to the orbit, with a filter long enough to leave it intact.
    lc3 = prepare(raws, window_days=max(3.0, 1.8 * P), edge_trim_days=0.5, transit_mask=mask)
    if lc3 is not None and len(lc3) > 300:
        oot = np.abs(_phase(lc3.t, P, t0)) > 0.8 * dur
        t, f, w = lc3.t[oot], lc3.f[oot], 1.0 / lc3.e[oot] ** 2
        amp = _sine_amplitude(t, f, w, P)
        amp2 = _sine_amplitude(t, f, w, 0.5 * P)  # twice per orbit: tidal distortion
        control = float(np.median([_sine_amplitude(t, f, w, P * k) for k in CONTROL_PERIOD_FACTORS]))
        out.update(phase_amp_ppm=amp * 1e6, phase_amp2_ppm=amp2 * 1e6, phase_control_ppm=control * 1e6)
    reasons = []
    rp = out.get("rp_rjup_masked")
    teq = equilibrium_temperature(star, P)
    rp_max = max_planet_radius(teq)
    if rp is not None and np.isfinite(rp) and rp > rp_max:
        cool = f" at {teq:.0f} K" if rp <= RP_MAX_RJUP else ""
        reasons.append(f"true depth is {out['depth_masked_ppm']:.0f} ppm once the eclipse is protected from the detrending: "
                       f"a {rp:.1f} R_Jup companion{cool} is a star")
    elif (rp is None or not np.isfinite(rp)) and out.get("depth_masked_ppm", 0) > DEPTH_MAX_NO_RADIUS * 1e6:
        reasons.append(f"true depth is {out['depth_masked_ppm'] / 1e4:.1f}%: too deep for a planet")
    for key, what in (("phase_amp_ppm", "once per orbit"), ("phase_amp2_ppm", "twice per orbit")):
        a, c = out.get(key), out.get("phase_control_ppm")
        if a is not None and a > PHASE_AMP_PPM and c is not None and a > PHASE_AMP_CONTRAST * c:
            reasons.append(f"the star itself varies by +-{a:.0f} ppm {what}, in step with the dips: a stellar companion")
    out["binary_reasons"] = reasons
    # Validated planets keep or gain depth here (ratio 1.0-1.6). Losing most of it means the dip
    # was a product of the first detrending, not of the star.
    out["unconfirmed_reasons"] = []
    dm = out.get("depth_masked_ppm")
    if dm is not None and np.isfinite(dm) and dm < REMEASURE_MIN_RATIO * cand["depth_ppm"]:
        out["unconfirmed_reasons"].append(f"dip shrinks from {cand['depth_ppm']:.0f} to {max(dm, 0):.0f} ppm when re-measured from undetrended flux")
    return {k: (None if isinstance(val, float) and not np.isfinite(val) else val) for k, val in out.items()}


def classify(m: dict) -> tuple[str, list[str]]:
    """Turn the metrics into a disposition and the list of reasons behind it.

    PC   planet candidate: passed every test
    EB   eclipsing binary (too big, secondary eclipse, or odd/even mismatch)
    VAR  variability rather than a transit
    OFF  signal comes from a neighbouring star
    FA   false alarm: systematics or noise
    LOW  below the significance threshold
    """
    flags: list[str] = []

    def val(key):
        v = m.get(key)
        return v if v is not None and np.isfinite(v) else np.nan

    snr, ntr = val("snr"), m.get("n_transits", 0)
    if not np.isfinite(snr) or val("depth") <= 0:
        return "LOW", ["no measurable dip"]
    if ntr < 2:
        return "LOW", ["fewer than 2 transits observed"]
    if snr < SNR_MIN:
        return "LOW", [f"SNR {snr:.1f} < {SNR_MIN}"]
    if ntr == 2 and snr < SNR_MIN_TWO_TRANSITS:
        return "LOW", [f"only 2 transits and SNR {snr:.1f} < {SNR_MIN_TWO_TRANSITS}"]

    label = "PC"
    # Eclipsing binary
    rp_max = val("rp_max_rjup") if np.isfinite(val("rp_max_rjup")) else RP_MAX_RJUP
    if val("rp_rjup") > RP_MAX_RJUP:
        flags.append(f"companion radius {val('rp_rjup'):.1f} R_Jup is stellar"); label = "EB"
    elif val("rp_rjup") > rp_max:
        flags.append(f"companion radius {val('rp_rjup'):.1f} R_Jup is too large for a planet this cool "
                     f"({val('teq_k'):.0f} K; only strongly heated planets exceed {rp_max:.1f}): a small star"); label = "EB"
    elif not np.isfinite(val("rp_rjup")) and val("depth") > DEPTH_MAX_NO_RADIUS:
        flags.append(f"depth {val('depth') * 100:.1f}% too deep for a planet"); label = "EB"
    if val("odd_even_sigma") > ODD_EVEN_SIGMA:
        flags.append(f"odd/even depths differ at {val('odd_even_sigma'):.1f} sigma (true period is double)"); label = "EB"
    if val("sec_sigma") > SECONDARY_SIGMA and val("sec_sigma") > 1.5 * val("pos_sigma"):
        flags.append(f"secondary eclipse at phase {val('sec_phase'):.2f} ({val('sec_sigma'):.1f} sigma)"); label = "EB"
    elif val("sec_sigma") > SECONDARY_HINT and val("sec_sigma") > 1.5 * val("pos_sigma"):
        flags.append(f"possible secondary eclipse at phase {val('sec_phase'):.2f} ({val('sec_sigma'):.1f} sigma)")
    # Variability
    if val("sine_vs_box") > 0.9:
        flags.append("a sinusoid fits as well as a transit"); label = "VAR" if label == "PC" else label
    if val("q") > 0.25:
        flags.append("dip lasts more than a quarter of the orbit"); label = "VAR" if label == "PC" else label
    if val("pos_sigma") > 0.6 * snr and val("pos_sigma") > 4.5:
        flags.append("brightenings as strong as the dip"); label = "VAR" if label == "PC" else label
    # Off-target
    ap_big = val("aperture_sigma") > APERTURE_SIGMA and val("aperture_ratio") > APERTURE_RATIO
    # A faint real planet reached 2.1x with its centroid on target, so between 2.0x and 2.5x
    # the centroid has to agree before the signal is called off-target.
    if ap_big and (val("aperture_ratio") > APERTURE_EXTREME or val("source_dist_arcsec") > SOURCE_DIST_HINT):
        flags.append(f"depth grows {val('aperture_ratio'):.2f}x in the large aperture (off-target source)")
        label = "OFF" if label == "PC" else label
    elif val("aperture_sigma") > APERTURE_SIGMA and val("aperture_ratio") > APERTURE_HINT:
        flags.append(f"depth grows {val('aperture_ratio'):.2f}x in the large aperture (possible nearby source)")
    if val("centroid_sigma") > CENTROID_SIGMA and val("source_dist_arcsec") > SOURCE_DIST_ARCSEC:
        flags.append(f"light centroid shifts in transit: source is ~{val('source_dist_arcsec'):.0f}\" from the target")
        label = "OFF" if label == "PC" else label
    elif val("centroid_sigma") > CENTROID_SIGMA and val("source_dist_arcsec") > SOURCE_DIST_HINT:
        flags.append(f"centroid hints at a source ~{val('source_dist_arcsec'):.0f}\" from the target")
    # Systematics / noise
    if val("snr_without_best") < SNR_MIN_WITHOUT_BEST:
        flags.append(f"not significant without its strongest event ({val('snr_without_best'):.1f} sigma)")
        label = "FA" if label == "PC" else label
    if val("concentration_z") < CONCENTRATION_Z:
        flags.append(f"a few of the {ntr} events carry the signal ({-val('concentration_z'):.0f} sigma more concentrated than a uniform dip)")
        label = "FA" if label == "PC" else label
    if ntr <= SPACECRAFT_MAX_TRANSITS and any(abs(val("period") / p - 1.0) < SPACECRAFT_TOL for p in SPACECRAFT_PERIODS):
        flags.append("period matches the spacecraft orbit, with few events"); label = "FA" if label == "PC" else label
    if m.get("n_edge", 0) >= 2 and val("snr_without_edge") < SNR_MIN_WITHOUT_BEST:
        flags.append(f"not significant without the {m['n_edge']} events at the ends of spacecraft orbits ({val('snr_without_edge'):.1f} sigma)")
        label = "FA" if label == "PC" else label
    if val("frac_dips") < 0.6:
        flags.append("many predicted transits show no dip"); label = "FA" if label == "PC" else label
    if val("dur_ratio") > 1.8:
        flags.append(f"duration {val('dur_ratio'):.1f}x longer than this star allows"); label = "FA" if label == "PC" else label
    # Cautions that do not change the disposition
    if val("dur_ratio") < 0.4:
        flags.append("very short duration (grazing, or a smaller/denser host than catalogued)")
    if 1.5 < val("rp_rjup") <= rp_max:
        flags.append("radius at the upper end for a planet: could be a brown dwarf or small star")
    if ntr == 2:
        flags.append("only two transits")
    return label, flags
