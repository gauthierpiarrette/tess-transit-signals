"""Per-star driver: download every sector, search, vet, and return one result record."""
from __future__ import annotations

import time
from concurrent.futures import ThreadPoolExecutor

import numpy as np

from .lightcurve import DownloadError, LightCurve, fetch_sector, prepare
from .search import refine, same_signal, search, stellar_density
from .vetting import RP_MAX_RJUP, SECONDARY_HINT, characterize, classify, remeasure


def load_raw(tic: int, sectors: list[int], threads: int = 4) -> tuple[list[dict], int]:
    """Download every sector. Returns (raw sector tables, number of download failures)."""
    failures = 0

    def get(s):
        nonlocal failures
        try:
            return fetch_sector(tic, s)
        except DownloadError:
            failures += 1
            return None

    with ThreadPoolExecutor(max_workers=threads) as ex:
        raws = [r for r in ex.map(get, sectors) if r is not None]
    return raws, failures


def load_star(tic: int, sectors: list[int], window_days: float = 1.0) -> tuple[LightCurve | None, list[int], int]:
    """Fetch and clean all sectors. Returns (light curve, sectors found, download failures)."""
    raws, failures = load_raw(tic, sectors)
    if not raws:
        return None, [], failures
    return prepare(raws, window_days=window_days), sorted(r["sector"] for r in raws), failures


def _clean(d: dict) -> dict:
    """Make a dict JSON-safe (NaN -> None, numpy scalars -> Python)."""
    out = {}
    for k, v in d.items():
        if isinstance(v, (np.floating, float)):
            out[k] = None if not np.isfinite(v) else round(float(v), 8)
        elif isinstance(v, np.integer):
            out[k] = int(v)
        else:
            out[k] = v
    return out


def second_look(raws: list[dict], rec: dict, star: dict) -> dict:
    """Re-measure a planet-like signal from undetrended flux; demote it if it turns out to be stellar."""
    extra = _clean(remeasure(raws, rec, star))
    reasons = extra.get("binary_reasons", [])
    if reasons:
        # Keep binary_reasons on the record: it marks a signal that passed every planet test and
        # was only unmasked here, which is what makes it worth reporting as a new binary.
        extra.update(disposition="EB", flags=list(rec.get("flags", [])) + reasons)
    elif extra.get("unconfirmed_reasons"):
        extra.update(disposition="FA", flags=list(rec.get("flags", [])) + extra["unconfirmed_reasons"])
    return extra


# When several peaks are vetted, a clean planet candidate outranks a louder impostor on the same star.
_RANK = {"PC": 3, "EB": 2, "OFF": 2, "VAR": 1, "FA": 1, "LOW": 0}
SHORT_WINDOW_DAYS = 0.4


def _vet_peak(lc: LightCurve, peak: dict, star: dict, rho: float) -> dict:
    """Measure one peak. If it shows an equal dip half an orbit later, the true period is probably half."""
    m = characterize(lc, peak, star)
    sec_sigma, sec_phase = m.get("sec_sigma"), m.get("sec_phase")
    if sec_sigma is not None and np.isfinite(sec_sigma) and sec_sigma > SECONDARY_HINT and abs(sec_phase - 0.5) < 0.02:
        half = refine(lc, 0.5 * peak["period"], peak["duration"], rho, 2.0 * float(np.median(lc.dt)))
        half.update(sde=peak.get("sde"), coarse_period=peak.get("coarse_period"))
        m2 = characterize(lc, half, star)
        if np.isfinite(m2.get("snr", np.nan)) and m2["snr"] >= m["snr"]:
            return m2
    return m


def analyze(lc: LightCurve, star: dict) -> dict:
    """Search a prepared light curve and vet the strongest signals."""
    rho = stellar_density(star)
    peaks, summary = search(lc, rho=rho)
    rec: dict = {"n_points": len(lc), "baseline_days": round(lc.baseline, 1), "obs_days": round(lc.obs_days, 1),
                 "noise_ppm": round(float(np.median(lc.e)) * 1e6, 0), **summary}
    if not peaks:
        rec.update(disposition="LOW", flags=["no periodic signal"])
        return rec
    vetted = []
    for p in peaks:
        m = _vet_peak(lc, p, star, rho)
        label, flags = classify(m)
        snr = m["snr"] if m.get("snr") is not None and np.isfinite(m["snr"]) else -np.inf
        vetted.append({"rank": _RANK[label], "snr": snr, "label": label, "flags": flags, "m": m})
    # Every signal also appears at multiples and fractions of its period, where it misleads:
    # at 5x a planet's own transits look like secondary eclipses, at 1/5 a binary's eclipses
    # are diluted to planet size. The true period is the family member with the highest SNR,
    # so keep only that one from each harmonic family.
    def in_transit(m):
        return np.abs((lc.t - m["t0"] + 0.5 * m["period"]) % m["period"] - 0.5 * m["period"]) < 0.5 * m["duration"]

    def same_events(a, b) -> bool:
        """With few events and long gaps, aliases appear at arbitrary ratios; they reuse the same dips."""
        ia, ib = in_transit(a), in_transit(b)
        return ia.sum() > 0 and (ia & ib).sum() > 0.4 * min(ia.sum(), ib.sum())

    families: list[dict] = []
    for v in sorted(vetted, key=lambda v: -v["snr"]):
        if not any(same_signal(v["m"]["period"], f["m"]["period"]) or same_events(v["m"], f["m"]) for f in families):
            families.append(v)
    best = max(families, key=lambda v: (v["rank"], v["snr"]))
    flags = list(best["flags"])
    for f in families:
        if f is not best and f["label"] in ("EB", "OFF", "VAR") and f["snr"] >= 8.0:
            flags.append(f"the same star also shows a separate {f['label']} signal at {f['m']['period']:.4f} d")
    rec.update(_clean(best["m"]))
    rec.update(disposition=best["label"], flags=flags, other_periods=[round(f["m"]["period"], 5) for f in families if f is not best])
    if best["label"] == "EB":
        # Clean in every respect except being too large for a cool planet: a well-measured small
        # star. Mark it so the vetting stage checks whether it is catalogued and reports it.
        if classify({**best["m"], "rp_max_rjup": RP_MAX_RJUP})[0] == "PC":
            rec["binary_reasons"] = [f for f in best["flags"] if "too large for a planet this cool" in f]
    return rec


def _variability_dominated(rec: dict) -> bool:
    """True when the first pass was swamped by stellar variability rather than finding a clean dip."""
    if rec.get("disposition") == "VAR":
        return True
    red, sine = rec.get("red_noise_ratio"), rec.get("sine_vs_box")
    return rec.get("disposition") == "LOW" and ((red is not None and red > 3.0) or (sine is not None and sine > 0.9))


def inject(raws: list[dict], star: dict, inj: dict) -> float:
    """Multiply a limb-darkened transit into every flux column of the raw sectors, in place. Returns the mid-transit depth.

    `inj` needs rp_rearth, period, t0 and b. The same factor goes into both apertures and the
    undetrended flux, as for a planet on the target itself. QLP's own detrending has already
    been applied to the archive flux, so its effect on a real transit is not reproduced.
    """
    import batman

    from .transitfit import a_over_rs, limb_darkening
    from .vetting import R_SUN_IN_R_EARTH

    rad, mass = float(star["rad"]), float(star["mass"])
    pars = batman.TransitParams()
    pars.t0, pars.per, pars.rp = float(inj["t0"]), float(inj["period"]), float(inj["rp_rearth"]) / (rad * R_SUN_IN_R_EARTH)
    pars.a = a_over_rs(pars.per, mass / rad ** 3)
    pars.inc = float(np.degrees(np.arccos(min(float(inj["b"]) / pars.a, 1.0))))
    pars.ecc, pars.w, pars.limb_dark = 0.0, 90.0, "quadratic"
    teff = star.get("teff")
    pars.u = list(limb_darkening(float(teff) if teff is not None and np.isfinite(float(teff)) and float(teff) > 0 else None))
    depth = 0.0
    for raw in raws:
        ok = np.isfinite(raw["t"])
        if ok.sum() < 10:
            continue
        dt = float(np.median(np.diff(np.sort(raw["t"][ok]))))
        model = np.ones_like(raw["t"])
        model[ok] = batman.TransitModel(pars, raw["t"][ok], supersample_factor=max(1, int(round(dt * 1440.0 / 2.0))), exp_time=dt).light_curve(pars)
        depth = max(depth, float(1.0 - model.min()))
        for key in ("f", "fs", "fl", "fraw"):
            raw[key] = raw[key] * model
    return depth


def process_star(star: dict) -> dict:
    """Full pipeline for one target. `star` needs tic and sectors; rad/mass/tmag are used if present."""
    tic = int(star["tic"])
    t_start = time.time()
    star = dict(star)
    rec = {"tic": tic}
    try:
        raws, failures = load_raw(tic, [int(s) for s in star["sectors"]])
        if star.get("inject") and raws:
            rec["injected_depth_ppm"] = round(1e6 * inject(raws, star, star["inject"]), 1)
        if star.get("invert") and raws:
            # Null test: flip every flux column about its median, so brightenings become dips. Whatever the
            # search then calls a planet candidate cannot be a transit.
            for raw in raws:
                for key in ("f", "fs", "fl", "fraw"):
                    raw[key] = 2.0 * np.nanmedian(raw[key]) - raw[key]
            rec["inverted"] = True
        # The light-curve headers carry catalogue values; use them for anything the target list lacks.
        if raws:
            for key, hdr in (("rad", "radius"), ("teff", "teff"), ("tmag", "tessmag"), ("ra", "ra"), ("dec", "dec")):
                v = star.get(key)
                if v is None or (isinstance(v, float) and not np.isfinite(v)):
                    star[key] = raws[-1].get(hdr)
        rec.update({k: star.get(k) for k in ("ra", "dec", "tmag", "teff", "rad", "mass", "dist")})
        rec.update(sectors=sorted(r["sector"] for r in raws), download_failures=failures)
        lc = prepare(raws) if raws else None
        if lc is None or len(lc) < 300:
            rec.update(disposition="NODATA", flags=["no usable light curve"])
        else:
            first = analyze(lc, star)
            first["detrend_window_days"] = 1.0
            if _variability_dominated(first):
                # Variable star: filter harder (still preserves transits up to ~4 h) and search again.
                lc2 = prepare(raws, window_days=SHORT_WINDOW_DAYS)
                if lc2 is not None and len(lc2) >= 300:
                    second = analyze(lc2, star)
                    second["detrend_window_days"] = SHORT_WINDOW_DAYS
                    if _RANK[second["disposition"]] > _RANK[first["disposition"]]:
                        first = second
            if first["disposition"] == "PC":
                first.update(second_look(raws, first, star))
            rec.update(first)
    except Exception as exc:  # never let one star kill a batch
        rec.update(disposition="ERROR", flags=[f"{type(exc).__name__}: {exc}"[:200]])
    rec["seconds"] = round(time.time() - t_start, 1)
    return rec
