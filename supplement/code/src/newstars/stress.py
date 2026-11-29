"""Stress test for one candidate: every check that archival data allow, before anyone points a telescope at it.

The search pipeline asks "could this be a planet?" and is deliberately generous. This module
asks the opposite question, "what else could it be?", and goes after each alternative with a
dedicated measurement:

    where the dip comes from         difference images, to a few arcseconds
    whether alternate dips differ    two stars eclipsing each other at twice the period
    whether the dip's shape fits     the star's density, measured from the transit itself
    how heavy the companion is       tidal ripple of the host star
    how likely a planet is overall   TRICERATOPS false-positive probability (optional)
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from . import fpp as fpp_mod
from . import pixels, transitfit
from .catalogs import gaia_cone, gaia_star
from .pipeline import load_raw

ODD_EVEN_SIGMA_IMAGES = 3.5      # alternate transits differ: significance from our own photometry...
ODD_EVEN_SIGMA_CURVE = 2.5       # ...which the archive light curve must back up, with the same sign
ODD_EVEN_SIGMA_ALONE = 5.0       # or either measurement alone, if overwhelming
# Source position. Of 38 confirmed planets the largest measured offset was 6.0"; known blends start at 6.2".
OFFSET_SIGMA, OFFSET_ARCSEC, OFFSET_HINT_ARCSEC = 3.0, 7.0, 4.0
DETECT_SIGMA = 5.0               # the missing light must be at least this significant in the images to be located at all
CENTROID_MIN_SIGMA = 8.0         # ...and this significant before a free-floating position is trusted
OFFTARGET_DCHI2 = 16.0           # another star must fit better than the target by this much (4 sigma) to take the blame
RIVAL_DCHI2 = 9.0                # a star within this of the target's fit cannot be told apart from it
UNRESOLVED_ARCSEC = 6.0          # nor can any star this close: confirmed planets were measured up to 6" off their own star
SHAPE_DCHI2 = 9.0                # how much worse the best fit on this star may be than the best fit on any star
STAR_MASS_MJUP, BROWN_DWARF_MJUP = 80.0, 13.0
STAR_MIN_RJUP = 0.7              # the smallest stars and brown dwarfs measure about 0.8 Jupiter radii
DENSITY_SIGMA = 2.0             # density from the transit against the catalogue: a caution beyond this
GRAZING_PROB = 0.5
RP_MAX_RJUP = 2.0                # the largest planets known
# Outright rejection needs a margin that survives rerunning: the size limit of a grazing fit and
# TRICERATOPS' probability both move by a few percent from one Monte Carlo run to the next.
RP_REJECT_RJUP = 2.5
FPP_REJECT = 0.99
RUWE_BINARY = 1.4


def _missing(v) -> bool:
    try:
        return v is None or not np.isfinite(float(v)) or float(v) <= 0     # the TESS Input Catalog writes -1 for "unknown"
    except (TypeError, ValueError):
        return True


def _fill_star(star: dict, gstar: dict) -> list[str]:
    """Fill radius, mass and temperature in place when the TESS Input Catalog lacks them. Returns what was filled, in words."""
    notes = []
    for key, gkey, what in (("rad", "radius_flame", "radius"), ("mass", "mass_flame", "mass"), ("teff", "teff_gspphot", "temperature")):
        if _missing(star.get(key)):
            star[key] = None
            if not _missing(gstar.get(gkey)):
                star[key] = float(gstar[gkey])
                notes.append(f"{what} from Gaia")
    if star["mass"] is None and star["teff"] is not None:
        star["mass"] = float(np.clip((float(star["teff"]) / 5772.0) ** 1.6, 0.3, 1.6))       # ordinary dwarfs, good to ~15%
        notes.append("mass estimated from the temperature, as for an ordinary dwarf star")
    elif star["mass"] is None and star["rad"] is not None:
        star["mass"] = float(np.clip(float(star["rad"]) ** 1.25, 0.1, 1.6))
        notes.append("mass estimated from the radius, as for an ordinary dwarf star")
    if star["rad"] is None or star["mass"] is None:
        raise ValueError("neither the TESS Input Catalog nor Gaia gives this star's radius and mass")
    return notes


def stress_test(cand: dict, star: dict, fpp_runs: int = 3, log=print, seed: int = 7, invert: bool = False) -> dict:
    """Run every check on one candidate. `cand` needs tic, ra, dec, period, t0, duration, sectors."""
    tic, ra, dec = int(cand["tic"]), float(cand["ra"]), float(cand["dec"])
    from . import code_fingerprint

    res: dict = dict(tic=tic, ra=ra, dec=dec, sectors=list(cand["sectors"]), errors=[], code=code_fingerprint(), seed=int(seed),
                     search=dict(period=cand["period"], t0=cand["t0"], duration=cand["duration"], depth_ppm=cand.get("depth_ppm")))

    log(f"TIC {tic}: Gaia neighbours and stellar parameters")
    gaia, gstar, target_g = None, {}, None
    try:
        gaia = gaia_cone(ra, dec, 1.6)
        gaia.attrs.update(ra=ra, dec=dec)
        if len(gaia) and gaia.iloc[0]["sep_arcsec"] < 2.0:
            target_g = float(gaia.iloc[0]["phot_g_mean_mag"])
            gstar = gaia_star(gaia.iloc[0]["source_id"])
    except Exception as exc:  # noqa: BLE001
        res["errors"].append(f"Gaia: {exc!r}")
    star = {**star, "rho_gaia": gstar.get("rho_gaia")}
    filled = _fill_star(star, gstar)
    res["star"] = dict(tmag=star.get("tmag"), teff=star.get("teff"), rad=star.get("rad"), mass=star.get("mass"), filled=filled,
                       rho_tic=float(star["mass"]) / float(star["rad"]) ** 3, rho_gaia=gstar.get("rho_gaia"), gaia=gstar)
    res["star"]["rho_reference"], res["star"]["rho_ln_sigma"] = transitfit.reference_density(star)

    log("  light curves, transit-shape fits")
    raws, _ = load_raw(tic, cand["sectors"])
    if invert:
        # Null test: light curves and images flipped, so that only a false alarm can be tested (see `newstars search --invert`).
        for raw in raws:
            for key in ("f", "fs", "fl", "fraw"):
                raw[key] = 2.0 * np.nanmedian(raw[key]) - raw[key]
        res["inverted"] = True
    lc = transitfit.masked_curve(raws, cand)
    eph = dict(cand)
    try:
        free = transitfit.fit_transit(lc, cand, star, density_prior=False, seed=seed)
        prior = transitfit.fit_transit(lc, cand, star, density_prior=True, seed=seed)
        res["fit_free"], res["fit_prior"] = _strip(free), _strip(prior)
        res["template"] = transitfit.template_depths(lc, prior)
        res["transits"] = transitfit.missing_transits(lc, prior)
        eph.update(period=prior["best"]["period"], t0=prior["best"]["t0"])
        res["_plot_fit"] = prior
    except Exception as exc:  # noqa: BLE001
        res["errors"].append(f"transit fit: {exc!r}")
    res["ephemeris"] = dict(period=eph["period"], t0=eph["t0"])
    res["_lc"] = lc

    log("  phase curve (companion mass)")
    try:
        res["phase"] = transitfit.phase_curve(raws, eph, star)
    except Exception as exc:  # noqa: BLE001
        res["errors"].append(f"phase curve: {exc!r}")

    log("  images: where the dip comes from, and odd against even transits")
    try:
        seen = pixels.visible_neighbours(gaia, target_g) if gaia is not None and target_g is not None else None
        loc = pixels.localise(ra, dec, cand["sectors"], eph["period"], eph["t0"], cand["duration"], neighbours=seen, invert=invert)
        res["localisation"] = loc
        res["errors"] += loc.get("failures", [])
        res["odd_even_images"] = pixels.odd_even(loc["events"])
        if gaia is not None and target_g is not None and loc.get("sectors"):
            depth = (cand.get("depth_masked_ppm") or cand.get("depth_ppm") or 1000.0) * 1e-6
            res["sources"] = pixels.assess_sources(loc, gaia, target_g, depth)
    except Exception as exc:  # noqa: BLE001
        res["errors"].append(f"images: {exc!r}")

    res["verdict"] = verdict(res)            # first pass decides whether neighbours may be dropped below
    if fpp_runs > 0 and fpp_mod.available():
        log("  TRICERATOPS false-positive probability")
        on_target = res["verdict"]["on_target"]
        runs = {}
        # Hand over the star's properties ourselves: TRICERATOPS has none of its own for stars the catalogue left blank.
        variants = [("TESS Input Catalog star", {k: star.get(k) for k in ("mass", "rad", "teff")})]
        if gstar.get("mass_flame") and gstar.get("radius_flame"):
            logg = 4.438 + np.log10(gstar["mass_flame"] / gstar["radius_flame"] ** 2)
            variants.append(("Gaia star", dict(mass=gstar["mass_flame"], rad=gstar["radius_flame"],
                                               teff=gstar.get("teff_gspphot") or star.get("teff"), logg=logg)))
        for name, override in variants:
            try:
                t14 = res["fit_prior"]["t14_hours"]["median"] / 24.0 if res.get("fit_prior") else 1.3 * cand["duration"]
                runs[name] = fpp_mod.run(tic, cand["sectors"], lc, eph["period"], eph["t0"], t14, star=override,
                                         on_target=on_target, n_runs=fpp_runs, seed=seed)
            except Exception as exc:  # noqa: BLE001
                res["errors"].append(f"TRICERATOPS ({name}): {exc!r}")
        if runs:
            res["fpp"] = runs
            res["verdict"] = verdict(res)
    return res


def _strip(fit: dict) -> dict:
    return {k: v for k, v in fit.items() if k not in ("chain", "data")}


def periods_fitting_star(res: dict) -> list[float]:
    """Of the periods the data still allow, those for which the dip's duration suits this star.

    At a fixed dip duration the stellar density a transit implies grows in proportion to the
    period, so the density measured at the searched period can be rescaled to each alternative.
    """
    al = ((res.get("transits") or {}).get("aliases") or {})
    free, star = res.get("fit_free"), res.get("star") or {}
    if not al.get("allowed") or not free:
        return []
    rho = free["rho"]
    spread = 0.5 * np.log((rho["median"] + rho["plus"]) / max(rho["median"] - rho["minus"], 1e-3))
    sigma = float(np.hypot(star.get("rho_ln_sigma", 0.3), spread))
    ref = star.get("rho_reference") or free["rho_catalog"]
    return [p for p in al["allowed"] if abs(np.log(rho["median"] * p / free["best"]["period"] / ref)) < 2.0 * sigma]


def locate(loc: dict, src: dict | None) -> dict:
    """Which star is dimming? status: 'target', 'elsewhere', 'unresolved' (rivals or a suspicious offset) or 'faint'."""
    if not src:
        return dict(status="faint", messages=["no usable images to locate the source of the dip"])
    if src["detection_sigma"] < DETECT_SIGMA:
        return dict(status="faint", messages=[f"the dip is too faint in the images ({src['detection_sigma']:.1f} sigma) to say which star it comes from"])
    best = src["best_neighbour"]
    strong_centroid = "offset_arcsec" in loc and src["detection_sigma"] >= CENTROID_MIN_SIGMA
    if not src["best_is_target"] and -best["margin"] > OFFTARGET_DCHI2 and best["sep_arcsec"] >= UNRESOLVED_ARCSEC:
        return dict(status="elsewhere", message=(
            f"the missing light is centred on another star, {best['sep_arcsec']:.0f}\" from the target (Gaia G = {best['g_mag']:.1f}), "
            f"not on the target: that position fits the images better by {np.sqrt(-best['margin']):.1f} sigma. "
            f"To cause the dip that star needs eclipses {best['needed_depth']:.0%} deep, so it is an eclipsing binary"))
    if strong_centroid and loc["offset_sigma"] > OFFSET_SIGMA and loc["offset_arcsec"] > OFFSET_ARCSEC:
        return dict(status="elsewhere", message=(
            f"the missing light sits {loc['offset_arcsec']:.1f}\" from the target ({loc['offset_sigma']:.1f} sigma), "
            f"which a dip on the target itself does not do"))
    messages = []
    if strong_centroid and loc["offset_sigma"] > OFFSET_SIGMA and loc["offset_arcsec"] > OFFSET_HINT_ARCSEC:
        messages.append(f"the missing light sits {loc['offset_arcsec']:.1f}\" from the target ({loc['offset_sigma']:.1f} sigma): "
                        f"more than most real planets show, less than the {OFFSET_ARCSEC:.0f}\" that marks a blend")
    # Within a few arcseconds the fit statistics overstate what 21" pixels can separate.
    rivals = [n for n in src["neighbours"] if n["bright_enough"] and n.get("n_sectors")
              and (n["margin"] < RIVAL_DCHI2 or n["sep_arcsec"] < UNRESOLVED_ARCSEC)]
    if rivals:
        near = min(rivals, key=lambda n: n["sep_arcsec"])
        messages.append(f"the images cannot tell the target from {len(rivals)} other star(s) bright enough to cause the dip; "
                        f"the nearest is {near['sep_arcsec']:.1f}\" away (Gaia G = {near['g_mag']:.1f}) and would need eclipses {near['needed_depth']:.0%} deep")
    if messages:
        return dict(status="unresolved", messages=messages)
    at = (f", measured {loc['offset_arcsec']:.1f}\" +/- {loc['offset_err']:.1f}\" from it" if "offset_arcsec" in loc else "")
    return dict(status="target", message=(f"the missing light is centred on the target ({src['detection_sigma']:.0f} sigma in the images{at}); "
                                          f"every other Gaia star bright enough to cause the dip fits worse"))


def verdict(res: dict) -> dict:
    """Turn the measurements into one of: REJECTED, DOUBTFUL, SURVIVES. Every reason is stated in words."""
    failed, reasons, cautions, passed = [], [], [], []
    period = res["ephemeris"]["period"]
    if res["star"].get("filled"):
        cautions.append("the TESS Input Catalog lacks this star's properties (" + "; ".join(res["star"]["filled"]) + "), so the size, "
                        "density and mass tests rest on weaker ground")

    # 1. Alternate transits of different depth
    oi, tp = res.get("odd_even_images"), res.get("template") or {}
    sig_c = tp.get("odd_even_sigma")
    diff_c = tp.get("odd_even_diff_ppm")
    if oi:
        agree = sig_c is not None and np.sign(diff_c) == np.sign(oi["diff_ppm"]) and sig_c >= ODD_EVEN_SIGMA_CURVE
        if (oi["sigma"] >= ODD_EVEN_SIGMA_IMAGES and agree) or oi["sigma"] >= ODD_EVEN_SIGMA_ALONE or (sig_c or 0) >= ODD_EVEN_SIGMA_ALONE:
            failed.append("odd_even")
            reasons.append(f"alternate dips differ in depth by {abs(oi['relative_diff']):.0%} ({oi['odd_ppm']:.0f} vs {oi['even_ppm']:.0f} ppm; "
                           f"{oi['sigma']:.1f} sigma in our own photometry, {sig_c:.1f} sigma in the archive light curve, same sign in "
                           f"{oi['same_sign_sectors']} of {len(oi['per_sector_diff_ppm'])} sectors). A planet gives identical dips every time; "
                           f"two stars eclipsing each other in turn do not. The true period is {2 * period:.4f} d")
        elif oi["sigma"] >= 3.0 or (sig_c or 0) >= 3.0:
            cautions.append(f"alternate dips may differ in depth ({oi['sigma']:.1f} sigma in images, {sig_c or 0:.1f} in the light curve)")
        else:
            passed.append(f"alternate dips match ({oi['odd_ppm']:.0f} vs {oi['even_ppm']:.0f} ppm, {oi['sigma']:.1f} sigma apart)")

    # 1b. Is every predicted transit there?
    tr = res.get("transits") or {}
    period_in_doubt = bool(tr.get("missing"))
    if period_in_doubt:
        m = tr["missing"][0]
        al = tr["aliases"] or {}
        txt = (f"{len(tr['missing'])} of the {tr['n_predicted']} predicted transits on good data are missing (sector {m['sector']}: "
               f"{m['depth_ppm']:.0f} +/- {m['err_ppm']:.0f} ppm where {tr['reference_depth_ppm']:.0f} is expected), so the period is not {period:.3f} d. "
               f"The {tr['n_seen']} real dips span {al.get('interval_days', float('nan')):.1f} days; the true period is that interval divided by a whole number")
        if al.get("n_allowed"):
            good = periods_fitting_star(res)
            txt += f", and {al['n_allowed']} such periods from {al['shortest']:.1f} to {al['longest']:.1f} d are still allowed by the data"
            if good:
                txt += (f". For {len(good)} of them the dip's length also suits this star: "
                        + ", ".join(f"{p:.1f}" for p in sorted(good)) + " d")
        cautions.append(txt)
    elif tr.get("n_seen", 0) >= 2:
        passed.append(f"every predicted transit on good data is there ({tr['n_seen']} seen individually, none missing)")

    # 2. Which star is dimming
    loc, src = res.get("localisation") or {}, res.get("sources")
    where = locate(loc, src)
    on_target = where["status"] == "target"
    if where["status"] == "elsewhere":
        failed.append("offset"); reasons.append(where["message"])
    elif on_target:
        passed.append(where["message"])
    else:
        cautions.extend(where["messages"])

    # 3. Companion mass from the tidal ripple
    # Stars and brown dwarfs are never much smaller than Jupiter, so a companion measured well below that size
    # cannot be one whatever it weighs: for those, an untested or insensitive mass is not a reason for doubt.
    # (A grazing dip gives only a lower limit on size, so it does not qualify.)
    fp = res.get("fit_prior") or {}
    rp_hi = fp.get("rp_rjup_upper95")
    small = None
    if rp_hi is not None and rp_hi < STAR_MIN_RJUP and fp.get("p_grazing", 1.0) <= GRAZING_PROB:
        small = (f"the companion measures under {rp_hi:.2f} Jupiter radii (95% confidence), smaller than any star or brown dwarf, "
                 "so it needs no mass test")
    pc = res.get("phase") or {}
    if pc:
        m, e = pc["mass_msun"] * transitfit.M_SUN_IN_M_JUP, pc["mass_err_msun"] * transitfit.M_SUN_IN_M_JUP
        if e > 0 and m / e > 4.0 and m > BROWN_DWARF_MJUP:
            failed.append("mass")
            what = "a star" if m > STAR_MASS_MJUP else "a brown dwarf"
            reasons.append(f"the host star is tidally distorted by a companion of {m:.0f} +/- {e:.0f} Jupiter masses, {what}")
        elif pc["mass_upper_3sigma_mjup"] < BROWN_DWARF_MJUP:
            passed.append(f"no tidal distortion: anything orbiting the target every {period:.2f} d weighs under "
                          f"{pc['mass_upper_3sigma_mjup']:.0f} Jupiter masses (3 sigma), so it is not a star")
        elif pc["mass_upper_3sigma_mjup"] < STAR_MASS_MJUP:
            passed.append(f"no tidal distortion: companion under {pc['mass_upper_3sigma_mjup']:.0f} Jupiter masses (3 sigma) if it orbits the target, so not a star")
        elif small:
            passed.append(small)
        else:
            cautions.append(f"tidal test not sensitive enough to exclude a small star (limit {pc['mass_upper_3sigma_mjup']:.0f} Jupiter masses)")
    elif period > transitfit.TIDAL_MAX_PERIOD:
        if small:
            passed.append(small)
        else:
            cautions.append(f"companion mass untested: the tidal test needs a period under {transitfit.TIDAL_MAX_PERIOD:.0f} days")

    # 4. Second dip half an orbit later
    sec = tp.get("secondary")
    if sec and tp.get("all"):
        noise = max(sec["depth_err_ppm"], tp.get("control_rms_ppm") or 0.0)
        if sec["depth_ppm"] > 4.0 * noise and sec["depth_ppm"] > 0.1 * tp["all"]["depth_ppm"]:
            failed.append("secondary")
            reasons.append(f"a second dip of {sec['depth_ppm']:.0f} ppm half an orbit later: the companion shines by itself, so it is a star")
        else:
            passed.append(f"no second dip half an orbit later ({sec['depth_ppm']:.0f} +/- {noise:.0f} ppm)")

    # 5. Shape of the transit against the star's density
    free, prior = res.get("fit_free"), res.get("fit_prior")
    if free and prior:
        worse = prior["chi2"] - free["chi2"]
        if worse > SHAPE_DCHI2:
            failed.append("density")
            reasons.append(f"no orbit around this star reproduces the dip's shape (best attempt worse by {np.sqrt(worse):.1f} sigma): it needs a star of "
                           f"{free['rho']['median']:.2f} solar densities, this one has {free['rho_catalog']:.2f}, so the dip belongs to a different star")
        elif free["rho_tension_sigma"] > DENSITY_SIGMA:
            how = "only clips its edge" if free["rho"]["median"] > free["rho_catalog"] else "is on an elongated orbit, or the star is larger than catalogued"
            cautions.append(f"the dip's shape prefers a star of {free['rho']['median']:.2f} solar densities against {free['rho_catalog']:.2f} for this one "
                            f"({free['rho_tension_sigma']:.1f} sigma); it fits this star only if the companion {how}")
        else:
            passed.append(f"the dip's shape is compatible with this star's density ({free['rho']['median']:.2f} solar from the dip, "
                          f"{free['rho_catalog']:.2f} from catalogues, {free['rho_tension_sigma']:.1f} sigma apart)")
        if prior["p_grazing"] > GRAZING_PROB:
            cautions.append(f"V-shaped dip with no flat bottom ({prior['p_grazing']:.0%} chance the companion only clips the star's edge): "
                            f"its size is then a lower limit, and grazing eclipses are far more often stars than planets")
        # A grazing dip only gives a lower limit on size, so reject on size alone only if even that limit is stellar.
        rp, floor = prior["rp_rjup"], prior.get("rp_rjup_lower05")
        if floor is None:
            floor = rp["median"] - 1.645 * rp["minus"]
        if floor > RP_REJECT_RJUP:
            failed.append("radius")
            reasons.append(f"companion radius at least {floor:.1f} Jupiter radii (95% confidence): too large for a planet")
        elif rp["median"] > RP_MAX_RJUP:
            cautions.append(f"if it orbits this star the companion measures {rp['median']:.1f} (+{rp['plus']:.1f} -{rp['minus']:.1f}) Jupiter radii, "
                            f"larger than any planet; only the smallest sizes the fit allows would be one")

    # 6. Signs of an unresolved companion star
    g = (res.get("star") or {}).get("gaia") or {}
    if (g.get("ruwe") or 0) > RUWE_BINARY:
        cautions.append(f"Gaia's position measurements wobble (RUWE {g['ruwe']:.2f}; above {RUWE_BINARY} usually means an unresolved companion star)")

    # 7. Overall probability
    best_fpp = None
    good_fpp = [r for r in (res.get("fpp") or {}).values() if fpp_mod.usable(r)]
    if not good_fpp and (res.get("fpp") or any(str(e).startswith("TRICERATOPS") for e in res.get("errors", []))):
        cautions.append("the false-positive probability could not be computed for this star (TRICERATOPS gave no usable answer)")
    if good_fpp:
        best_fpp = min(good_fpp, key=lambda r: r["fpp"])
        top = next(iter(best_fpp["scenarios"]))
        line = (f"TRICERATOPS false-positive probability {best_fpp['fpp']:.2f} +/- {best_fpp['fpp_std']:.2f} "
                f"(most likely explanation: {fpp_mod.SCENARIO_NAMES.get(top, top)})")
        if best_fpp["fpp"] > FPP_REJECT:
            failed.append("fpp"); reasons.append(line)
        elif best_fpp["fpp"] > fpp_mod.FPP_LIKELY_PLANET:
            cautions.append(line)
        elif period_in_doubt:
            cautions.append(line + "; but that number assumes the searched period, which is in doubt")
        elif "offset" in failed:
            cautions.append(line + "; but it did not consider the star the images point to, so that number does not apply")
        else:
            passed.append(line)

    if failed:
        label = "REJECTED"
    elif cautions:
        label = "DOUBTFUL"
    else:
        label = "SURVIVES"
    nature = None
    if "odd_even" in failed:
        nature = f"eclipsing binary with a period of {2 * period:.4f} d"
        if pc and pc["twin_light_fraction_upper"] < 0.5:
            # Two stars this close distort each other; almost none of that is seen, so they are a minor part of the light.
            nature += ", a faint pair blended with the brighter target star"
            reasons.append(f"between eclipses the brightness varies by only {pc['reflection_ppm']:+.0f} +/- {pc['reflection_err_ppm']:.0f} ppm, "
                           f"where two equal stars alone would distort each other enough to give {pc['twin_ripple_expected_ppm']:.0f} ppm: "
                           f"the eclipsing pair supplies at most {pc['twin_light_fraction_upper']:.0%} of the light, the rest comes from a "
                           f"brighter star in the same pixel (within Gaia's resolution, so probably a triple star system)")
    elif "offset" in failed:
        nature = "eclipsing binary on a neighbouring star"
    elif failed:
        nature = "eclipsing binary or other stellar impostor"
    elif period_in_doubt:
        nature = (f"{tr['n_seen']} real dips {(tr['aliases'] or {}).get('interval_days', float('nan')):.1f} days apart; "
                  f"the period is not established")
    return dict(label=label, failed=failed, reasons=reasons, cautions=cautions, passed=passed, nature=nature,
                on_target=on_target, fpp=best_fpp["fpp"] if best_fpp else None)


# --- Output ------------------------------------------------------------------------------------------

def _jsonable(o):
    if isinstance(o, dict):
        return {str(k): _jsonable(v) for k, v in o.items() if not str(k).startswith("_")
                and k not in ("diff", "err", "direct", "wcs", "boots", "events", "control", "coef", "phase_pts", "flux_pts", "chain", "data")}
    if isinstance(o, (list, tuple)):
        return [_jsonable(v) for v in o]
    if isinstance(o, (np.floating, np.integer)):
        return o.item()
    if isinstance(o, np.ndarray):
        return o.tolist()
    if isinstance(o, float) and not np.isfinite(o):
        return None
    return o


def save(res: dict, out_dir: Path) -> dict:
    """Write TIC<id>.json, TIC<id>.md and TIC<id>.png into out_dir; return their paths."""
    out_dir.mkdir(parents=True, exist_ok=True)
    base = out_dir / f"TIC{res['tic']}"
    paths = dict(json=base.with_suffix(".json"), md=base.with_suffix(".md"), png=base.with_suffix(".png"))
    paths["json"].write_text(json.dumps(_jsonable(res), indent=1))
    try:
        figure(res, paths["png"])
    except Exception as exc:  # noqa: BLE001
        res["errors"].append(f"figure: {exc!r}")
        paths["png"] = None
    paths["md"].write_text(report(res, paths["png"].name if paths["png"] else None))
    return paths


def refresh(json_path: Path) -> dict:
    """Re-derive the verdict and the written report from saved measurements (no downloads, no fitting)."""
    res = json.loads(json_path.read_text())
    blank = [name for name, r in (res.get("fpp") or {}).items() if not fpp_mod.usable(r)]
    for name in blank:                       # saved before blank answers were refused
        del res["fpp"][name]
        res.setdefault("errors", []).append(f"TRICERATOPS ({name}): no usable answer")
    res["verdict"] = verdict(res)
    json_path.write_text(json.dumps(res, indent=1))
    png = json_path.with_suffix(".png")
    json_path.with_suffix(".md").write_text(report(res, png.name if png.exists() else None))
    return res


def report(res: dict, figure_name: str | None = None) -> str:
    v, eph = res["verdict"], res["ephemeris"]
    lines = [f"# TIC {res['tic']}: stress test", "",
             f"**Verdict: {v['label']}**" + (f" — {v['nature']}." if v["nature"] else "."), ""]
    if figure_name:
        lines += [f"![diagnostics]({figure_name})", ""]
    if v["reasons"]:
        lines += ["## Why it fails", ""] + [f"- {r[0].upper() + r[1:]}." for r in v["reasons"]] + [""]
    if v["cautions"]:
        lines += ["## Cautions", ""] + [f"- {r[0].upper() + r[1:]}." for r in v["cautions"]] + [""]
    if v["passed"]:
        lines += ["## Tests passed", ""] + [f"- {r[0].upper() + r[1:]}." for r in v["passed"]] + [""]
    lines += ["## Measurements", "", "| Quantity | Value |", "|---|---|"]
    pr = res.get("fit_prior")
    if pr:
        lines += [f"| Period (as searched) | {pr['period']['median']:.7f} ± {max(pr['period']['plus'], pr['period']['minus']):.7f} d |",
                  f"| Mid-transit time | BTJD {pr['t0']['median']:.4f} ± {max(pr['t0']['plus'], pr['t0']['minus']):.4f} |",
                  f"| Total dip duration | {pr['t14_hours']['median']:.2f} ± {max(pr['t14_hours']['plus'], pr['t14_hours']['minus']):.2f} h |",
                  f"| Radius ratio, if a planet on this star | {pr['k']['median']:.3f} (+{pr['k']['plus']:.3f} −{pr['k']['minus']:.3f}) |",
                  f"| Impact parameter | {pr['b']['median']:.2f} (+{pr['b']['plus']:.2f} −{pr['b']['minus']:.2f}); grazing probability {pr['p_grazing']:.0%} |"]
    fr = res.get("fit_free")
    st = res.get("star") or {}
    if fr:
        gaia_rho = f", Gaia {st['rho_gaia']:.2f}" if st.get("rho_gaia") else ""
        lines.append(f"| Stellar density from the dip's shape | {fr['rho']['median']:.2f} (+{fr['rho']['plus']:.2f} −{fr['rho']['minus']:.2f}) solar; "
                     f"catalogues: TESS Input Catalog {st['rho_tic']:.2f}{gaia_rho} |")
    tr = res.get("transits") or {}
    big = [e for e in tr.get("events", []) if e["covered"]]
    if big and len(big) <= 12:
        each = "; ".join(f"sector {e['sector']}: {e['depth_ppm']:.0f} ± {e['err_ppm']:.0f}" for e in big)
        lines.append(f"| Depth of each predicted transit (ppm) | {each} |")
    al = tr.get("aliases")
    if al and al.get("allowed"):
        good = sorted(periods_fitting_star(res))
        lines.append(f"| Periods still possible | {al['interval_days']:.2f} d divided by a whole number; {al['n_allowed']} values survive: "
                     + ", ".join(f"{p:.2f}" for p in sorted(al["allowed"])) + " d. "
                     + (f"Dip length suits this star for: " + ", ".join(f"{p:.2f}" for p in good) + " d" if good else "") + " |")
    oi = res.get("odd_even_images")
    if oi:
        lines.append(f"| Odd / even depth, our photometry | {oi['odd_ppm']:.0f} ± {oi['odd_err_ppm']:.0f} / {oi['even_ppm']:.0f} ± {oi['even_err_ppm']:.0f} ppm "
                     f"({oi['n_odd']} + {oi['n_even']} transits; {oi['sigma']:.1f} sigma; shuffle test p = {oi['p_value']:.4f}) |")
    tp = res.get("template") or {}
    if tp.get("odd") and tp.get("even"):
        lines.append(f"| Odd / even depth, archive light curve | {tp['odd']['depth_ppm']:.0f} ± {tp['odd']['depth_err_ppm']:.0f} / "
                     f"{tp['even']['depth_ppm']:.0f} ± {tp['even']['depth_err_ppm']:.0f} ppm ({tp['odd_even_sigma']:.1f} sigma) |")
    loc, src = res.get("localisation") or {}, res.get("sources")
    if src:
        t = src["target"]
        loss = f"{t['flux_loss_ppm']:.0f} ppm of the target's light" if t.get("flux_loss_ppm") is not None else "n/a"
        lines.append(f"| Missing light at the target's position | {loss}, {np.sqrt(max(t['dchi2'], 0)):.1f} sigma over {t['n_sectors']} sectors |")
        capable = sorted((n for n in src["neighbours"] if n["bright_enough"] and n.get("n_sectors")), key=lambda n: n["margin"])
        for n in capable[:3]:
            verdict_n = ("fits better than the target" if n["margin"] < 0 else
                         ("cannot be told apart" if n["margin"] < RIVAL_DCHI2 or n["sep_arcsec"] < UNRESOLVED_ARCSEC else "ruled out"))
            lines.append(f"| Gaia star {n['sep_arcsec']:.1f}\" away (G = {n['g_mag']:.1f}) | would need eclipses {n['needed_depth']:.0%} deep; "
                         f"fits the images {np.sqrt(abs(n['margin'])):.1f} sigma {'better' if n['margin'] < 0 else 'worse'} than the target: {verdict_n} |")
        if not capable:
            lines.append("| Other Gaia stars within 90\" | none bright enough to cause the dip |")
    if "offset_arcsec" in loc:
        lines.append(f"| Free-floating position of the missing light | {loc['east']:+.1f}\" ± {loc['east_err']:.1f}\" east, {loc['north']:+.1f}\" ± {loc['north_err']:.1f}\" north "
                     f"of the target ({loc['n_used']} of {len(loc['sectors'])} sectors) |")
    pc = res.get("phase") or {}
    if pc:
        lines.append(f"| Tidal ripple of the host | {pc['ellipsoidal_ppm']:+.0f} ± {pc['ellipsoidal_err_ppm']:.0f} ppm → companion mass "
                     f"{pc['mass_msun'] * transitfit.M_SUN_IN_M_JUP:+.1f} ± {pc['mass_err_msun'] * transitfit.M_SUN_IN_M_JUP:.1f} Jupiter masses if it orbits the target |")
    g = st.get("gaia") or {}
    if g:
        rv = (f"; radial velocity {g['radial_velocity']:.1f} ± {g['radial_velocity_error']:.1f} km/s from {g['rv_nb_transits']:.0f} visits"
              if g.get("radial_velocity") is not None else "")
        def num(key, fmt):                     # Gaia leaves some of these blank, e.g. no RUWE without a full astrometric solution
            return format(g[key], fmt) if g.get(key) is not None else "not measured"

        lines.append(f"| Gaia | G = {num('phot_g_mean_mag', '.2f')}; RUWE {num('ruwe', '.2f')}; excess astrometric noise "
                     f"{num('astrometric_excess_noise', '.2f')} mas ({num('astrometric_excess_noise_sig', '.0f')} sigma){rv} |")
    for name, r in (res.get("fpp") or {}).items():
        top = list(r["scenarios"].items())[:3]
        desc = "; ".join(f"{fpp_mod.SCENARIO_NAMES.get(k, k)} {p:.0%}" for k, p in top)
        lines.append(f"| TRICERATOPS, {name} | false-positive probability {r['fpp']:.2f} ± {r['fpp_std']:.2f} over {r['n_runs']} runs "
                     f"({'neighbours excluded by the images' if r['on_target'] else 'neighbours included'}). Leading explanations: {desc} |")
    if res.get("errors"):
        lines += ["", "## Problems while running", ""] + [f"- {e}" for e in res["errors"]]
    return "\n".join(lines) + "\n"


INK, MUTED, DATA, RED, BLUE, SURFACE = "#1f2933", "#7b8794", "#9aa5b1", "#d64545", "#2f6fde", "#fcfcfb"


def figure(res: dict, path: Path) -> None:
    """One page: where the missing light is, the dip's shape, odd against even, and the rest of the orbit."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.colors import LinearSegmentedColormap
    from matplotlib.patches import Ellipse

    from .sheet import _binned
    from .vetting import _phase

    seq = LinearSegmentedColormap.from_list("blue_seq", [SURFACE, "#cde2fb", "#86b6ef", "#3987e5", "#1c5cab", "#0d366b"])
    v, eph, lc = res["verdict"], res["ephemeris"], res["_lc"]
    P, t0 = eph["period"], eph["t0"]
    loc = res.get("localisation") or {}
    secs = sorted(loc.get("sectors", []), key=lambda r: -r["amp_snr"])[:5]
    nbrs = (res.get("sources") or {}).get("neighbours", [])
    located = "offset_arcsec" in loc
    secs = sorted(secs, key=lambda r: r["sector"])

    fig = plt.figure(figsize=(16, 9.4), dpi=105, facecolor=SURFACE)
    outer = fig.add_gridspec(2, 1, height_ratios=[0.78, 1.0], hspace=0.30, left=0.045, right=0.985, top=0.855, bottom=0.07)
    row1 = outer[0].subgridspec(1, 6, wspace=0.12)
    row2 = outer[1].subgridspec(1, 4, wspace=0.27)
    fig.suptitle(f"TIC {res['tic']}   stress test: {v['label']}", x=0.045, ha="left", fontsize=15, fontweight="bold", color=INK)
    sub = v["nature"] or ("no test failed and no caution raised" if v["label"] == "SURVIVES" else "no test failed outright, but cautions remain")
    fig.text(0.045, 0.918, f"{sub[0].upper() + sub[1:]}.   Period searched {P:.5f} d.", fontsize=10.5, color=MUTED)

    # Top row: the field as it looks, then the light that goes missing during transit, sector by sector
    def stars(ax, r, half=5.5):
        cx, cy = r["ref_xy"]
        ax.set_xlim(cx - half, cx + half); ax.set_ylim(cy - half, cy + half)
        ax.plot(cx, cy, "+", color=RED, ms=13, mew=1.6)
        for n in nbrs:
            if not n["bright_enough"]:
                continue
            x, y = r["wcs"].all_world2pix([[res["ra"] + n["east"] / 3600.0 / np.cos(np.radians(res["dec"])), res["dec"] + n["north"] / 3600.0]], 0)[0]
            if abs(x - cx) < half and abs(y - cy) < half:
                ax.plot(x, y, "o", mfc="none", mec=INK, ms=9, mew=1.1)
        ax.set_xticks([]); ax.set_yticks([])

    if secs:
        best = max(secs, key=lambda r: r["amp_snr"])
        ax = fig.add_subplot(row1[0, 0])
        img = best["direct"] - np.percentile(best["direct"], 10)
        ax.imshow(np.clip(img, 0, None) ** 0.5, origin="lower", cmap=seq)
        stars(ax, best)
        ax.set_title(f"the field (sector {best['sector']})", fontsize=9.5, loc="left", color=INK)
        ax.set_xlabel("+ target   ○ stars bright enough to matter", fontsize=8, color=MUTED)
        for i, r in enumerate(secs):
            ax = fig.add_subplot(row1[0, 1 + i])
            cx, cy = r["ref_xy"]
            yy, xx = np.mgrid[:r["diff"].shape[0], :r["diff"].shape[1]]
            d = r["diff"] - np.median(r["diff"][np.hypot(xx - cx, yy - cy) > 3.5])    # remove the shared sky level
            ax.imshow(np.clip(d, 0, None), origin="lower", cmap=seq, vmin=0, vmax=np.nanmax(d))
            stars(ax, r)
            ax.set_title(f"light lost in transit, S{r['sector']}", fontsize=9.5, loc="left", color=INK)
            seen = f"{r['offset_arcsec']:.1f}″ from target" if r["amp_snr"] >= pixels.MIN_AMP_SNR else "too faint to locate"
            ax.set_xlabel(f"{r['n_transits']} transit{'s' if r['n_transits'] != 1 else ''}, {seen}", fontsize=8, color=MUTED)

    # Bottom left: measured source position
    ax = fig.add_subplot(row2[0, 0])
    if not located:
        ax.text(0.5, 0.5, "the dip is too faint in the images\nto measure where it comes from", transform=ax.transAxes,
                ha="center", va="center", fontsize=9, color=MUTED)
        ax.set_title("where the dip comes from", fontsize=9.5, loc="left", color=INK)
    else:
        used = [r for r in loc["sectors"] if r["amp_snr"] >= pixels.MIN_AMP_SNR]
        for r in used:
            ax.errorbar(r["east"], r["north"], xerr=r["east_err"], yerr=r["north_err"], fmt="o", ms=4.5, color=DATA, ecolor=DATA, lw=1.0, zorder=2)
            ax.annotate(f"S{r['sector']}", (r["east"], r["north"]), xytext=(6, -9 if r["north"] < loc["north"] else 5),
                        textcoords="offset points", fontsize=7.5, color=MUTED)
        ax.add_patch(Ellipse((loc["east"], loc["north"]), 6 * loc["east_err"], 6 * loc["north_err"], fc="none", ec=BLUE, lw=1.4, zorder=3))
        ax.plot(loc["east"], loc["north"], "o", color=BLUE, ms=6, zorder=4)
        ax.plot(0, 0, "+", color=RED, ms=15, mew=1.8, zorder=5)
        lim = min(max(8.0, 1.3 * max(np.hypot(r["east"], r["north"]) + max(r["east_err"], r["north_err"]) for r in used)), 60.0)
        for n in nbrs:
            if n["bright_enough"] and abs(n["east"]) < lim and abs(n["north"]) < lim:
                ax.plot(n["east"], n["north"], "o", mfc="none", mec=INK, ms=9, mew=1.1)
        ax.set_xlim(lim, -lim); ax.set_ylim(-lim, lim)
        ax.set_aspect("equal", adjustable="box")
        ax.axhline(0, color=MUTED, lw=0.5, zorder=0); ax.axvline(0, color=MUTED, lw=0.5, zorder=0)
        ax.set_title(f"where the dip comes from: {loc['offset_arcsec']:.1f}″ ± {loc['offset_err']:.1f}″ from target",
                     fontsize=9.5, loc="left", color=INK)
        ax.text(0.03, 0.03, "+ target   ● measured source, with 3-sigma ellipse", transform=ax.transAxes, fontsize=7.5, color=MUTED)
    ax.set_xlabel("arcseconds east"); ax.set_ylabel("arcseconds north")

    # Folded dip with the fitted model
    hours = _phase(lc.t, P, t0) * 24.0
    fit = res.get("_plot_fit")
    t14 = fit["t14_hours"]["median"] if fit else res["search"]["duration"] * 24.0
    half = max(2.2 * t14, 2.5)
    ax = fig.add_subplot(row2[0, 1])
    sel = np.abs(hours) < half
    bx, by, be = _binned(hours[sel], (lc.f[sel] - 1) * 1e6, int(2 * half * 60 / 8), -half, half)
    ax.errorbar(bx, by, be, fmt="o", ms=3.2, lw=0.9, color=INK, zorder=3)
    if fit:
        b = fit["best"]
        tt = np.linspace(-half, half, 600) / 24.0 + b["t0"]
        td = transitfit.TransitData(tt, np.ones_like(tt), np.ones_like(tt), np.full_like(tt, 10.0 / 1440.0))
        ax.plot((tt - b["t0"]) * 24.0, (td.model(b["t0"], b["period"], b["k"], b["b"], b["rho"], b["u1"], b["u2"]) - 1) * 1e6, color=RED, lw=1.8, zorder=4)
        flat = fit["t23_hours"]["median"]
        shape = "V-shaped: no flat bottom" if fit["p_grazing"] > GRAZING_PROB else f"flat bottom lasts {flat:.1f} h"
        ax.set_title(f"the dip, all transits folded — {shape}", fontsize=9.5, loc="left", color=INK)
        ax.text(0.03, 0.03, "● data in 8-minute bins   — best transit model", transform=ax.transAxes, fontsize=7.5, color=MUTED)
    ax.axhline(0, color=MUTED, lw=0.5, zorder=0)
    ax.set_xlim(-half, half); ax.set_xlabel("hours from mid-transit"); ax.set_ylabel("brightness change (ppm)")
    ylim = ax.get_ylim()

    # Third panel: with few transits, the depth of each one; with many, odd against even
    ax = fig.add_subplot(row2[0, 2])
    oi = res.get("odd_even_images")
    tr = res.get("transits") or {}
    each = [e for e in tr.get("events", []) if e["covered"]]
    if not oi and each and len(each) <= 12:
        missing = {e["epoch"] for e in tr.get("missing", [])}
        xs = np.arange(len(each))
        for x, e in zip(xs, each):
            gone = e["epoch"] in missing
            ax.errorbar(x, -e["depth_ppm"], e["err_ppm"], fmt="o", ms=6, lw=1.4, color=RED if gone else BLUE, zorder=3)
            ax.annotate("missing" if gone else "seen", (x, -e["depth_ppm"]), xytext=(9, -3), textcoords="offset points",
                        fontsize=8, color=INK)
        if tr.get("reference_depth_ppm"):
            ax.axhline(-tr["reference_depth_ppm"], color=MUTED, lw=1.0, ls="--", zorder=1)
            ax.text(0.02, -tr["reference_depth_ppm"], " depth of the real dips", transform=ax.get_yaxis_transform(), ha="left", va="top",
                    fontsize=7.5, color=MUTED)
        ax.axhline(0, color=MUTED, lw=0.5, zorder=0)
        ax.set_xticks(xs); ax.set_xticklabels([f"sector {e['sector']}" for e in each], fontsize=8)
        ax.set_xlim(-0.6, len(each) - 0.2); ax.set_ylim(ylim[0] * 1.12, ylim[1])
        n_missing = len(missing)
        ax.set_title(f"each predicted transit: {n_missing} of {len(each)} missing" if n_missing else "each predicted transit: all present",
                     fontsize=9.5, loc="left", color=INK)
        ax.set_xlabel("where the searched period predicts a transit")
    else:
        epoch = np.round((lc.t - t0) / P).astype(int)
        for parity, color, name in ((1, BLUE, "odd"), (0, RED, "even")):
            m = sel & (epoch % 2 == parity)
            if m.sum() < 10:
                continue
            bx, by, be = _binned(hours[m], (lc.f[m] - 1) * 1e6, int(2 * half * 60 / 12), -half, half)
            lab = name + (f"  {oi[name + '_ppm']:.0f} ± {oi[name + '_err_ppm']:.0f}" if oi else " transits")
            ax.errorbar(bx, by, be, fmt="o", ms=3.6, lw=1.0, color=color, label=lab, zorder=3 + parity)
        ax.axhline(0, color=MUTED, lw=0.5, zorder=0)
        leg = ax.legend(fontsize=7.5, frameon=False, loc="lower left", title="mid-transit depth (ppm)" if oi else None,
                        title_fontsize=7.5, handletextpad=0.1, borderaxespad=0.1, handlelength=1.0)
        leg._legend_box.align = "left"
        ax.set_xlim(-half, half); ax.set_ylim(ylim[0] * 1.12, ylim[1]); ax.set_xlabel("hours from mid-transit")
        ax.set_title(f"odd vs even transits: {oi['sigma']:.1f} sigma apart" if oi else "odd vs even transits", fontsize=9.5, loc="left", color=INK)

    # The rest of the orbit
    ax = fig.add_subplot(row2[0, 3])
    pc = res.get("phase") or {}
    if pc:
        bx, by, be = _binned(pc["phase_pts"], pc["flux_pts"], 24, 0.0, 1.0)
        ax.errorbar(bx, by, be, fmt="o", ms=3.2, lw=0.9, color=INK, zorder=3)
        ph = np.linspace(0, 1, 300)
        ripple = pc["ellipsoidal_ppm_per_msun"] * 0.1
        ax.plot(ph, -ripple * np.cos(4 * np.pi * ph), color=BLUE, lw=1.6, zorder=2)
        top = max(1.25 * ripple, 4 * np.nanmedian(be))
        ax.set_ylim(-top, top)
        ax.text(0.03, 0.975, "● data between transits\n— what a 0.1 solar-mass companion would cause",
                transform=ax.transAxes, fontsize=7.5, color=MUTED, va="top")
        ax.set_ylim(-top, 1.45 * top)
        ax.set_title(f"tidal ripple: companion under {pc['mass_upper_3sigma_mjup']:.0f} Jupiter masses", fontsize=9.5, loc="left", color=INK)
    else:
        ax.text(0.5, 0.5, f"tidal test not possible:\nneeds a period under {transitfit.TIDAL_MAX_PERIOD:.0f} days",
                transform=ax.transAxes, ha="center", va="center", fontsize=9, color=MUTED)
        ax.set_title("tidal ripple", fontsize=9.5, loc="left", color=INK)
        ax.set_yticks([])
    if pc:
        ax.axhline(0, color=MUTED, lw=0.5, zorder=0)
        ax.set_ylabel("brightness change (ppm)")
    ax.set_xlim(0, 1); ax.set_xlabel("orbital phase (0 = transit)")

    for a in fig.axes:
        a.set_facecolor(SURFACE)
        a.tick_params(labelsize=8, colors=INK)
        for sp in ("top", "right"):
            a.spines[sp].set_visible(False)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, facecolor=SURFACE)
    plt.close(fig)
