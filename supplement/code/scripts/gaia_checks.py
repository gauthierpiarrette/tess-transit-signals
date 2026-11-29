"""Catalogue checks of the host of each surviving candidate that the second stage does not make.

    .venv/bin/python scripts/gaia_checks.py results/sgc results/sgc_north

1. Faint neighbours. The second stage asks Gaia for stars brighter than G = 19.5. A star that is
   eclipsed completely can produce a shallow signal while being fainter than that, so Gaia DR3
   is queried again without a magnitude limit, and the stars that are faint but still bright
   enough to produce the observed depth are listed with their distance from the target.
2. Radial velocities. For the brighter hosts Gaia DR3 gives a radial velocity from several
   tens of epochs. The scatter of those epochs limits the mass of a companion on the
   candidate's orbit directly: a star would move the host by several km/s.
3. The uncertainty of the stellar radius and the contamination ratio of the TESS Input Catalog.

Writes results/validation/gaia_checks.json.
"""
from __future__ import annotations

import json
import os
import sys
import warnings
from pathlib import Path

import numpy as np
import requests

warnings.filterwarnings("ignore")

from newstars.catalogs import _gaia_query  # noqa: E402

TAG = os.environ.get("NEWSTARS_TAG", "")
G_LIMIT = 19.5            # the limit of the query made by the second stage
RADIUS = 63.0             # arcsec, three TESS pixels
MJUP, MSUN, GRAV = 1.898e27, 1.989e30, 6.674e-11
UA = {"User-Agent": "newstars-transit-search/0.1"}


def semi_amplitude(period_days: float, mstar: float, mcomp_mjup: float) -> float:
    """Radial-velocity semi-amplitude in km/s of a star with a companion on a circular, edge-on orbit."""
    m1, m2 = mstar * MSUN, mcomp_mjup * MJUP
    return float((2 * np.pi * GRAV / (period_days * 86400.0)) ** (1 / 3) * m2 / (m1 + m2) ** (2 / 3) / 1e3)


def tic_row(tic: int) -> dict:
    req = {"service": "Mast.Catalogs.Filtered.Tic", "format": "json", "params": {"columns": "ID,rad,e_rad,mass,e_mass,contratio,Tmag", "filters": [{"paramName": "ID", "values": [str(tic)]}]}}
    data = requests.post("https://mast.stsci.edu/api/v0/invoke", data={"request": json.dumps(req)}, headers=UA, timeout=120).json().get("data", [])
    return data[0] if data else {}


def one(c: dict, r: dict) -> dict:
    ra, dec, depth = c["ra"], c["dec"], r["fit_prior"]["depth_ppm"]["median"] * 1e-6
    g = _gaia_query("SELECT source_id, ra, dec, phot_g_mean_mag, phot_rp_mean_mag, parallax, pmra, pmdec, ruwe, radial_velocity, radial_velocity_error, "
                    "rv_nb_transits, rv_amplitude_robust, grvs_mag, rv_method_used FROM gaiadr3.gaia_source "
                    f"WHERE CONTAINS(POINT('ICRS',ra,dec),CIRCLE('ICRS',{ra:.6f},{dec:.6f},{RADIUS / 3600:.6f}))=1")
    g["sep"] = np.hypot((g["ra"] - ra) * np.cos(np.radians(dec)), g["dec"] - dec) * 3600.0
    g = g.sort_values("sep").reset_index(drop=True)
    target = g.iloc[0]
    out = dict(tic=c["tic"], target_sep_arcsec=float(target["sep"]), target_g=float(target["phot_g_mean_mag"]), depth_ppm=1e6 * depth,
               radius_3sigma_arcsec=(r.get("localisation") or {}).get("radius_3sigma"))
    # A neighbour dG fainter than the target contributes 10^(-0.4 dG) of its flux; eclipsed completely it gives that depth.
    dg_max = -2.5 * np.log10(depth)
    out["faintest_g_that_could_do_it"] = float(target["phot_g_mean_mag"] + dg_max)
    rest = g.iloc[1:]
    able = rest[rest["phot_g_mean_mag"] - target["phot_g_mean_mag"] <= dg_max]
    faint = able[able["phot_g_mean_mag"] >= G_LIMIT]
    out["n_gaia_within_radius"] = int(len(rest))
    out["n_bright_enough"] = int(len(able))
    # One record per star from to_dict("records"), which keeps the integer type of source_id. Until 29 November 2026 the records
    # came from iterrows(), which turned each row into floats and so rounded the 19-digit Gaia identifiers (found by a review).
    def entry(x: dict) -> dict:
        east, north = (x["ra"] - ra) * np.cos(np.radians(dec)) * 3600.0, (x["dec"] - dec) * 3600.0
        return dict(source_id=str(int(x["source_id"])), ra=float(x["ra"]), dec=float(x["dec"]), east=float(east), north=float(north),
                    sep_arcsec=float(x["sep"]), g=float(x["phot_g_mean_mag"]),
                    needed_eclipse_depth=float(depth / 10 ** (-0.4 * (x["phot_g_mean_mag"] - target["phot_g_mean_mag"]))))

    out["faint_bright_enough"] = [entry(x) for x in faint.to_dict("records")]
    # Stars that could produce the signal inside the 3 sigma circle of the measured centroid. Until 28 November 2026 the circle
    # was drawn around the target instead (an error found by an outside review); that count is kept under another name.
    r3 = out["radius_3sigma_arcsec"] or 0.0
    loc = r.get("localisation") or {}
    out["n_bright_enough_within_3sigma_of_target"] = int((able["sep"] <= r3).sum())
    if r3 and loc.get("east") is not None and loc.get("north") is not None:
        east = (able["ra"] - ra) * np.cos(np.radians(dec)) * 3600.0
        north = (able["dec"] - dec) * 3600.0
        from_centroid = np.hypot(east - loc["east"], north - loc["north"])
        inside = able[from_centroid <= r3]
        out["n_bright_enough_within_3sigma"] = int(len(inside))
        out["within_3sigma"] = [dict(entry(x), from_centroid_arcsec=float(d)) for x, d in zip(inside.to_dict("records"), from_centroid[from_centroid <= r3])]
        out["target_from_centroid_arcsec"] = float(np.hypot(loc["east"], loc["north"]))
    else:
        out["n_bright_enough_within_3sigma"] = 0
        out["within_3sigma"] = []
    out["n_faint_within_21"] = int((faint["sep"] <= 21.0).sum())
    # Radial velocities
    rv = dict(n=None)
    if np.isfinite(target["radial_velocity_error"]) and np.isfinite(target["rv_nb_transits"]):
        n, err = int(target["rv_nb_transits"]), float(target["radial_velocity_error"])
        rv = dict(n=n, error_kms=err, amplitude_robust_kms=float(target["rv_amplitude_robust"]) if np.isfinite(target["rv_amplitude_robust"]) else None,
                  grvs_mag=float(target["grvs_mag"]) if np.isfinite(target["grvs_mag"]) else None, method=int(target["rv_method_used"]) if np.isfinite(target["rv_method_used"]) else None)
        if rv["method"] == 1 and err > 0.11:           # bright stars: the error is that of the median of the epoch velocities, plus 0.11 km/s
            rv["epoch_scatter_kms"] = float(np.sqrt(2 * n / np.pi) * np.sqrt(err ** 2 - 0.11 ** 2))
        period, mstar = r["fit_prior"]["period"]["median"], float(r["star"]["mass"])
        rv["k_80mjup_kms"] = semi_amplitude(period, mstar, 80.0)
        rv["k_13mjup_kms"] = semi_amplitude(period, mstar, 13.0)
    out["rv"] = rv
    try:
        t = tic_row(c["tic"])
        out["tic"], out["tic_catalogue"] = c["tic"], dict(rad=t.get("rad"), e_rad=t.get("e_rad"), mass=t.get("mass"), e_mass=t.get("e_mass"), contratio=t.get("contratio"))
    except Exception as exc:  # noqa: BLE001
        out["tic_catalogue"] = dict(error=repr(exc)[:120])
    return out


if __name__ == "__main__":
    results = []
    for run in sys.argv[1:] or ["results/sgc", "results/sgc_north"]:
        for c in json.loads((Path(run) / "candidates.json").read_text()):
            if c.get("status") == "new" and (c.get("stress") or {}).get("verdict") == "SURVIVES":
                r = json.loads((Path(run) / "stress" / f"TIC{c['tic']}.json").read_text())
                try:
                    res = one(c, r)
                except Exception as exc:  # noqa: BLE001
                    res = dict(tic=c["tic"], error=repr(exc)[:200])
                results.append(res)
                if "error" in res:
                    print(f"TIC {c['tic']}: FAILED {res['error']}", flush=True)
                    continue
                rv, tc = res["rv"], res["tic_catalogue"]
                print(f"TIC {c['tic']}: G {res['target_g']:.2f}, depth {res['depth_ppm']:.0f} ppm -> a fully eclipsed star as faint as G {res['faintest_g_that_could_do_it']:.1f} could do it | "
                      f"{res['n_gaia_within_radius']} Gaia stars within {RADIUS:.0f}\", {res['n_bright_enough']} bright enough, of which fainter than {G_LIMIT}: "
                      + (", ".join(f"G {x['g']:.1f} at {x['sep_arcsec']:.0f}\" (eclipse {100 * x['needed_eclipse_depth']:.0f}%)" for x in res["faint_bright_enough"]) or "none")
                      + f" | bright enough within the 3-sigma circle of the centroid ({res['radius_3sigma_arcsec'] or float('nan'):.1f}\"): {res['n_bright_enough_within_3sigma']}"
                      + f" (around the target: {res['n_bright_enough_within_3sigma_of_target']})", flush=True)
                if rv.get("n"):
                    print(f"   Gaia RV: {rv['n']} epochs, error {rv['error_kms']:.2f} km/s, epoch scatter {rv.get('epoch_scatter_kms') or float('nan'):.2f} km/s, "
                          f"robust amplitude {rv.get('amplitude_robust_kms') or float('nan'):.1f} km/s, G_RVS {rv.get('grvs_mag') or float('nan'):.1f}, method {rv.get('method')} | "
                          f"a companion of 80 M_Jup would give K = {rv['k_80mjup_kms']:.1f} km/s, of 13 M_Jup {rv['k_13mjup_kms']:.2f} km/s")
                else:
                    print("   Gaia RV: none")
                print(f"   TIC: R = {tc.get('rad')} +/- {tc.get('e_rad')}, M = {tc.get('mass')} +/- {tc.get('e_mass')}, contamination ratio {tc.get('contratio')}", flush=True)
    Path(f"results/validation/gaia_checks{TAG}.json").write_text(json.dumps(results, indent=1))
