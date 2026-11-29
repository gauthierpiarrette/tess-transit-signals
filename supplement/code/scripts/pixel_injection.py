"""How well does the difference imaging tell a dip on the target from one on a neighbour?

    .venv/bin/python scripts/pixel_injection.py results/sgc results/sgc_north [workers]

For every surviving candidate, artificial dips of the candidate's own depth, period and
duration are planted in the candidate's own image cutouts, at times away from its real
transits, and the image test of the second stage is run on them exactly as on a real
candidate (pixels.localise, pixels.assess_sources, stress.locate):

- nothing planted: what the test returns where there is no signal (the detection significance
  that noise alone gives in these pixels);
- a dip planted on the target: how often the test places it on the target;
- a dip planted half a pixel to two pixels away, in four directions, and on the real Gaia
  stars nearby: how often the test wrongly leaves it on the target.

The planted dip has the shape of the target's own image in each sector (its out-of-transit
image within 3.5 pixels, with the background and the fitted images of the neighbouring stars
removed), moved to the chosen position, so it does not assume the Gaussian that the test itself
fits. Nothing is written to disk except results/validation/pixel_injection.json.

Two errors of the first version were corrected on 28 November 2026 after an outside review.
(1) The template was all the light within 3.5 pixels of the target, neighbours included, so a
"dip on the target" also dimmed the neighbours and its recovery on the target was understated in
crowded pixels. The neighbours are now fitted with the scene model of the second stage
(pixels.fit_scene: catalogue positions and relative brightnesses, one shift, one width, one
amplitude) and subtracted before the template is cut out; the share of the light that this
removes is recorded for each candidate (`neighbour_share`). (2) A dip planted away from the
target was displaced by the same number of detector pixels in every sector, which is a different
place on the sky when the orientation of the camera changes. The displacement is now a fixed
offset on the sky, projected through the coordinates of each sector.

Version 3 (28 November, second outside review): a sector in which the fit of the neighbours fails is left out of the
trials and recorded (`scene_fit_failed`). Version 2 fell back in silence on the template of the first version and
recorded a neighbour share of zero. scripts/pixel_template_check.py repeats the fit for every sector of the saved
version 2 results and shows whether any of them had used that fallback.
"""
from __future__ import annotations

import json
import os
import sys
import warnings
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np

warnings.filterwarnings("ignore")

VERSION = 3                                 # 2: neighbours subtracted, offsets fixed on the sky; 3: a sector whose scene fit fails is left out and recorded
TAG = os.environ.get("NEWSTARS_TAG", "")
ONLY = {int(x) for x in os.environ.get("NEWSTARS_ONLY_TIC", "").split(",") if x.strip()}      # a few candidates only, for a trial run
PIX = 21.0                                  # arcsec per pixel
SEPARATIONS = (0.5, 1.0, 1.5, 2.0)          # pixels
PHASES_NULL = np.linspace(0.12, 0.88, 40)   # where in the orbit the artificial epoch is put, away from the real transit
PHASES_ON = np.linspace(0.14, 0.86, 16)
PHASES_OFF = (0.3, 0.7)
PHASES_STAR = (0.2, 0.32, 0.44, 0.56, 0.68, 0.8)


def target_image(cut: dict, ra: float, dec: float, neighbours: list | None = None, radius: float = 3.5) -> tuple[np.ndarray, float, float, float, str]:
    """The target's own image in this sector: the median frame with the local background and the fitted images of the
    neighbouring stars removed, cut off smoothly at `radius` pixels. Also returns the pixel position of the target, the
    share of the light inside the radius that belonged to the neighbours (the part removed), and what happened to the
    model of the neighbours: "no neighbours", "fitted", or "failed: <reason>". After a failure the image returned still
    contains the neighbours (the template of the first version) and must not be used: the caller leaves the sector out."""
    from newstars import pixels

    med = np.nanmedian(cut["flux"], axis=0)
    x0, y0 = (float(v) for v in cut["wcs"].all_world2pix([[ra, dec]], 0)[0])
    ny, nx = med.shape
    yy, xx = np.mgrid[:ny, :nx]
    r = np.hypot(xx - x0, yy - y0)
    bkg = np.nanpercentile(med[r > radius + 1.0], 30)
    taper = np.clip(radius + 0.5 - r, 0.0, 1.0)
    base = np.clip(med - bkg, 0.0, None)
    others = np.zeros_like(base)
    status = "no neighbours"
    if neighbours:
        nb = np.array(neighbours, dtype=float)
        xy = cut["wcs"].all_world2pix(nb[:, :2], 0)
        scene = [(x0, y0, 1.0)] + [(float(x), float(y), float(rel)) for (x, y), rel in zip(xy, nb[:, 2])]
        try:
            fit = pixels.fit_scene(np.nan_to_num(med, nan=bkg), scene)
            dx, dy = fit["x"] - x0, fit["y"] - y0
            for x, y, rel in scene[1:]:
                if -2.0 < x < nx + 1.0 and -2.0 < y < ny + 1.0:
                    others += fit["amp"] * rel * pixels._gauss_pix(nx, ny, x + dx, y + dy, fit["sigma"])
            if not (np.isfinite(others).all() and np.isfinite(fit["amp"]) and fit["amp"] > 0):
                raise ValueError(f"scene fit not usable (amplitude {fit['amp']!r})")
            status = "fitted"
        except Exception as exc:  # noqa: BLE001 - no model of the neighbours: reported to the caller, never passed over in silence
            others[:] = 0.0
            status = "failed: " + repr(exc)[:150]
    others = np.minimum(others, base)
    total = float((base * taper).sum())
    share = float((others * taper).sum() / total) if total > 0 else 0.0
    return (base - others) * taper, x0, y0, share, status


def planted(cut: dict, img: np.ndarray, dx: float, dy: float, period: float, t0: float, dur: float, depth: float) -> dict:
    """A copy of the cutout in which a source with the target's flux and shape, displaced by (dx, dy) pixels, loses `depth` of it in transit."""
    from scipy.ndimage import shift

    out = dict(cut)
    out["flux"] = cut["flux"].copy()
    if depth > 0:
        inside = np.abs(((cut["t"] - t0 + 0.5 * period) % period) - 0.5 * period) < 0.5 * dur
        out["flux"][inside] -= depth * shift(img, (dy, dx), order=3, mode="constant", cval=0.0)
    return out


def one(job: tuple[dict, dict]) -> dict:
    c, r = job
    from newstars import pixels, stress
    from newstars.catalogs import gaia_cone

    ra, dec, eph = c["ra"], c["dec"], r["ephemeris"]
    period, t0, dur = eph["period"], eph["t0"], c["duration"]
    depth = (c.get("depth_masked_ppm") or c.get("depth_ppm") or 1000.0) * 1e-6
    gaia = gaia_cone(ra, dec, 1.6)
    gaia.attrs.update(ra=ra, dec=dec)
    target_g = float(gaia.iloc[0]["phot_g_mean_mag"])
    seen = pixels.visible_neighbours(gaia, target_g)
    fetch = pixels.fetch_cutout                       # the real one
    cuts, failed, fitted = {}, {}, 0
    for s in c["sectors"]:
        try:
            cut = fetch(ra, dec, s)
            if cut:
                img, x0, y0, share, status = target_image(cut, ra, dec, seen)
                if status.startswith("failed"):
                    failed[int(s)] = status            # without a model of the neighbours the template would dim them too: the sector is left out
                    continue
                fitted += status == "fitted"
                cuts[s] = (cut, img, x0, y0, share)
        except Exception:  # noqa: BLE001 - a sector that cannot be fetched is left out, as in the second stage
            pass
    rng = np.random.default_rng(c["tic"] % (2 ** 32))
    theta0 = rng.uniform(0, 90)
    trials = [("none", 0.0, 0.0, float(f), None) for f in PHASES_NULL] + [("target", 0.0, 0.0, float(f), None) for f in PHASES_ON]
    trials += [("offset", sep, theta0 + 90.0 * k, f, None) for sep in SEPARATIONS for k in range(4) for f in PHASES_OFF]
    near = [g for _, g in gaia.iloc[1:].iterrows() if 6.0 <= g["sep_arcsec"] <= 90.0][:6]      # the stars the test compares the target with
    trials += [("gaia star", float(g["sep_arcsec"]) / PIX, None, f, (float(g["ra"]), float(g["dec"]))) for g in near for f in PHASES_STAR]
    rows = []
    for kind, sep, angle, f, sky in trials:
        t_inj = t0 + f * period
        made = {}
        if kind == "offset":                              # one place on the sky, east and north of the target, the same in every sector
            east, north = sep * PIX * np.cos(np.radians(angle)), sep * PIX * np.sin(np.radians(angle))
            sky = (ra + east / 3600.0 / np.cos(np.radians(dec)), dec + north / 3600.0)
        for s, (cut, img, x0, y0, _) in cuts.items():
            if kind in ("gaia star", "offset"):
                x1, y1 = (float(v) for v in cut["wcs"].all_world2pix([[sky[0], sky[1]]], 0)[0])
                dx, dy = x1 - x0, y1 - y0
            else:
                dx, dy = 0.0, 0.0
            made[s] = planted(cut, img, dx, dy, period, t_inj, dur, 0.0 if kind == "none" else depth)
        pixels.fetch_cutout = lambda ra_, dec_, s, size=15, invert=False, made=made: made.get(s)
        try:
            loc = pixels.localise(ra, dec, list(cuts), period, t_inj, dur, neighbours=seen)
            src = pixels.assess_sources(loc, gaia, target_g, depth) if loc.get("sectors") else None
            where = stress.locate(loc, src)
            rows.append(dict(kind=kind, sep_arcsec=sep * PIX, phase=f, status=where["status"], sigma=(src or {}).get("detection_sigma"),
                             g_mag=float(next(g["phot_g_mean_mag"] for g in near if float(g["ra"]) == sky[0])) if kind == "gaia star" else None,
                             offset=loc.get("offset_arcsec"), offset_err=loc.get("offset_err"), n_used=loc.get("n_used"),
                             best_is_target=(src or {}).get("best_is_target")))
        except Exception as exc:  # noqa: BLE001
            rows.append(dict(kind=kind, sep_arcsec=sep * PIX, phase=f, status="error", error=repr(exc)[:150]))
        finally:
            pixels.fetch_cutout = fetch
    real = dict(sigma=(r.get("sources") or {}).get("detection_sigma"), offset=(r.get("localisation") or {}).get("offset_arcsec"))
    shares = [v[4] for v in cuts.values()]
    return dict(tic=c["tic"], depth_ppm=1e6 * depth, n_sectors=len(cuts), real=real, trials=rows, version=VERSION,
                scene_fit_failed=failed, n_scene_fitted=int(fitted),
                neighbour_share=float(np.median(shares)) if shares else None, neighbour_share_max=float(max(shares)) if shares else None)


def summary(res: dict) -> str:
    def frac(rows, status="target"):
        ok = [x for x in rows if x["status"] != "error"]
        return f"{sum(x['status'] == status for x in ok)}/{len(ok)}"

    t = res["trials"]
    none = [x for x in t if x["kind"] == "none"]
    sig = sorted(x["sigma"] for x in none if x.get("sigma") is not None)
    parts = [f"TIC {res['tic']} ({res['depth_ppm']:.0f} ppm, {res['n_sectors']} sectors, real detection {res['real']['sigma']:.1f} sigma)",
             f"nothing planted: significance up to {sig[-1]:.1f} (median {sig[len(sig) // 2]:.1f}), called on target {frac(none)}" if sig else "nothing planted: no result",
             f"on target: kept on target {frac([x for x in t if x['kind'] == 'target'])}"]
    for sep in SEPARATIONS:
        rows = [x for x in t if x["kind"] == "offset" and abs(x["sep_arcsec"] - sep * PIX) < 0.1]
        parts.append(f"{sep * PIX:.0f}\" away: left on target {frac(rows)}, rejected {frac(rows, 'elsewhere')}")
    rows = [x for x in t if x["kind"] == "gaia star"]
    if rows:
        parts.append(f"on Gaia neighbours: left on target {frac(rows)}, rejected {frac(rows, 'elsewhere')}")
    return " | ".join(parts)


if __name__ == "__main__":
    runs = [a for a in sys.argv[1:] if not a.isdigit()] or ["results/sgc", "results/sgc_north"]
    workers = next((int(a) for a in sys.argv[1:] if a.isdigit()), 4)
    jobs = []
    for run in runs:
        for c in json.loads((Path(run) / "candidates.json").read_text()):
            if c.get("status") == "new" and (c.get("stress") or {}).get("verdict") == "SURVIVES" and (not ONLY or int(c["tic"]) in ONLY):
                jobs.append((c, json.loads((Path(run) / "stress" / f"TIC{c['tic']}.json").read_text())))
    out = Path(f"results/validation/pixel_injection{TAG}.json")
    order = [int(c["tic"]) for c, _ in jobs]
    # A run that was interrupted carries on: candidates already done by this version of the test are kept.
    results = [x for x in (json.loads(out.read_text()) if out.exists() else []) if x.get("version") == VERSION and int(x["tic"]) in order]
    have = {int(x["tic"]) for x in results}
    with ProcessPoolExecutor(workers) as pool:
        for fut in as_completed([pool.submit(one, j) for j in jobs if int(j[0]["tic"]) not in have]):
            res = fut.result()
            results.append(res)
            results.sort(key=lambda x: order.index(int(x["tic"])))
            out.write_text(json.dumps(results))
            print(summary(res), flush=True)
