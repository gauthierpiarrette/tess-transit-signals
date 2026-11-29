"""False-positive probability with TRICERATOPS (Giacalone et al. 2021), the community-standard tool.

TRICERATOPS simulates every way a dip like the observed one can arise without a planet around
the target (an eclipsing binary on the target, on an unseen companion, on a background star,
on a catalogued neighbour, each at the observed period and at twice it), weighs them by how
common each is and how well it fits the folded light curve, and returns the summed
probability that the signal is not a planet (FPP) and that it comes from a neighbour (NFPP).

Optional: needs `pip install triceratops` (see the `deep` extra in pyproject.toml).
"""
from __future__ import annotations

import contextlib
import io
import os
import tempfile
import warnings
import zipfile

import numpy as np
import requests

from .lightcurve import LightCurve, USER_AGENT
from .pixels import TESSCUT

# Giacalone et al. 2021 thresholds
FPP_VALIDATED, FPP_LIKELY_PLANET, NFPP_MAX, NFPP_LIKELY_NEARBY = 0.015, 0.5, 1e-3, 0.1


def usable(result: dict) -> bool:
    """False for a blank answer: no named scenario, or a probability that is not a number."""
    scenarios = result.get("scenarios") or {}
    return bool(scenarios) and all(str(k).strip() for k in scenarios) and bool(np.isfinite(result.get("fpp", np.nan)))


def available() -> bool:
    try:
        import triceratops  # noqa: F401
        return True
    except Exception:  # noqa: BLE001
        return False


def folded_curve(lc: LightCurve, period: float, t0: float, duration: float, bin_minutes: float = 5.0,
                 exclude_long_cadence: bool = True) -> tuple[np.ndarray, np.ndarray, float, float]:
    """Phase-folded light curve around the transit: (days from mid-transit, flux, error, exposure days).

    `duration` is the full length of the dip in days. Binned to a few minutes when there are
    enough points to fill the bins, left as individual points otherwise.
    """
    m = np.ones(len(lc), dtype=bool)
    if exclude_long_cadence and (lc.dt < 0.01).sum() > 0.5 * len(lc):
        m = lc.dt < 0.01                       # keep the 10-minute sectors so one exposure time describes the data
    exptime = float(np.median(lc.dt[m]))
    half = float(np.clip(3.0 * duration, 0.1, 0.24 * period))
    ph = (lc.t[m] - t0 + 0.5 * period) % period - 0.5 * period
    sel = np.abs(ph) < half
    ph, f = ph[sel], lc.f[m][sel]
    width = bin_minutes / 1440.0
    if len(ph) > 8 * (2 * half / width):       # at least ~8 points per bin on average
        edges = np.arange(-half, half + 1e-9, width)
        idx = np.clip(np.digitize(ph, edges) - 1, 0, len(edges) - 2)
        cnt = np.bincount(idx, minlength=len(edges) - 1)
        good = cnt >= 3
        tb = (np.bincount(idx, weights=ph, minlength=len(edges) - 1) / np.maximum(cnt, 1))[good]
        fb = (np.bincount(idx, weights=f, minlength=len(edges) - 1) / np.maximum(cnt, 1))[good]
    else:
        order = np.argsort(ph)
        tb, fb = ph[order], f[order]
    oot = np.abs(tb) > 0.75 * duration
    fb = fb / np.median(fb[oot])
    return tb, fb, float(np.std(fb[oot])), exptime


class _DirectCutout:
    """Stand-in for lightkurve's cutout search (whose archive query is unreliable): same data, fetched directly."""

    def __init__(self, coord, sector):
        self.coord, self.sector = coord, sector

    def download_all(self, cutout_size):
        from astropy.io import fits

        r = requests.get(TESSCUT, timeout=(10, 240), headers={"User-Agent": USER_AGENT},
                         params=dict(ra=self.coord.ra.deg, dec=self.coord.dec.deg, y=cutout_size[1], x=cutout_size[0],
                                     units="px", sector=int(self.sector)))
        r.raise_for_status()
        z = zipfile.ZipFile(io.BytesIO(r.content))

        class _Holder:
            pass

        h = _Holder()
        h.hdu = fits.open(io.BytesIO(z.read(z.namelist()[0])))
        return [h]


def run(tic: int, sectors: list[int], lc: LightCurve, period: float, t0: float, duration: float, star: dict | None = None,
        on_target: bool = False, n_runs: int = 5, n_draws: int = 1_000_000, aperture_radius: float = 2.5, seed: int = 7) -> dict:
    """FPP and NFPP, averaged over several runs (the calculation is Monte Carlo and scatters).

    `star` may override the catalogued mass, radius and temperature of the target.
    `on_target=True` removes the catalogued neighbours from consideration; use it only once
    pixel-level analysis has shown the dip comes from the target's position.
    """
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        import triceratops.triceratops as tr

        tr.lightkurve.search_tesscut = lambda target, sector: _DirectCutout(target, sector)
        tb, fb, err, exptime = folded_curve(lc, period, t0, duration)
        cwd = os.getcwd()
        with tempfile.TemporaryDirectory() as tmp:
            os.chdir(tmp)                       # TRICERATOPS writes its field-star table into the current directory
            try:
                with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
                    target = tr.target(ID=int(tic), sectors=np.array(sectors), search_radius=6,
                                       lightkurve_cache_dir=os.path.join(tmp, "cache"))
                    for key, col in (("mass", "mass"), ("rad", "rad"), ("teff", "Teff"), ("logg", "logg")):
                        if star and star.get(key) is not None and np.isfinite(star[key]):
                            target.update_star(int(tic), col, float(star[key]))
                    aps = []
                    for i in range(len(target.pix_coords)):
                        cx, cy = target.pix_coords[i][0]
                        xs, ys = np.meshgrid(np.arange(np.floor(cx) - 4, np.floor(cx) + 5),
                                             np.arange(np.floor(cy) - 4, np.floor(cy) + 5))
                        sel = np.hypot(xs - cx, ys - cy) <= aperture_radius
                        aps.append(np.column_stack([xs[sel], ys[sel]]).astype(int))
                    target.calc_depths(tdepth=float(1.0 - fb.min()), all_ap_pixels=aps)
                    n_neighbours = int((target.stars["tdepth"].values[1:] > 0).sum())
                    if on_target:
                        target.remove_nearby_stars()
                    runs, tables = [], []
                    for i_run in range(n_runs):
                        np.random.seed(int(seed) * 1000 + i_run)     # TRICERATOPS draws from numpy's global generator
                        target.calc_probs(time=tb, flux_0=fb, flux_err_0=err, P_orb=period, exptime=exptime,
                                          nsamples=max(int(round(exptime * 1440.0 / 1.0)), 5), N=n_draws,
                                          parallel=True, verbose=0)
                        runs.append((float(target.FPP), float(target.NFPP)))
                        tables.append(target.probs[["scenario", "prob"]].copy())
            finally:
                os.chdir(cwd)
    import pandas as pd

    runs_a = np.array(runs)
    by = pd.concat(tables).groupby("scenario")["prob"].sum() / n_runs
    by = by.sort_values(ascending=False)
    fpp_mean, nfpp_mean = float(runs_a[:, 0].mean()), float(runs_a[:, 1].mean())
    if not usable(dict(fpp=fpp_mean, scenarios={k: float(v) for k, v in by.items() if v > 1e-4})):
        # Seen for stars whose catalogue entry lacks a mass or radius: every scenario comes back blank.
        raise RuntimeError("TRICERATOPS returned no usable answer for this star")
    if fpp_mean < FPP_VALIDATED and nfpp_mean < NFPP_MAX:
        label = "statistically validated planet"
    elif fpp_mean < FPP_LIKELY_PLANET and nfpp_mean < NFPP_MAX:
        label = "likely planet"
    elif nfpp_mean > NFPP_LIKELY_NEARBY:
        label = "likely a neighbouring star"
    else:
        label = "ambiguous" if fpp_mean < 0.9 else "likely false positive"
    return dict(fpp=fpp_mean, fpp_std=float(runs_a[:, 0].std()), nfpp=nfpp_mean, nfpp_std=float(runs_a[:, 1].std()),
                n_runs=n_runs, on_target=on_target, n_neighbours_considered=0 if on_target else n_neighbours,
                scenarios={k: float(v) for k, v in by.items() if v > 1e-4}, label=label,
                planet_probability=float(1.0 - fpp_mean), n_bins=int(len(tb)), fold_scatter_ppm=float(err * 1e6),
                star_used={k: (float(star[k]) if star and star.get(k) is not None else None) for k in ("mass", "rad", "teff")})


SCENARIO_NAMES = {
    "TP": "planet on the target star",
    "PTP": "planet on the target, which also has an unseen bound companion star",
    "DTP": "planet on the target, with an unrelated star in the line of sight",
    "STP": "planet on an unseen bound companion star",
    "BTP": "planet on an unrelated background star",
    "NTP": "planet on a catalogued neighbour",
    "EB": "eclipsing binary: the target itself",
    "EBx2P": "eclipsing binary at twice the period: the target itself",
    "PEB": "target is an eclipsing binary, plus an unseen bound companion",
    "PEBx2P": "target is an eclipsing binary at twice the period, plus an unseen bound companion",
    "SEB": "eclipsing binary on an unseen bound companion",
    "SEBx2P": "eclipsing binary at twice the period on an unseen bound companion",
    "DEB": "target is an eclipsing binary, with an unrelated star in the line of sight",
    "DEBx2P": "target is an eclipsing binary at twice the period, with an unrelated star in the line of sight",
    "BEB": "eclipsing binary on an unrelated background star",
    "BEBx2P": "eclipsing binary at twice the period on a background star",
    "NEB": "eclipsing binary on a catalogued neighbour",
    "NEBx2P": "eclipsing binary at twice the period on a catalogued neighbour",
}
