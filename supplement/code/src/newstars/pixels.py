"""Pixel-level localisation: where on the sky does the dip actually come from?

A light curve sums a patch of sky about a minute of arc across, so it cannot tell which star in
the patch is dimming. The images can. For every transit we subtract the frames taken during
it from the frames just before and after; what is left is a picture of the light that went
missing, and it looks like a star sitting at the position of whatever is being eclipsed.
Comparing that position with the target's own image, sector by sector, pins the source down
to a few arcseconds, an order of magnitude finer than a TESS pixel.
"""
from __future__ import annotations

import io
import time
import zipfile

import numpy as np
import requests
from astropy.io import fits
from astropy.wcs import WCS
from scipy.optimize import least_squares
from scipy.special import erf

from .lightcurve import USER_AGENT

TESSCUT = "https://mast.stsci.edu/tesscut/api/v0.1/astrocut"
PIXEL_ARCSEC = 21.0
CORE = 0.35          # |dt| below this many durations counts as in transit
OUT_INNER = 0.75     # out-of-transit comparison frames lie between these many durations...
OUT_OUTER = 3.0      # ...either side of mid-transit
SEARCH_RADIUS_PIX = 3.5   # look for the missing light this close to the target; beyond it nothing reaches the aperture
MIN_AMP_SNR = 3.0         # a sector's position counts only if the missing light is this significant in it
POSITION_FLOOR = 1.5      # arcsec per axis: systematic limit of positions (confirmed planets scatter by this much)


def fetch_cutout(ra: float, dec: float, sector: int, size: int = 15, retries: int = 3, invert: bool = False) -> dict | None:
    """Calibrated image stack around a position for one sector, read straight into memory."""
    last = None
    for attempt in range(retries):
        try:
            r = requests.get(TESSCUT, params=dict(ra=ra, dec=dec, y=size, x=size, units="px", sector=sector),
                             headers={"User-Agent": USER_AGENT}, timeout=(10, 240))
            if r.status_code == 200 and r.content[:2] == b"PK":
                break
            last = f"HTTP {r.status_code}"
        except requests.RequestException as exc:
            last = repr(exc)
        time.sleep(2.0 * (attempt + 1))
    else:
        raise RuntimeError(f"TESScut failed for sector {sector}: {last}")
    z = zipfile.ZipFile(io.BytesIO(r.content))
    names = z.namelist()
    if not names:
        return None
    with fits.open(io.BytesIO(z.read(names[0]))) as h:
        d = h[1].data
        ok = (d["QUALITY"] == 0) & np.isfinite(d["TIME"])
        flux = np.asarray(d["FLUX"][ok], dtype=np.float64)
        if invert:                                  # null test: every pixel flipped about its median
            flux = 2.0 * np.nanmedian(flux, axis=0) - flux
        ok2 = np.isfinite(flux).all(axis=(1, 2)) & (flux.sum(axis=(1, 2)) != 0)
        return dict(sector=sector, t=np.asarray(d["TIME"][ok], dtype=np.float64)[ok2], flux=flux[ok2],
                    wcs=WCS(h[2].header), camera=h[0].header.get("CAMERA"), ccd=h[0].header.get("CCD"))


def event_images(cut: dict, period: float, t0: float, dur: float) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """One 'missing light' image per transit, plus the ordinary image of the field.

    For each transit the frames within a few durations are fitted, pixel by pixel, with a
    straight line plus a step during the transit. The step height (positive = light lost) is
    that pixel's value in the transit's difference image. The straight line absorbs slow
    background changes, which is what makes single transits usable.
    """
    t, flux = cut["t"], cut["flux"]
    n, ny, nx = flux.shape
    y = flux.reshape(n, ny * nx)
    epochs = np.arange(np.ceil((t.min() - t0) / period), np.floor((t.max() - t0) / period) + 1)
    images, weights, used = [], [], []
    out_all = np.ones(n, dtype=bool)
    for e in epochs:
        dt = (t - (t0 + e * period)) / dur
        inn = np.abs(dt) < CORE
        out = (np.abs(dt) > OUT_INNER) & (np.abs(dt) < OUT_OUTER)
        out_all &= np.abs(dt) > OUT_INNER
        if inn.sum() < 2 or (out & (dt < 0)).sum() < 3 or (out & (dt > 0)).sum() < 3:
            continue
        sel = inn | out
        a = np.column_stack([np.ones(sel.sum()), dt[sel], -inn[sel].astype(float)])
        coef, *_ = np.linalg.lstsq(a, y[sel], rcond=None)
        # The sky brightens and fades over the whole cutout at once (scattered light). That shared
        # level carries no information about where the dip is, and left in it would swamp the
        # pixel-to-pixel noise estimate, so each image is referred to its own median.
        images.append((coef[2] - np.median(coef[2])).reshape(ny, nx))
        weights.append(inn.sum() * out.sum() / (inn.sum() + out.sum()))
        used.append(e)
    direct = np.median(flux[out_all], axis=0)
    return np.array(images), np.array(weights), direct


def control_images(cut: dict, period: float, t0: float, dur: float, max_shifts: int = 40) -> np.ndarray:
    """Difference images built at times when no transit happens: what one event's image looks like when it is pure noise."""
    lo, hi = 3.5 * dur, period - 3.5 * dur
    if hi <= lo:
        return np.zeros((0,) + cut["flux"].shape[1:])
    shifts = np.arange(lo, hi, max(period / 14.0, 2.0 * dur))[:max_shifts]
    imgs = [event_images(cut, period, t0 + sh, dur)[0] for sh in shifts]
    imgs = [im for im in imgs if len(im)]
    return np.concatenate(imgs) if imgs else np.zeros((0,) + cut["flux"].shape[1:])


def combine(images: np.ndarray, weights: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Weighted mean difference image and its per-pixel standard error from event-to-event scatter."""
    w = weights / weights.sum()
    mean = np.tensordot(w, images, axes=1)
    var = np.tensordot(w, (images - mean) ** 2, axes=1) * (w**2).sum() / max(1.0 - (w**2).sum(), 1e-9)
    return mean, np.sqrt(var)


def _gauss_pix(nx: int, ny: int, x0: float, y0: float, sigma: float) -> np.ndarray:
    """A circular Gaussian integrated over each pixel (pixel centres at integer coordinates)."""
    s = sigma * np.sqrt(2.0)
    gx = 0.5 * (erf((np.arange(nx) + 0.5 - x0) / s) - erf((np.arange(nx) - 0.5 - x0) / s))
    gy = 0.5 * (erf((np.arange(ny) + 0.5 - y0) / s) - erf((np.arange(ny) - 0.5 - y0) / s))
    return np.outer(gy, gx)


def fit_position(img: np.ndarray, guess: tuple[float, float], half: int = 2, err: np.ndarray | None = None,
                 sigma: float | None = None) -> dict:
    """Fit a point source plus a flat background in a small window; return its sub-pixel position."""
    ny, nx = img.shape
    cx, cy = int(round(guess[0])), int(round(guess[1]))
    x1, x2 = max(cx - half, 0), min(cx + half + 1, nx)
    y1, y2 = max(cy - half, 0), min(cy + half + 1, ny)
    sub = img[y1:y2, x1:x2]
    w = np.ones_like(sub) if err is None else 1.0 / np.maximum(err[y1:y2, x1:x2], 1e-9)

    def resid(p):
        s = sigma if sigma is not None else p[4]
        model = p[0] * _gauss_pix(x2 - x1, y2 - y1, p[1] - x1, p[2] - y1, s) + p[3]
        return ((sub - model) * w).ravel()

    p0 = [float(sub.sum() - sub.min() * sub.size), guess[0], guess[1], float(sub.min())]
    lo, hi = [-np.inf, x1 - 0.5, y1 - 0.5, -np.inf], [np.inf, x2 - 0.5, y2 - 0.5, np.inf]
    if sigma is None:
        p0.append(0.8); lo.append(0.45); hi.append(1.6)
    p0[1] = float(np.clip(p0[1], lo[1] + 0.01, hi[1] - 0.01))
    p0[2] = float(np.clip(p0[2], lo[2] + 0.01, hi[2] - 0.01))
    sol = least_squares(resid, p0, bounds=(lo, hi))
    return dict(amp=sol.x[0], x=sol.x[1], y=sol.x[2], bkg=sol.x[3], sigma=sigma if sigma is not None else sol.x[4],
                chi2=float((sol.fun**2).sum()), dof=sub.size - len(p0))


def fit_scene(img: np.ndarray, stars: list[tuple[float, float, float]], half: int = 3) -> dict:
    """Pin the catalogue onto the image: where exactly is the target in this picture?

    The target's own image is the obvious reference for "where the target is", but a bright
    neighbour a pixel or two away drags a single-star fit toward itself. So every known star
    in the window is fitted at once as one rigid pattern: separations and relative
    brightnesses come from the catalogue, and only a shared shift, the blur width, one overall
    brightness and the sky level are free. `stars` holds (x, y, brightness relative to the
    target) with the target first; positions are the catalogue's predictions.
    """
    ny, nx = img.shape
    tx, ty = stars[0][:2]
    cx, cy = int(round(tx)), int(round(ty))
    x1, x2 = max(cx - half, 0), min(cx + half + 1, nx)
    y1, y2 = max(cy - half, 0), min(cy + half + 1, ny)
    sub = img[y1:y2, x1:x2].ravel()
    inside = [(x, y, r) for x, y, r in stars if x1 - 2.0 < x < x2 + 1.0 and y1 - 2.0 < y < y2 + 1.0]

    def solve(p):
        pattern = sum(r * _gauss_pix(x2 - x1, y2 - y1, x + p[0] - x1, y + p[1] - y1, p[2]) for x, y, r in inside).ravel()
        a = np.column_stack([pattern, np.ones(sub.size)])
        coef, *_ = np.linalg.lstsq(a, sub, rcond=None)
        return coef, sub - a @ coef

    grid = [(dx, dy) for dx in np.arange(-1.0, 1.01, 0.25) for dy in np.arange(-1.0, 1.01, 0.25)]
    dx0, dy0 = min(grid, key=lambda g: float((solve((g[0], g[1], 0.8))[1] ** 2).sum()))
    sol = least_squares(lambda p: solve(p)[1], [dx0, dy0, 0.8], bounds=([-1.6, -1.6, 0.45], [1.6, 1.6, 1.6]))
    coef, _ = solve(sol.x)
    return dict(x=tx + sol.x[0], y=ty + sol.x[1], sigma=float(sol.x[2]), amp=float(coef[0]), bkg=float(coef[1]),
                n_stars=len(inside))


def _sky_offset(wcs: WCS, xy_from: tuple[float, float], xy_to: tuple[float, float], dec: float) -> tuple[float, float]:
    """Offset between two pixel positions as (east, north) arcseconds."""
    (ra1, de1), (ra2, de2) = wcs.all_pix2world([list(xy_from), list(xy_to)], 0)
    return float((ra2 - ra1) * np.cos(np.radians(dec)) * 3600.0), float((de2 - de1) * 3600.0)


def localise_sector(cut: dict, ra: float, dec: float, period: float, t0: float, dur: float,
                    n_boot: int = 300, seed: int = 1, neighbours: list[tuple[float, float, float]] | None = None) -> dict | None:
    """Where the dip comes from in one sector, relative to the target's own image.

    `neighbours` are (ra, dec, brightness relative to the target) of other stars bright enough
    to show in the image; with them the target's reference position stays unbiased in crowded
    fields (see fit_scene).
    """
    images, weights, direct = event_images(cut, period, t0, dur)
    if len(images) < 1:
        return None
    many = len(images) >= 5
    if many:
        # Drop transits whose difference image is far noisier than the rest (scattered light, momentum dumps).
        noise = np.array([np.median(np.abs(im - np.median(im))) for im in images])
        keep = noise < 3.0 * np.median(noise)
        images, weights = images[keep], weights[keep]
        diff, err = combine(images, weights)
    else:
        # Too few transits to learn the noise from their own scatter: learn it from images made the
        # same way at moments when nothing happens.
        ctrl = control_images(cut, period, t0, dur)
        if len(ctrl) < 8:
            return None
        diff = np.tensordot(weights / weights.sum(), images, axes=1)
        single = 1.4826 * np.median(np.abs(ctrl - np.median(ctrl, axis=0)), axis=0)
        err = np.maximum(single, 1e-9) / np.sqrt(len(images))
    wcs = cut["wcs"]
    tx, ty = (float(v) for v in wcs.all_world2pix([[ra, dec]], 0)[0])

    snr = diff / err
    yy, xx = np.mgrid[:diff.shape[0], :diff.shape[1]]
    near = np.hypot(xx - tx, yy - ty) <= SEARCH_RADIUS_PIX
    score = np.where(near, _smooth3(diff) / np.median(err), -np.inf)
    py, px = np.unravel_index(np.argmax(score), diff.shape)                 # brightest spot of missing light
    scene = [(tx, ty, 1.0)]
    if neighbours:
        nb = np.array(neighbours, dtype=float)
        scene += [(float(x), float(y), float(r)) for (x, y), r in zip(wcs.all_world2pix(nb[:, :2], 0), nb[:, 2])]
    ref = fit_scene(direct, scene)                           # the target as it normally appears
    src = fit_position(diff, (px, py), err=err, sigma=ref["sigma"])
    east, north = _sky_offset(wcs, (ref["x"], ref["y"]), (src["x"], src["y"]), dec)
    cat_e, cat_n = _sky_offset(wcs, (tx, ty), (ref["x"], ref["y"]), dec)

    rng = np.random.default_rng(seed + cut["sector"])
    boots = []
    for _ in range(n_boot):
        if many:
            idx = rng.integers(0, len(images), len(images))
            d, _ = combine(images[idx], weights[idx])
        else:
            d = diff + ctrl[rng.integers(0, len(ctrl), len(images))].mean(axis=0)   # one more helping of real noise
        f = fit_position(d, (src["x"], src["y"]), err=err, sigma=ref["sigma"])
        boots.append(_sky_offset(wcs, (ref["x"], ref["y"]), (f["x"], f["y"]), dec) + (f["amp"],))
    boots = np.array(boots)
    amp_snr = float(src["amp"] / max(boots[:, 2].std(), 1e-12))

    # Total light lost, as a fraction of the target's own light in the same window: the depth
    # the transit would have if this star were alone in the sky.
    depth = src["amp"] / ref["amp"] if ref["amp"] > 0 else np.nan
    return dict(sector=cut["sector"], camera=cut["camera"], ccd=cut["ccd"], n_transits=int(len(images)),
                peak_pixel=(int(px), int(py)), target_pixel=(tx, ty), peak_snr=float(snr[py, px]), amp_snr=amp_snr,
                ref_amp=float(ref["amp"]),
                east=east, north=north, east_err=float(boots[:, 0].std()), north_err=float(boots[:, 1].std()),
                offset_arcsec=float(np.hypot(east, north)), catalog_east=cat_e, catalog_north=cat_n,
                psf_sigma_pix=float(ref["sigma"]), depth_pixel_ppm=float(depth * 1e6),
                diff=diff, err=err, direct=direct, wcs=wcs, boots=boots,
                source_xy=(src["x"], src["y"]), ref_xy=(ref["x"], ref["y"]))


def aperture_depths(cut: dict, ra: float, dec: float, period: float, t0: float, dur: float,
                    radius: float = 1.8) -> np.ndarray:
    """Depth of every single transit from our own photometry of the images.

    Sums a small circle of pixels on the target, subtracts the sky measured further out, and
    for each transit compares the middle of the dip with the hours either side. Independent of
    the archive's light curve: different aperture, background and detrending.
    Returns rows of (sector, transit number, fractional depth, error).
    """
    t, flux = cut["t"], cut["flux"]
    ny, nx = flux.shape[1:]
    tx, ty = cut["wcs"].all_world2pix([[ra, dec]], 0)[0]
    yy, xx = np.mgrid[:ny, :nx]
    r = np.hypot(xx - tx, yy - ty)
    sky = np.median(flux[:, r > 3.5], axis=1)
    lc = (flux[:, r <= radius] - sky[:, None]).sum(axis=1)
    rows = []
    for e in np.arange(np.ceil((t.min() - t0) / period), np.floor((t.max() - t0) / period) + 1):
        dt = (t - (t0 + e * period)) / dur
        inn = np.abs(dt) < CORE
        out = (np.abs(dt) > 1.0) & (np.abs(dt) < 3.5)
        if inn.sum() < 2 or (out & (dt < 0)).sum() < 3 or (out & (dt > 0)).sum() < 3:
            continue
        sel = inn | out
        a = np.column_stack([np.ones(sel.sum()), dt[sel], -inn[sel].astype(float)])
        coef, *_ = np.linalg.lstsq(a, lc[sel], rcond=None)
        if coef[0] <= 0:
            continue
        resid = lc[sel] - a @ coef
        sig = resid.std(ddof=3) * np.sqrt(1.0 / inn.sum() + 1.0 / out.sum())
        rows.append((cut["sector"], int(e), coef[2] / coef[0], sig / coef[0]))
    return np.array(rows).reshape(-1, 4)


def odd_even(events: np.ndarray, n_perm: int = 5000, seed: int = 3) -> dict | None:
    """Do alternate transits differ in depth? If so the true period is double and two stars are eclipsing each other.

    Significance comes from shuffling which transits are called odd: it needs no noise model,
    so correlated noise and underestimated error bars cannot inflate it.
    """
    if len(events) < 8:
        return None
    sec, ep, dep, err = events.T
    med = np.median(dep)
    good = np.abs(dep - med) < 5.0 * 1.4826 * np.median(np.abs(dep - med)) + 1e-12
    sec, ep, dep, err = sec[good], ep[good], dep[good], err[good]
    odd = ep.astype(int) % 2 == 1
    if odd.sum() < 3 or (~odd).sum() < 3:
        return None
    w = 1.0 / err**2

    def diff(mask):
        return float((dep * w)[mask].sum() / w[mask].sum() - (dep * w)[~mask].sum() / w[~mask].sum())

    def mean_err(mask):
        m = (dep * w)[mask].sum() / w[mask].sum()
        chi = ((dep[mask] - m) ** 2 * w[mask]).sum() / max(mask.sum() - 1, 1)
        return float(m), float(np.sqrt(1.0 / w[mask].sum()) * max(np.sqrt(chi), 1.0))

    observed = diff(odd)
    rng = np.random.default_rng(seed)
    perm = np.array([diff(rng.permutation(odd)) for _ in range(n_perm)])
    (mo, eo), (me, ee) = mean_err(odd), mean_err(~odd)
    per_sector = {}
    for s in np.unique(sec):
        m = sec == s
        if (m & odd).sum() >= 2 and (m & ~odd).sum() >= 2:
            a = (dep * w)[m & odd].sum() / w[m & odd].sum()
            b = (dep * w)[m & ~odd].sum() / w[m & ~odd].sum()
            per_sector[int(s)] = float((a - b) * 1e6)
    n_extreme = int((np.abs(perm) >= abs(observed)).sum())
    return dict(odd_ppm=mo * 1e6, odd_err_ppm=eo * 1e6, even_ppm=me * 1e6, even_err_ppm=ee * 1e6,
                diff_ppm=observed * 1e6, sigma=float(abs(observed) / perm.std()), n_perm=n_perm,
                p_value=float((n_extreme + 1) / (n_perm + 1)), n_odd=int(odd.sum()), n_even=int((~odd).sum()),
                per_sector_diff_ppm=per_sector, relative_diff=float(observed / (0.5 * (mo + me))),
                same_sign_sectors=int(sum(np.sign(v) == np.sign(observed) for v in per_sector.values())))


def _smooth3(img: np.ndarray) -> np.ndarray:
    p = np.pad(img, 1, mode="edge")
    return sum(p[i:i + img.shape[0], j:j + img.shape[1]] for i in range(3) for j in range(3)) / 9.0


def localise(ra: float, dec: float, sectors: list[int], period: float, t0: float, dur: float, size: int = 15,
             neighbours: list[tuple[float, float, float]] | None = None, invert: bool = False) -> dict:
    """Combine every sector into one position for the source of the dip, with uncertainty."""
    per_sector, failures, events = [], [], []
    for s in sectors:
        try:
            cut = fetch_cutout(ra, dec, s, size=size, invert=invert)
            res = localise_sector(cut, ra, dec, period, t0, dur, neighbours=neighbours) if cut else None
            if cut:
                events.append(aperture_depths(cut, ra, dec, period, t0, dur))
        except Exception as exc:  # noqa: BLE001 - one bad sector must not lose the rest
            failures.append(f"sector {s}: {exc!r}")
            continue
        if res:
            per_sector.append(res)
    events = np.concatenate(events) if events else np.zeros((0, 4))
    out = dict(sectors=per_sector, failures=failures, events=events)
    used = [r for r in per_sector if r["amp_snr"] >= MIN_AMP_SNR]
    out["n_used"] = len(used)
    if not used:
        return out
    e = np.array([r["east"] for r in used]); n = np.array([r["north"] for r in used])
    ee = np.array([max(r["east_err"], 0.3) for r in used]); ne = np.array([max(r["north_err"], 0.3) for r in used])
    we, wn = 1 / ee**2, 1 / ne**2
    east, north = float((e * we).sum() / we.sum()), float((n * wn).sum() / wn.sum())
    # Uncertainty: the larger of the formal error and the sector-to-sector scatter (which includes
    # systematic differences between cameras and pointings that the bootstrap cannot see).
    k = len(used)
    formal_e, formal_n = float(we.sum() ** -0.5), float(wn.sum() ** -0.5)
    if k >= 3:
        scat_e = float(np.sqrt((we * (e - east) ** 2).sum() / we.sum() / (k - 1)))
        scat_n = float(np.sqrt((wn * (n - north) ** 2).sum() / wn.sum() / (k - 1)))
    else:
        scat_e = scat_n = 0.0
    east_err, north_err = max(formal_e, scat_e), max(formal_n, scat_n)
    off = float(np.hypot(east, north))
    off_err = float(np.hypot(east * east_err, north * north_err) / off) if off > 0 else float(np.hypot(east_err, north_err))
    out.update(east=east, north=north, east_err=east_err, north_err=north_err,
               offset_arcsec=off, offset_err=off_err, offset_sigma=float(np.hypot(east / east_err, north / north_err)),
               radius_3sigma=float(3.0 * max(east_err, north_err)))
    return out


def source_strength(per_sector: list[dict], ra: float, dec: float, star_ra: float, star_dec: float) -> dict:
    """How well does a point source at one catalogued position explain the missing light, over all sectors?

    The difference image of every sector is fitted with a star-shaped blob fixed at that
    position (plus a flat level). Returns the improvement in chi-squared over "no source at
    all", and the implied flux loss as a fraction of the target's brightness. Comparing this
    number between stars says which one is dimming, without ever having to find a peak, so it
    works for dips too shallow to see in any single image.
    """
    dchi2, num, den, n = 0.0, 0.0, 0.0, 0
    for r in per_sector:
        wcs = r["wcs"]
        sx, sy = (float(v) for v in wcs.all_world2pix([[star_ra, star_dec]], 0)[0])
        sx += r["ref_xy"][0] - r["target_pixel"][0]          # same registration shift as the target
        sy += r["ref_xy"][1] - r["target_pixel"][1]
        ny, nx = r["diff"].shape
        if not (0.5 <= sx <= nx - 1.5 and 0.5 <= sy <= ny - 1.5):
            continue
        err = np.maximum(r["err"], 0.5 * np.median(r["err"])).ravel()
        w, d = 1.0 / err**2, r["diff"].ravel()
        psf = _gauss_pix(nx, ny, sx, sy, r["psf_sigma_pix"]).ravel()
        a11, a12, a22 = (w * psf * psf).sum(), (w * psf).sum(), w.sum()
        det = a11 * a22 - a12**2
        amp = ((w * psf * d).sum() * a22 - (w * d).sum() * a12) / det
        var = a22 / det
        dchi2 += float(np.sign(amp) * amp**2 / var)          # a brightening counts against the star
        if r["ref_amp"] > 0:
            num += (amp / r["ref_amp"]) / (var / r["ref_amp"] ** 2); den += 1.0 / (var / r["ref_amp"] ** 2)
        n += 1
    return dict(dchi2=dchi2, n_sectors=n, flux_loss_ppm=float(num / den * 1e6) if den > 0 else None,
                snr=float(num / np.sqrt(den)) if den > 0 else None)


def visible_neighbours(gaia, target_g: float, max_dmag: float = 5.0, max_sep: float = 110.0) -> list[tuple[float, float, float]]:
    """(ra, dec, brightness relative to the target) of Gaia stars bright enough to shape the target's image.

    Uses Gaia's red band where available: it is the closest match to what TESS sees.
    """
    target = gaia.iloc[0]                       # nearest source = the target itself
    out = []
    for _, g in gaia.iloc[1:].iterrows():
        if g["sep_arcsec"] > max_sep or g["phot_g_mean_mag"] > target_g + max_dmag:
            continue
        both_red = np.isfinite(g.get("phot_rp_mean_mag", np.nan)) and np.isfinite(target.get("phot_rp_mean_mag", np.nan))
        dmag = (g["phot_rp_mean_mag"] - target["phot_rp_mean_mag"]) if both_red else (g["phot_g_mean_mag"] - target_g)
        out.append((float(g["ra"]), float(g["dec"]), float(10 ** (-0.4 * dmag))))
    return out


def assess_sources(loc: dict, gaia, target_g: float, depth: float, max_sep: float = 90.0) -> dict:
    """Which star is dimming: the target or a neighbour?

    A neighbour can only mimic the dip if it is bright enough (an eclipse cannot remove more
    than all of a star's light) and if the missing light sits on it. Each bright-enough star
    gets the same fit as the target (see source_strength); the one that explains the images
    best is the source.
    """
    ra, dec = gaia.attrs["ra"], gaia.attrs["dec"]
    secs = loc.get("sectors") or []
    target = source_strength(secs, ra, dec, ra, dec)
    rows = []
    for _, g in gaia.iloc[1:].iterrows():       # row 0 is the target itself
        if g["sep_arcsec"] > max_sep:
            continue
        de = (g["ra"] - ra) * np.cos(np.radians(dec)) * 3600.0
        dn = (g["dec"] - dec) * 3600.0
        dmag = float(g["phot_g_mean_mag"] - target_g)
        needed = depth * 10 ** (0.4 * dmag)          # eclipse depth the neighbour itself would need
        row = dict(source_id=str(g["source_id"]), sep_arcsec=float(g["sep_arcsec"]), east=float(de), north=float(dn),
                   g_mag=float(g["phot_g_mean_mag"]), dmag=dmag, needed_depth=float(needed), bright_enough=bool(needed <= 1.0))
        if row["bright_enough"]:
            st = source_strength(secs, ra, dec, float(g["ra"]), float(g["dec"]))
            row.update(dchi2=st["dchi2"], n_sectors=st["n_sectors"], margin=float(target["dchi2"] - st["dchi2"]))
            if "east" in loc:
                row["sigma_from_centroid"] = float(np.hypot((de - loc["east"]) / np.hypot(loc["east_err"], POSITION_FLOOR),
                                                            (dn - loc["north"]) / np.hypot(loc["north_err"], POSITION_FLOOR)))
        rows.append(row)
    capable = [r for r in rows if r["bright_enough"] and r.get("n_sectors")]
    best = max(capable, key=lambda r: r["dchi2"], default=None)
    best_dchi2 = max(target["dchi2"], best["dchi2"] if best else -np.inf)
    return dict(target=target, neighbours=rows, detection_sigma=float(np.sqrt(max(best_dchi2, 0.0))),
                best_neighbour=best, best_is_target=bool(best is None or target["dchi2"] >= best["dchi2"]))
