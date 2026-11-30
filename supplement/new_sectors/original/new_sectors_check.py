"""Out-of-sample check of TIC 116156680 in TESS sectors 106 and 107.

The published ephemeris (Zenodo DOI 10.5281/zenodo.24662462, Table 1 posterior medians) predicts
transits in sectors 106 and 107, which TESS observed in July-September 2026 and which played no
part in finding or selecting the signal. Each predicted transit is measured with the image
photometry of the published odd/even test (pixels.aperture_depths: 1.8-pixel aperture, sky beyond
3.5 pixels, a line plus a step fitted to every transit, search duration 0.0963 d). The depth is
compared with the same measurement in the five original sectors, and its noise is taken from the
same measurement repeated at shifted times in the new sectors, where no transit is expected.

Decision rule, fixed before the new sectors were examined:
  seen          new depth >= 3 sigma above zero and within 2 sigma of the old depth
  contradicted  new depth < 2 sigma above zero and more than 3 sigma below the old depth
  inconclusive  otherwise
sigma is the larger of the formal error and the robust scatter of the shifted-time controls.

The cutouts are read into memory only; nothing but the JSON summary (and the optional figure) is written.

    .venv/bin/python scripts/new_sectors_check.py [--out results/validation/new_sectors_check.json] [--plot FILE.png]
"""
from __future__ import annotations

import argparse
import json
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

from newstars import code_fingerprint, pixels

RA, DEC = 7.6118670, -37.3374517
P, T0 = 11.4674163, 3199.03883                          # published posterior medians (Table 1)
P_MAP, T0_MAP = 11.467364360622199, 3199.037526860517   # ephemeris of the saved image tests (fit_seed7.json)
DUR = 0.09625043                                         # search duration, as in the saved image tests
T14 = 2.22 / 24.0                                        # published duration; figure only
OLD, NEW = [2, 29, 69, 96, 105], [106, 107]
SAVED_ODD_EVEN = dict(odd_ppm=3872.2, odd_err_ppm=518.8, even_ppm=2635.0, even_err_ppm=373.1, n_odd=3, n_even=7)


def combined(rows: np.ndarray) -> tuple[float, float, int]:
    """Inverse-variance mean depth of a set of single-transit rows (sector, epoch, depth, error)."""
    if len(rows) == 0:
        return float("nan"), float("nan"), 0
    w = 1.0 / rows[:, 3] ** 2
    return float((rows[:, 2] * w).sum() / w.sum()), float(w.sum() ** -0.5), len(rows)


def depths(cuts: list[dict], period: float, t0: float) -> np.ndarray:
    rows = [pixels.aperture_depths(c, RA, DEC, period, t0, DUR) for c in cuts]
    return np.concatenate(rows) if rows else np.zeros((0, 4))


def control_depths(cuts: list[dict], period: float, t0: float) -> np.ndarray:
    """The same combined depth at shifted times, at least five durations from any predicted transit."""
    out = []
    for sh in np.arange(5.0 * DUR, period - 5.0 * DUR, DUR):
        d, _, n = combined(depths(cuts, period, t0 + sh))
        if n:
            out.append(d)
    return np.array(out)


def robust_std(x: np.ndarray) -> float:
    return float(1.4826 * np.median(np.abs(x - np.median(x))))


def photometry(cut: dict) -> tuple[np.ndarray, np.ndarray]:
    """The light curve that aperture_depths fits (same aperture and sky), for the figure."""
    t, flux = cut["t"], cut["flux"]
    ny, nx = flux.shape[1:]
    tx, ty = cut["wcs"].all_world2pix([[RA, DEC]], 0)[0]
    yy, xx = np.mgrid[:ny, :nx]
    r = np.hypot(xx - tx, yy - ty)
    sky = np.median(flux[:, r > 3.5], axis=1)
    return t, (flux[:, r <= 1.8] - sky[:, None]).sum(axis=1)


def flatten(t: np.ndarray, f: np.ndarray) -> np.ndarray:
    """Relative flux: divided by a one-day running median computed with the predicted transits masked."""
    order = np.argsort(t)
    t, f = t[order], f[order]
    phase = ((t - T0 + 0.5 * P) % P) - 0.5 * P
    keep = np.abs(phase) > 1.5 * T14
    tk, fk = t[keep], f[keep]
    lo, hi = np.searchsorted(tk, t - 0.5), np.searchsorted(tk, t + 0.5)
    rel = np.full(len(t), np.nan)
    for i in range(len(t)):
        if hi[i] - lo[i] >= 20:
            rel[i] = f[i] / np.median(fk[lo[i]:hi[i]]) - 1.0
    out = np.full(len(t), np.nan)
    out[order] = rel
    return out


def plot(path: Path, panels: list[tuple[str, np.ndarray, np.ndarray]], expect_ppm: float) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, len(panels), figsize=(10, 4), sharey=True)
    for ax, (title, t, rel) in zip(np.atleast_1d(axes), panels):
        hours = (((t - T0 + 0.5 * P) % P) - 0.5 * P) * 24.0
        m = np.isfinite(rel) & (np.abs(hours) < 6.0)
        ax.scatter(hours[m], rel[m] * 1e6, s=2, color="0.75", rasterized=True)
        edges = np.arange(-6.0, 6.0001, 1.0 / 3.0)
        idx = np.digitize(hours[m], edges)
        bx, by, be = [], [], []
        for k in range(1, len(edges)):
            v = rel[m][idx == k] * 1e6
            if len(v) >= 4:
                bx.append(0.5 * (edges[k - 1] + edges[k])); by.append(v.mean()); be.append(v.std(ddof=1) / np.sqrt(len(v)))
        ax.errorbar(bx, by, yerr=be, fmt="o", ms=4, color="#1f3a5f", elinewidth=0.8)
        ax.axvspan(-0.5 * T14 * 24, 0.5 * T14 * 24, color="#f2d7d5", alpha=0.5, lw=0)
        ax.axhline(0.0, color="0.4", lw=0.8)
        ax.axhline(-expect_ppm, color="#b03a2e", lw=0.8, ls="--")
        ax.set_title(title)
        ax.set_xlabel("Hours from predicted mid-transit")
        ax.set_ylim(-9000, 6000)
    np.atleast_1d(axes)[0].set_ylabel("Relative flux (ppm), image photometry")
    fig.suptitle("TIC 116156680 at the published ephemeris; dashed: depth expected from sectors 2-105", fontsize=10)
    fig.tight_layout()
    fig.savefig(path, dpi=150)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", type=Path, default=Path("results/validation/new_sectors_check.json"))
    ap.add_argument("--plot", type=Path)
    args = ap.parse_args()
    start = time.time()
    print(f"code {code_fingerprint()}", flush=True)

    cuts, sectors = {}, {}
    for s in OLD + NEW:
        try:
            c = pixels.fetch_cutout(RA, DEC, s)
        except Exception as exc:  # noqa: BLE001 - report the failure, keep the other sectors
            sectors[s] = dict(error=repr(exc))
            print(f"sector {s}: FAILED {exc!r}", flush=True)
            continue
        if c is None:
            sectors[s] = dict(error="no data")
            continue
        cuts[s] = c
        sectors[s] = dict(camera=c["camera"], ccd=c["ccd"], n_frames=int(len(c["t"])),
                          btjd_first=float(c["t"].min()), btjd_last=float(c["t"].max()))
        print(f"sector {s}: {len(c['t'])} frames, camera {c['camera']} ccd {c['ccd']}", flush=True)
    old = [cuts[s] for s in OLD if s in cuts]
    new = [cuts[s] for s in NEW if s in cuts]

    # 1. Reproduction of the saved odd/even image photometry (same ephemeris, duration and sectors).
    oe = pixels.odd_even(depths(old, P_MAP, T0_MAP))
    reproduction = dict(saved=SAVED_ODD_EVEN, now={k: oe[k] for k in SAVED_ODD_EVEN} if oe else None)
    print("reproduction:", reproduction, flush=True)

    # 2. Expected depth: the original sectors at the published ephemeris.
    ev_old = depths(old, P, T0)
    d_old, e_old, n_old = combined(ev_old)
    ctrl_old = control_depths(old, P, T0)
    s_old = max(e_old, robust_std(ctrl_old)) if len(ctrl_old) else e_old

    # 3. The test: the new sectors at the published ephemeris.
    ev_new = depths(new, P, T0) if new else np.zeros((0, 4))
    d_new, e_new, n_new = combined(ev_new)
    ctrl_new = control_depths(new, P, T0) if new else np.array([])
    s_new = max(e_new, robust_std(ctrl_new)) if len(ctrl_new) else e_new
    snr_new = d_new / s_new if n_new else float("nan")
    shortfall = (d_old - d_new) / float(np.hypot(s_old, s_new)) if n_new else float("nan")
    if not n_new:
        verdict = "no data"
    elif snr_new >= 3.0 and abs(shortfall) <= 2.0:
        verdict = "seen"
    elif snr_new < 2.0 and shortfall > 3.0:
        verdict = "contradicted"
    else:
        verdict = "inconclusive"

    transits = [dict(sector=int(r[0]), epoch=int(r[1]), predicted_btjd=float(T0 + r[1] * P),
                     depth_ppm=float(r[2] * 1e6), err_ppm=float(r[3] * 1e6)) for r in ev_new]
    out = dict(
        tic=116156680, created_utc=datetime.now(timezone.utc).isoformat(timespec="seconds"), code=code_fingerprint(),
        ephemeris=dict(period=P, t0=T0, source="published Table 1 posterior medians, Zenodo 10.5281/zenodo.24662462"),
        duration_days=DUR, aperture_pix=1.8, sky_inner_pix=3.5, sectors=sectors, reproduction=reproduction,
        old=dict(sectors=OLD, n_transits=n_old, depth_ppm=d_old * 1e6, formal_err_ppm=e_old * 1e6,
                 control_scatter_ppm=robust_std(ctrl_old) * 1e6 if len(ctrl_old) else None, n_controls=int(len(ctrl_old)),
                 sigma_ppm=s_old * 1e6),
        new=dict(sectors=NEW, n_transits=n_new, transits=transits, depth_ppm=d_new * 1e6, formal_err_ppm=e_new * 1e6,
                 control_scatter_ppm=robust_std(ctrl_new) * 1e6 if len(ctrl_new) else None, n_controls=int(len(ctrl_new)),
                 sigma_ppm=s_new * 1e6, snr=snr_new,
                 controls_at_or_above=int((ctrl_new >= d_new).sum()) if len(ctrl_new) else None),
        shortfall_sigma=shortfall, verdict=verdict,
        rule="seen: new >= 3 sigma and within 2 sigma of old; contradicted: new < 2 sigma and > 3 sigma below old; else inconclusive",
        seconds=round(time.time() - start, 1))
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(out, indent=2) + "\n")
    print(json.dumps({k: out[k] for k in ("old", "new", "shortfall_sigma", "verdict")}, indent=2), flush=True)

    if args.plot:
        panels = []
        for title, group in (("Sectors 2, 29, 69, 96, 105 (in the report)", old), ("Sectors 106, 107 (new, unused)", new)):
            if group:
                t = np.concatenate([photometry(c)[0] for c in group])
                rel = np.concatenate([flatten(*photometry(c)) for c in group])
                panels.append((title, t, rel))
        plot(args.plot, panels, d_old * 1e6)
        print(f"figure: {args.plot}", flush=True)


if __name__ == "__main__":
    main()
