"""One-page vetting sheet per candidate: the plots a person needs to judge the signal."""
from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from .lightcurve import LightCurve, rebin
from .search import periodogram
from .vetting import _phase

INK, MUTED, DATA, ACCENT, ALT = "#1f2933", "#7b8794", "#9aa5b1", "#d64545", "#2f6fde"


def _binned(x, y, nbins, lo, hi):
    edges = np.linspace(lo, hi, nbins + 1)
    idx = np.digitize(x, edges) - 1
    ok = (idx >= 0) & (idx < nbins) & np.isfinite(y)
    cnt = np.bincount(idx[ok], minlength=nbins)
    s = np.bincount(idx[ok], weights=y[ok], minlength=nbins)
    s2 = np.bincount(idx[ok], weights=y[ok] ** 2, minlength=nbins)
    with np.errstate(invalid="ignore", divide="ignore"):
        mean = s / cnt
        err = np.sqrt(np.clip(s2 / cnt - mean**2, 0, None) / cnt)
    good = cnt >= 3
    return 0.5 * (edges[1:] + edges[:-1])[good], mean[good], err[good]


def _fold_panel(ax, hours, flux, half_width, dur_h, depth_ppm, color=INK, label=None, nbins=40, points=True):
    sel = np.abs(hours) < half_width
    if points:
        ax.plot(hours[sel], (flux[sel] - 1) * 1e6, ".", ms=1.5, color=DATA, alpha=0.5, rasterized=True)
    bx, by, be = _binned(hours[sel], (flux[sel] - 1) * 1e6, nbins, -half_width, half_width)
    ax.errorbar(bx, by, be, fmt="o", ms=3.2, lw=0.9, color=color, label=label, zorder=3)
    ax.axhline(0, color=MUTED, lw=0.6)
    lim = max(2.2 * abs(depth_ppm), 4 * np.nanmedian(be) if len(be) else 0)
    ax.set_ylim(-lim, 0.75 * lim)
    ax.set_xlim(-half_width, half_width)


def make_sheet(lc: LightCurve, cand: dict, star: dict, path: Path, notes: list[str] | None = None) -> None:
    P, t0, dur = cand["period"], cand["t0"], cand["duration"]
    depth_ppm = cand["depth_ppm"]
    hours = _phase(lc.t, P, t0) * 24.0
    dur_h = dur * 24.0
    half = max(3.5 * dur_h, 3.0)

    fig = plt.figure(figsize=(15, 9.2), dpi=105)
    gs = fig.add_gridspec(3, 4, height_ratios=[1.0, 1.25, 1.25], hspace=0.42, wspace=0.3,
                          left=0.055, right=0.985, top=0.9, bottom=0.07)
    title = f"TIC {cand['tic']}   P = {P:.5f} d   depth = {depth_ppm:.0f} ppm   duration = {dur_h:.2f} h   SNR = {cand['snr']:.1f}"
    fig.suptitle(title, x=0.055, ha="left", fontsize=14, fontweight="bold", color=INK)
    rp = cand.get("rp_rearth")

    def num(key, spec):
        v = star.get(key)
        try:
            return spec.format(float(v))
        except (TypeError, ValueError):
            return "?"

    sub = (f"Tmag {num('tmag', '{:.2f}')}   Teff {num('teff', '{:.0f}')} K   R* {num('rad', '{:.2f}')} Rsun   "
           f"planet radius {'%.1f R_Earth (%.2f R_Jup)' % (rp, cand['rp_rjup']) if rp else 'unknown (no stellar radius)'}   "
           f"{cand['n_transits']} transits in sectors {','.join(str(s) for s in lc.sectors)}")
    fig.text(0.055, 0.925, sub, fontsize=9.5, color=MUTED)

    # 1. Full time series with gaps between observing seasons removed
    ax = fig.add_subplot(gs[0, :3])
    order = np.argsort(lc.t)
    t = lc.t[order]
    gaps = np.r_[0.0, np.diff(t)]
    squeezed = np.cumsum(np.where(gaps > 2.0, 1.0, gaps))
    ax.plot(squeezed, (lc.f[order] - 1) * 1e6, ".", ms=1.2, color=DATA, rasterized=True)
    intr = np.abs(_phase(t, P, t0)) < 0.5 * dur
    ax.plot(squeezed[intr], (lc.f[order][intr] - 1) * 1e6, ".", ms=2.4, color=ACCENT, rasterized=True)
    for s in lc.sectors:
        m = lc.sector[order] == s
        ax.text(squeezed[m].mean(), 1.0, f"S{s}", transform=ax.get_xaxis_transform(), ha="center", va="bottom", fontsize=7, color=MUTED)
    lim = max(3.0 * abs(depth_ppm), 5 * float(np.median(lc.e)) * 1e6)
    ax.set_ylim(-lim, lim)
    ax.set_xlim(squeezed.min(), squeezed.max())
    ax.set_ylabel("flux (ppm)")
    ax.set_xlabel("observed days (gaps between seasons removed) — in-transit points in red")

    # 2. Periodogram
    ax = fig.add_subplot(gs[0, 3])
    tb, fb, eb = rebin(lc, 30.0)
    rho = 1.0
    try:
        rho = float(star["mass"]) / float(star["rad"]) ** 3
        rho = rho if np.isfinite(rho) and rho > 0 else 1.0
    except (TypeError, ValueError, KeyError, ZeroDivisionError):
        pass
    pmax = min(30.0, 0.5 * lc.obs_days)
    per, snr, dep, _, _ = periodogram(tb, fb, eb, rho, 0.5, pmax, min_dur=2 * float(np.median(np.diff(tb)[np.diff(tb) < 0.1])))
    # Envelope: plot the maximum in log-spaced period bins so narrow peaks stay visible.
    edges = np.geomspace(per.min(), per.max(), 1200)
    idx = np.digitize(per, edges)
    env = np.full(len(edges) + 1, np.nan)
    np.fmax.at(env, idx, np.where(dep > 0, snr, np.nan))
    ax.plot(np.r_[edges, edges[-1]], env, lw=0.7, color=INK)
    ax.axvline(P, color=ACCENT, lw=1.0, alpha=0.6)
    for h in (0.5, 2.0):
        if per.min() < P * h < per.max():
            ax.axvline(P * h, color=ACCENT, lw=0.7, ls=":", alpha=0.6)
    ax.set_xscale("log")
    ax.set_xlabel("trial period (d)")
    ax.set_ylabel("BLS signal-to-noise")
    ax.set_title("periodogram", fontsize=9.5, loc="left", color=INK)

    # 3. Folded transit
    ax = fig.add_subplot(gs[1, :2])
    _fold_panel(ax, hours, lc.f, half, dur_h, depth_ppm, nbins=50)
    ax.axvspan(-dur_h / 2, dur_h / 2, color=ACCENT, alpha=0.07)
    ax.set_title("all transits folded", fontsize=9.5, loc="left", color=INK)
    ax.set_xlabel("hours from mid-transit"); ax.set_ylabel("flux (ppm)")

    # 4. Odd vs even
    ax = fig.add_subplot(gs[1, 2])
    epoch = np.round((lc.t - t0) / P).astype(int)
    for parity, color, lab in ((1, ALT, "odd"), (0, ACCENT, "even")):
        m = epoch % 2 == parity
        _fold_panel(ax, hours[m], lc.f[m], half, dur_h, depth_ppm, color=color, label=lab, nbins=22, points=False)
    ax.legend(fontsize=8, frameon=False, loc="lower right")
    oe = cand.get("odd_even_sigma")
    ax.set_title(f"odd vs even ({oe:.1f} sigma apart)" if oe is not None else "odd vs even", fontsize=9.5, loc="left", color=INK)
    ax.set_xlabel("hours from mid-transit")

    # 5. Secondary eclipse window
    ax = fig.add_subplot(gs[1, 3])
    hours_sec = _phase(lc.t, P, t0 + 0.5 * P) * 24.0
    _fold_panel(ax, hours_sec, lc.f, half, dur_h, depth_ppm, nbins=26)
    ss = cand.get("sec_sigma")
    ax.set_title(f"phase 0.5 (best secondary {ss:.1f} sigma)" if ss is not None else "phase 0.5", fontsize=9.5, loc="left", color=INK)
    ax.set_xlabel("hours from phase 0.5")

    # 6. Whole orbit
    ax = fig.add_subplot(gs[2, :2])
    phase = ((lc.t - t0) / P + 0.25) % 1.0 - 0.25
    bx, by, be = _binned(phase, (lc.f - 1) * 1e6, 120, -0.25, 0.75)
    ax.errorbar(bx, by, be, fmt="o", ms=2.8, lw=0.8, color=INK)
    ax.axhline(0, color=MUTED, lw=0.6)
    lim = max(1.6 * abs(depth_ppm), 4 * np.nanmedian(be))
    ax.set_ylim(-lim, 0.6 * lim); ax.set_xlim(-0.25, 0.75)
    ax.set_title("full orbit (binned)", fontsize=9.5, loc="left", color=INK)
    ax.set_xlabel("orbital phase"); ax.set_ylabel("flux (ppm)")

    # 7. Apertures
    ax = fig.add_subplot(gs[2, 2])
    for flux, color, lab in ((lc.fs, ALT, "small"), (lc.f, INK, "default"), (lc.fl, ACCENT, "large")):
        ok = np.isfinite(flux)
        if ok.sum() > 50:
            _fold_panel(ax, hours[ok], flux[ok], half, dur_h, depth_ppm, color=color, label=lab, nbins=22, points=False)
    ax.legend(fontsize=8, frameon=False, loc="lower right")
    ar = cand.get("aperture_ratio")
    ax.set_title(f"3 apertures (large/small = {ar:.2f})" if ar is not None else "3 apertures", fontsize=9.5, loc="left", color=INK)
    ax.set_xlabel("hours from mid-transit")

    # 8. Summary text
    ax = fig.add_subplot(gs[2, 3]); ax.axis("off")

    def fmt(key, spec="{:.2f}"):
        v = cand.get(key)
        return spec.format(v) if v is not None else "n/a"

    lines = [
        f"disposition: {cand.get('disposition')}",
        f"T0 = BTJD {t0:.4f}",
        f"red-noise SNR {fmt('snr', '{:.1f}')}  (white {fmt('snr_white', '{:.1f}')})",
        f"duration / expected: {fmt('dur_ratio')}",
        f"largest single-event share: {fmt('max_event_frac')}",
        f"transits showing a dip: {fmt('frac_dips', '{:.0%}')}",
        f"centroid shift: {fmt('centroid_sigma', '{:.1f}')} sigma",
        f"sinusoid/box fit ratio: {fmt('sine_vs_box')}",
    ]
    for n in (cand.get("flags") or []) + (notes or []):
        lines.append("• " + n)
    ax.text(-0.12, 1.04, "\n".join(_wrap(lines, 43)), va="top", ha="left", fontsize=7.6, color=INK, family="monospace",
            linespacing=1.3, transform=ax.transAxes)

    for a in fig.axes:
        a.tick_params(labelsize=8, colors=INK)
        for sp in ("top", "right"):
            a.spines[sp].set_visible(False)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path)
    plt.close(fig)


def _wrap(lines: list[str], width: int) -> list[str]:
    import textwrap

    out: list[str] = []
    for ln in lines:
        out.extend(textwrap.wrap(ln, width=width, subsequent_indent="  ") or [""])
    return out[:30]
