"""Further checks of each surviving candidate on its QLP light curves.

    .venv/bin/python scripts/signal_checks.py results/sgc results/sgc_north

1. Rotation. Lomb-Scargle periodogram of the flux before detrending, sector by sector: is the
   candidate's period at the star's rotation period, at half of it or at twice it?
2. Aliases. The strength of the signal on a fine grid of periods around the adopted one, using
   all sectors with the epoch free: which other periods fit nearly as well (chi-square within 9)?
3. Secondary eclipse at any phase, not only half an orbit after the transit.
4. Where the transits fall in the spacecraft orbits: how many lie close to the start or the end
   of a stretch of data, where systematics are strongest.
5. The length of each sector's light curve.

Nothing is downloaded to disk. Writes results/validation/signal_checks.json.
"""
from __future__ import annotations

import json
import os
import sys
import warnings
from pathlib import Path

import numpy as np

warnings.filterwarnings("ignore")
sys.path.insert(0, str(Path(__file__).resolve().parent))

from astropy.timeseries import LombScargle  # noqa: E402
from out_of_sample import fold_stat  # noqa: E402

from newstars.lightcurve import prepare  # noqa: E402
from newstars.pipeline import load_raw  # noqa: E402

TAG = os.environ.get("NEWSTARS_TAG", "")


def rotation(raws: list[dict]) -> list[dict]:
    """Strongest periodicity of each sector's undetrended flux between 0.3 d and the length of an orbit."""
    out = []
    for raw in sorted(raws, key=lambda r: r["sector"]):
        ok = (raw["q"] == 0) & np.isfinite(raw["t"]) & np.isfinite(raw["fraw"])
        if ok.sum() < 300:
            continue
        t, f = raw["t"][ok], raw["fraw"][ok]
        order = np.argsort(t)
        t, f = t[order], f[order] / np.nanmedian(f)
        parts_t, parts_f = [], []
        for seg in np.split(np.arange(len(t)), np.flatnonzero(np.diff(t) > 0.5) + 1):      # each orbit: remove its own mean level
            if len(seg) < 100:
                continue
            ts, fs = t[seg], f[seg] - np.median(f[seg])
            keep = np.abs(fs) < 5 * 1.4826 * np.median(np.abs(fs - np.median(fs))) + 1e-12   # flares and deep eclipses
            nb = max(int((ts[-1] - ts[0]) / (30.0 / 1440.0)), 1)                             # 30-minute bins
            idx = np.minimum(((ts[keep] - ts[0]) / (ts[-1] - ts[0] + 1e-9) * nb).astype(int), nb - 1)
            cnt = np.bincount(idx, minlength=nb)
            good = cnt > 0
            parts_t.append(np.bincount(idx, ts[keep], nb)[good] / cnt[good]); parts_f.append(np.bincount(idx, fs[keep], nb)[good] / cnt[good])
        if not parts_t:
            continue
        tt, ff = np.concatenate(parts_t), np.concatenate(parts_f)
        longest = max(p[-1] - p[0] for p in parts_t)
        freq = np.linspace(1.0 / longest, 1.0 / 0.3, 4000)
        ls = LombScargle(tt, ff)
        power = ls.power(freq)
        k = int(np.argmax(power))
        amp = float(np.hypot(*ls.model_parameters(freq[k])[1:3]))
        out.append(dict(sector=int(raw["sector"]), period=float(1.0 / freq[k]), power=float(power[k]), semi_amplitude_ppm=1e6 * amp,
                        fap=float(ls.false_alarm_probability(power[k], minimum_frequency=freq[0], maximum_frequency=freq[-1])),
                        rms_ppm=float(1e6 * np.std(ff)), longest_stretch_days=float(longest)))
    return out


def aliases(lc, P0: float, dur: float) -> dict:
    """Signal strength against period within 1% of the adopted period, epoch free. Peaks within chi-square 9 of the best."""
    resid, wt = 1.0 - lc.f, 1.0 / lc.e ** 2
    base = float(lc.t.max() - lc.t.min())
    step = 0.2 * dur * P0 / base
    grid = np.arange(P0 * 0.99, P0 * 1.01, step)
    t_mid = 0.5 * (lc.t.min() + lc.t.max())
    s = np.array([fold_stat(lc.t, resid, wt, t_mid, P, dur)[0].max() for P in grid])
    best = float(s.max())
    peaks = []
    for i in range(1, len(s) - 1):
        if s[i] >= s[i - 1] and s[i] > s[i + 1] and s[i] ** 2 >= best ** 2 - 9.0:
            if peaks and grid[i] - peaks[-1]["period"] < 6 * step:           # the same peak
                if s[i] > peaks[-1]["strength"]:
                    peaks[-1] = dict(period=float(grid[i]), strength=float(s[i]), delta_chi2=float(best ** 2 - s[i] ** 2))
                continue
            peaks.append(dict(period=float(grid[i]), strength=float(s[i]), delta_chi2=float(best ** 2 - s[i] ** 2)))
    keep = slice(None, None, max(len(grid) // 3000, 1))
    return dict(best_period=float(grid[int(np.argmax(s))]), best_strength=best, step=float(step), n_periods=int(len(grid)), baseline_days=base,
                peaks=sorted(peaks, key=lambda p: p["delta_chi2"]), curve_period=[round(float(x), 7) for x in grid[keep]],
                curve_strength=[round(float(x), 3) for x in s[keep]])


def secondary_scan(lc, period: float, t0: float, dur: float) -> dict:
    """The strongest dip at any phase away from the transit, on the light curve folded on the fitted ephemeris."""
    resid, wt = 1.0 - lc.f, 1.0 / lc.e ** 2
    s, nb = fold_stat(lc.t, resid, wt, t0, period, dur)
    phase = (np.arange(nb) + 0.5) / nb - 0.5                                  # the transit is at phase 0
    away = np.abs(phase) > 2.0 * dur / period
    sigma = float(1.4826 * np.median(np.abs(s[away] - np.median(s[away]))))
    k = int(np.argmax(np.where(away, s, -np.inf)))

    def depth(ph):
        x = ((lc.t - t0) / period - ph + 0.5) % 1.0 - 0.5
        inside = np.abs(x) < 0.5 * dur / period
        ww = wt[inside]
        return (float(1e6 * (ww * resid[inside]).sum() / ww.sum()), float(1e6 / np.sqrt(ww.sum()))) if inside.sum() > 3 else (float("nan"), float("nan"))

    return dict(transit_strength=float(s[nb // 2 - 1:nb // 2 + 2].max()), strongest_phase=float(phase[k]), strongest_strength=float(s[k]),
                strongest_depth_ppm=depth(phase[k]), scatter_of_strength=sigma, n_phases=int(away.sum()),
                n_independent=int(away.sum() * (period / nb) / dur), half_orbit_depth_ppm=depth(0.5))


def orbit_edges(lc, period: float, t0: float, dur: float) -> dict:
    """How far each transit is from the nearest end of its stretch of data, compared with the data as a whole."""
    n = np.round((lc.t - t0) / period).astype(int)
    inside = np.abs(lc.t - t0 - n * period) < 0.5 * dur
    events = []
    for k in sorted(set(n[inside])):
        m = inside & (n == k)
        if m.sum() >= 3:
            events.append(dict(epoch=int(k), time=float(t0 + k * period), sector=int(lc.sector[m][0]), days_from_edge=float(np.median(lc.edge[m])), n_points=int(m.sum())))
    return dict(n_transits=len(events), within_1d=sum(e["days_from_edge"] < 1.0 for e in events), within_2d=sum(e["days_from_edge"] < 2.0 for e in events),
                data_fraction_within_1d=float((lc.edge < 1.0).mean()), data_fraction_within_2d=float((lc.edge < 2.0).mean()), events=events)


def one(c: dict, r: dict) -> dict:
    fp, best = r["fit_prior"], r["fit_prior"]["best"]
    P, T0, dur = best["period"], best["t0"], fp["t14_hours"]["median"] / 24.0
    raws, _ = load_raw(c["tic"], c["sectors"])
    lc = prepare(raws)
    rot = rotation(raws)
    lengths = []
    for raw in sorted(raws, key=lambda x: x["sector"]):
        ok = (raw["q"] == 0) & np.isfinite(raw["t"]) & np.isfinite(raw["f"])
        if ok.sum():
            lengths.append(dict(sector=int(raw["sector"]), days=float(raw["t"][ok].max() - raw["t"][ok].min()), cadence_s=float(86400 * np.median(np.diff(np.sort(raw["t"][ok]))))))
    return dict(tic=c["tic"], period=P, t0=T0, duration_hours=24 * dur, rotation=rot, aliases=aliases(lc, P, dur), secondary=secondary_scan(lc, P, T0, dur),
                edges=orbit_edges(lc, P, T0, dur), sectors=lengths)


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
                rot = "; ".join(f"S{x['sector']} {x['period']:.2f} d ({x['semi_amplitude_ppm']:.0f} ppm, power {x['power']:.2f})" for x in res["rotation"])
                al, sec, ed = res["aliases"], res["secondary"], res["edges"]
                print(f"TIC {c['tic']}  P = {res['period']:.5f} d", flush=True)
                print(f"   rotation: {rot}")
                print(f"   aliases within chi2 9: {len(al['peaks'])} peaks: " + ", ".join(f"{p['period']:.5f} ({p['delta_chi2']:.1f})" for p in al["peaks"][:12]))
                print(f"   strongest other dip: phase {sec['strongest_phase']:.3f}, {sec['strongest_depth_ppm'][0]:.0f} +/- {sec['strongest_depth_ppm'][1]:.0f} ppm, "
                      f"strength {sec['strongest_strength']:.1f} (transit {sec['transit_strength']:.1f}; scatter over phase {sec['scatter_of_strength']:.2f}; {sec['n_independent']} independent phases)")
                print(f"   transits within 1 d of an edge of the data: {ed['within_1d']} of {ed['n_transits']} (data: {100 * ed['data_fraction_within_1d']:.0f}%); "
                      f"within 2 d: {ed['within_2d']} (data: {100 * ed['data_fraction_within_2d']:.0f}%)")
                print("   sector lengths (d): " + ", ".join(f"S{x['sector']} {x['days']:.1f}" for x in res["sectors"]), flush=True)
    Path(f"results/validation/signal_checks{TAG}.json").write_text(json.dumps(results))
