"""Out-of-sample test of each surviving candidate: is the signal in the early sectors, at the ephemeris the late sectors predict?

    .venv/bin/python scripts/out_of_sample.py results/sgc results/sgc_north

    .venv/bin/python scripts/out_of_sample.py --search results/sgc results/sgc_north      # with the search's period and duration
    .venv/bin/python scripts/out_of_sample.py --inverted results/null/search_inverted.jsonl # the false alarms of the null test

For each survivor the light curve is split into late sectors (80 and later, that is from
late 2024 on) and early ones (up to sector 70, 2018-2023 for the stars of this survey). The
period and epoch are fitted to the late sectors alone. Every period the late data allow
(within 3 sigma, including aliases) is then tried on the early sectors, with the epoch held at
the late-sector value, and the strongest dip found at the predicted phase is recorded.

Its significance is not computed from a noise model. The same scan is repeated at phases away
from the prediction and in period windows shifted away from the allowed one; the fraction of
those control scans that give a dip at least as strong is the false-alarm probability. The
controls use the same data, the same number of trial periods and the same statistic, so red
noise and the number of trials are accounted for.

The light curves are detrended without knowledge of the ephemeris (running median, as in the
search). Writes results/validation/out_of_sample.json.
"""
from __future__ import annotations

import json
import os
import sys
import warnings
from pathlib import Path

import numpy as np

warnings.filterwarnings("ignore")

from newstars.lightcurve import prepare  # noqa: E402
from newstars.pipeline import load_raw  # noqa: E402

TAG = os.environ.get("NEWSTARS_TAG", "")     # appended to the names of the output files, so a run on other candidates does not overwrite the first
LATE_FROM = 80            # sectors from here on are "late". Was 90 until 27 Nov 2026: the same split for fields A and B, which have no
                          # sectors between 71 and 91; moved before any result of field C, whose season of sectors 87-98 it would have cut in two
BIN = 0.1                 # phase bins, in units of the transit duration
WINDOW = 1.5              # width of the window searched around the predicted phase, in durations


def fold_stat(t, r, w, t_ref, period, dur):
    """Matched-filter strength of a box dip of length `dur` at every phase. Returns an array over phase bins; index 0 is phase -0.5."""
    nb = max(int(np.ceil(period / (BIN * dur))), 30)
    idx = np.floor((((t - t_ref) / period + 0.5) % 1.0) * nb).astype(int) % nb
    num, den = np.bincount(idx, w * r, nb), np.bincount(idx, w, nb)
    m = max(int(round(dur / (period / nb))), 1)
    k = np.ones(m)
    num_r = np.convolve(np.concatenate([num, num[:m - 1]]), k, "valid")
    den_r = np.convolve(np.concatenate([den, den[:m - 1]]), k, "valid")
    s = np.where(den_r > 0, num_r / np.sqrt(np.maximum(den_r, 1e-30)), 0.0)
    return np.roll(s, m // 2), nb       # s[i] is now centred on phase bin i


def window_maxima(s, nb, dur, period):
    """Maximum of `s` in the window centred on the predicted phase (0) and in disjoint control windows over the rest of the orbit."""
    half = max(int(round(0.5 * WINDOW * dur / (period / nb))), 1)
    centre = nb // 2
    obs = s[centre - half:centre + half + 1].max()
    ctrl = []
    step = 2 * half + 1
    for c in range(half, nb - half, step):
        if abs(c - centre) < 2 * step or abs(((c - centre) % nb) - nb // 2) < step:      # skip the prediction and phase 0.5
            continue
        ctrl.append(s[c - half:c + half + 1].max())
    return obs, np.array(ctrl)


def one(c: dict, r: dict) -> dict:
    fp = r["fit_prior"]
    return test(c, fp["period"]["median"], fp["t14_hours"]["median"] / 24.0)


def test(c: dict, P0: float, dur: float, invert: bool = False, inject: dict | None = None) -> dict:
    """The test for one signal. With `invert`, the light curve is flipped first, as in the null test of the search.
    With `inject` (rp_rearth, period, t0, b), that artificial transit is planted first, as in `newstars inject`."""
    raws, _ = load_raw(c["tic"], c["sectors"])
    if inject:
        from newstars.pipeline import inject as plant

        plant(raws, c, inject)
    if invert:
        for raw in raws:
            for key in ("f", "fs", "fl", "fraw"):
                raw[key] = 2.0 * np.nanmedian(raw[key]) - raw[key]
    lc = prepare(raws)
    late, early = lc.sector >= LATE_FROM, lc.sector < LATE_FROM
    out = dict(tic=c["tic"], period=P0, late_sectors=sorted(set(int(x) for x in lc.sector[late])), early_sectors=sorted(set(int(x) for x in lc.sector[early])))
    if early.sum() < 300 or late.sum() < 300:
        return {**out, "tested": False, "why": "no early sectors" if early.sum() < 300 else "no late sectors"}
    resid, wt = 1.0 - lc.f, 1.0 / lc.e ** 2
    tl, te = lc.t[late], lc.t[early]

    # 1. Ephemeris from the late sectors alone: best period within 1.5% of the search period, epoch at the middle of the late data.
    t_mid = 0.5 * (tl.min() + tl.max())
    span = max(tl.max() - tl.min(), 20.0)
    grid = np.arange(P0 * 0.985, P0 * 1.015, 0.25 * dur * P0 / span)
    best = (-np.inf, None, None)
    for P in grid:
        s, nb = fold_stat(tl, resid[late], wt[late], t_mid, P, dur)
        i = int(np.argmax(s))
        if s[i] > best[0]:
            best = (float(s[i]), float(P), float(t_mid + ((i + 0.5) / nb - 0.5) * P))
    s_late, P_late, t_ref = best
    # Periods the late data allow at 3 sigma, with the epoch free by half a duration.
    allowed = []
    for P in grid:
        s, nb = fold_stat(tl, resid[late], wt[late], t_ref, P, dur)
        obs, _ = window_maxima(s, nb, dur, P)
        if obs ** 2 >= s_late ** 2 - 9.0:
            allowed.append(P)
    allowed = np.array(allowed)
    step_late = grid[1] - grid[0]

    # 2. The early sectors, at every allowed period, on a grid fine enough for the gap between the two halves.
    gap = t_ref - te.min()
    fine_step = 0.25 * dur * P0 / gap

    def scan(periods):
        """Strongest dip at the predicted phase over these periods, and the strongest in each control window."""
        obs, ctrl = -np.inf, None
        for P in periods:
            s, nb = fold_stat(te, resid[early], wt[early], t_ref, P, dur)
            o, cw = window_maxima(s, nb, dur, P)
            obs = max(obs, o)
            n = len(cw) if ctrl is None else min(len(ctrl), len(cw))
            ctrl = cw[:n] if ctrl is None else np.maximum(ctrl[:n], cw[:n])
        return float(obs), ctrl

    fine = np.unique(np.concatenate([np.arange(P - 0.5 * step_late, P + 0.5 * step_late, fine_step) for P in allowed]))
    s_early, ctrl = scan(fine)
    null = list(ctrl)
    # More controls: the same scan in period windows shifted away from the allowed one.
    width = max(fine.max() - fine.min(), fine_step)
    for j in range(1, 31):
        for sign in (-1, 1):
            shift = sign * j * 1.7 * (width + 3 * step_late)
            if abs(shift) > 0.08 * P0:
                continue
            o, cw = scan(fine + shift)
            null += [o] + list(cw)
    null = np.array(null)
    p = float((1 + (null >= s_early).sum()) / (1 + len(null)))
    # p cannot be smaller than 1/(1 + number of controls), which differs from star to star. The excess below does not have
    # that floor: the strength in units of the scatter of the controls. It is not a significance either; it is calibrated
    # on the false alarms of the inverted search, which are put through this same function.
    med = float(np.median(null))
    mad = float(1.4826 * np.median(np.abs(null - med)))
    excess = float((s_early - med) / mad) if mad > 0 else float("nan")
    # The same with the upper tail of the controls as the scale: how far the dip lies beyond the median, in units of the
    # distance from the median to the 99th percentile. The controls are maxima over many periods, so their upper tail is
    # wider than their core, and the tail is what a false alarm has to beat. Needs at least 100 controls.
    q99 = float(np.percentile(null, 99))
    tail = float((s_early - med) / (q99 - med)) if len(null) >= 100 and q99 > med else float("nan")

    # Depth in each half at the best early-compatible ephemeris, for comparison.
    best_P = max(fine, key=lambda P: window_maxima(*fold_stat(te, resid[early], wt[early], t_ref, P, dur), dur, P)[0])
    s_best, nb_best = fold_stat(te, resid[early], wt[early], t_ref, best_P, dur)
    half_best = max(int(round(0.5 * WINDOW * dur / (best_P / nb_best))), 1)
    k_best = int(np.argmax(s_best[nb_best // 2 - half_best:nb_best // 2 + half_best + 1])) - half_best
    offset_hours = float(24.0 * k_best * best_P / nb_best)          # where in the window the early dip is, relative to the prediction

    def depth(mask, shift=0.0):
        ph = ((lc.t[mask] - t_ref - shift + 0.5 * best_P) % best_P) - 0.5 * best_P
        inside = np.abs(ph) < 0.5 * dur
        ww = wt[mask][inside]
        return (float(1e6 * (ww * resid[mask][inside]).sum() / ww.sum()), float(1e6 / np.sqrt(ww.sum()))) if inside.sum() > 3 else (float("nan"), float("nan"))

    return {**out, "tested": True, "t_ref": float(t_ref), "duration": float(dur), "late_period": P_late, "late_strength": s_late, "n_allowed_periods": int(len(fine)), "allowed_period_range": [float(fine.min()), float(fine.max())],
            "early_strength": s_early, "n_controls": int(len(null)), "control_median": float(np.median(null)), "control_p99": float(np.percentile(null, 99)),
            "control_max": float(null.max()), "false_alarm_probability": p, "best_period": float(best_P),
            "control_sigma": mad, "excess": excess, "tail_excess": tail, "early_offset_hours": offset_hours,
            "early_depth_ppm": depth(early), "early_depth_at_dip_ppm": depth(early, offset_hours / 24.0), "late_depth_ppm": depth(late), "controls": [round(float(x), 2) for x in np.sort(null)]}


def injected_one(c: dict) -> dict:
    """The test for one recovered injection, with the period and duration that the search found for it."""
    inj = dict(rp_rearth=c["inj_rp_rearth"], period=c["inj_period"], t0=c["inj_t0"], b=c["inj_b"])
    keep = {k: c.get(k) for k in ("n_transits", "snr", "depth_ppm", "tmag", "inj_id", "inj_rp_rearth", "inj_period", "injected_depth_ppm", "n_sectors")}
    try:
        res = test(c, c["period"], c["duration"], inject=inj)
        res.pop("controls", None)                                   # not needed here, and large
        return {**res, **keep}
    except Exception as exc:  # noqa: BLE001
        return dict(tic=c["tic"], tested=False, why=repr(exc)[:100], **keep)


def describe(res: dict) -> str:
    if not res["tested"]:
        return f"TIC {res['tic']}: not tested ({res['why']})"
    return (f"TIC {res['tic']}: P {res['period']:.4f} d | early sectors {res['early_sectors']}, late {res['late_sectors']} | {res['n_allowed_periods']} periods tried | "
            f"early strength {res['early_strength']:.1f} vs controls: 99% {res['control_p99']:.1f}, max {res['control_max']:.1f} of {res['n_controls']} | "
            f"false-alarm probability {res['false_alarm_probability']:.4f}")


if __name__ == "__main__":
    if len(sys.argv) > 2 and sys.argv[1] == "--inverted":
        # False alarms from the null test (`newstars search --invert`): the same test on the flipped light curves.
        results = []
        for line in Path(sys.argv[2]).read_text().splitlines():
            c = json.loads(line)
            if c.get("disposition") != "PC" or c["n_transits"] < int(sys.argv[3] if len(sys.argv) > 3 else 0):
                continue
            try:
                res = {**test(c, c["period"], c["duration"], invert=True), "n_transits": c["n_transits"], "snr": c["snr"], "depth_ppm": c["depth_ppm"]}
            except Exception as exc:  # noqa: BLE001
                res = dict(tic=c["tic"], tested=False, why=repr(exc)[:100])
            results.append(res)
            print(describe(res) + (f" | {res.get('n_transits')} transits, S/N {res.get('snr'):.1f}, excess {res['excess']:.2f}" if res.get("tested") else ""), flush=True)
        Path(f"results/validation/out_of_sample_inverted{TAG}.json").write_text(json.dumps(results))
        sys.exit()
    if len(sys.argv) > 2 and sys.argv[1] == "--injected":
        # Artificial transits that the search recovered as planet candidates (`newstars inject`): the same test on the light
        # curves with the transit planted again. This gives the values of Q that real transits of known depth reach.
        from concurrent.futures import ProcessPoolExecutor

        files = [a for a in sys.argv[2:] if not a.isdigit()]
        workers = next((int(a) for a in sys.argv[2:] if a.isdigit()), 4)
        jobs = []
        for f in files:
            for line in Path(f).read_text().splitlines():
                c = json.loads(line)
                if c.get("disposition") == "PC" and c.get("inj_period") and abs(c["period"] / c["inj_period"] - 1.0) < 0.01:
                    jobs.append(c)
        print(f"{len(jobs)} recovered injections to test with {workers} at a time", flush=True)
        results = []
        with ProcessPoolExecutor(workers) as pool:
            for res in pool.map(injected_one, jobs, chunksize=4):
                results.append(res)
                if len(results) % 50 == 0:
                    print(f"{len(results)} done", flush=True)
                    Path(f"results/validation/out_of_sample_injected{TAG}.json").write_text(json.dumps(results))
        Path(f"results/validation/out_of_sample_injected{TAG}.json").write_text(json.dumps(results))
        ok = [r for r in results if r.get("tested")]
        print(f"{len(results)} injections, {len(ok)} with early and late sectors", flush=True)
        sys.exit()

    if len(sys.argv) > 1 and sys.argv[1] == "--search":
        # The survivors with the period and duration of the search, not of the fit: the same inputs as for the false alarms above,
        # so that the two can be compared.
        results = []
        for run in sys.argv[2:] or ["results/sgc", "results/sgc_north"]:
            for c in json.loads((Path(run) / "candidates.json").read_text()):
                if c.get("status") == "new" and (c.get("stress") or {}).get("verdict") == "SURVIVES":
                    try:
                        res = {**test(c, c["period"], c.get("duration") or c["dur_hours"] / 24.0), "n_transits": c["n_transits"], "snr": c["snr"]}
                    except Exception as exc:  # noqa: BLE001
                        res = dict(tic=c["tic"], tested=False, why=repr(exc)[:100])
                    results.append(res)
                    print(describe(res) + (f" | excess {res['excess']:.2f}" if res.get("tested") else ""), flush=True)
        Path(f"results/validation/out_of_sample_search{TAG}.json").write_text(json.dumps(results))
        sys.exit()
    if len(sys.argv) > 1 and sys.argv[1] == "--robust":
        # How much does the answer depend on the transit duration adopted? The same test with the duration changed by up to 10%.
        results = []
        for run in sys.argv[2:] or ["results/sgc", "results/sgc_north"]:
            for c in json.loads((Path(run) / "candidates.json").read_text()):
                if c.get("status") == "new" and (c.get("stress") or {}).get("verdict") == "SURVIVES":
                    fp = json.loads((Path(run) / "stress" / f"TIC{c['tic']}.json").read_text())["fit_prior"]
                    for factor in (0.90, 0.95, 1.00, 1.05, 1.10):
                        res = test(c, fp["period"]["median"], factor * fp["t14_hours"]["median"] / 24.0)
                        if not res["tested"]:
                            break
                        results.append(dict(tic=c["tic"], factor=factor, early_strength=res["early_strength"], control_max=res["control_max"], n_controls=res["n_controls"],
                                            false_alarm_probability=res["false_alarm_probability"], above_all=bool(res["early_strength"] > res["control_max"]),
                                            excess=res["excess"], tail_excess=res["tail_excess"]))
                        print(f"TIC {c['tic']} duration x {factor:.2f}: strength {res['early_strength']:.2f}, control max {res['control_max']:.2f} of {res['n_controls']}, "
                              f"false-alarm probability {res['false_alarm_probability']:.4f}", flush=True)
        Path(f"results/validation/out_of_sample_robust{TAG}.json").write_text(json.dumps(results, indent=1))
        sys.exit()
    results = []
    for run in sys.argv[1:] or ["results/sgc", "results/sgc_north"]:
        for c in json.loads((Path(run) / "candidates.json").read_text()):
            if c.get("status") == "new" and (c.get("stress") or {}).get("verdict") == "SURVIVES":
                r = json.loads((Path(run) / "stress" / f"TIC{c['tic']}.json").read_text())
                res = one(c, r)
                results.append(res)
                if res["tested"]:
                    print(f"TIC {res['tic']}: early sectors {res['early_sectors']}, late {res['late_sectors']} | late-only period {res['late_period']:.5f} (search {res['period']:.5f}) | "
                          f"{res['n_allowed_periods']} periods tried | early strength {res['early_strength']:.1f} vs controls: median {res['control_median']:.1f}, "
                          f"99% {res['control_p99']:.1f}, max {res['control_max']:.1f} of {res['n_controls']} | false-alarm probability {res['false_alarm_probability']:.4f} | "
                          f"depth early {res['early_depth_ppm'][0]:.0f} +/- {res['early_depth_ppm'][1]:.0f}, late {res['late_depth_ppm'][0]:.0f} +/- {res['late_depth_ppm'][1]:.0f} ppm", flush=True)
                else:
                    print(f"TIC {res['tic']}: not tested ({res['why']})", flush=True)
    Path(f"results/validation/out_of_sample{TAG}.json").write_text(json.dumps(results))
