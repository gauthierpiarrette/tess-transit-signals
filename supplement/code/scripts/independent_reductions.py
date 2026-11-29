"""Is each surviving candidate's dip present in light curves reduced by other pipelines?

    .venv/bin/python scripts/independent_reductions.py results/sgc results/sgc_north

For every survivor, fetches the SPOC light curves at MAST that exist for the star (2-minute
target light curves and TESS-SPOC full-frame-image light curves; PDCSAP flux), detrends them
with a one-day running median, and measures the depth at the candidate's ephemeris, which is
held fixed. The same measurement at 200 control phases gives the scatter that depth has when
nothing is there. The QLP light curve of the same sectors is measured in exactly the same way,
so that the two depths can be compared. Nothing is written to disk except
results/validation/independent_reductions.json.

    .venv/bin/python scripts/independent_reductions.py --inverted results/null/search_inverted.jsonl

does the same for the false alarms of the inverted search, with every light curve flipped about
its median: how often is a false alarm of the QLP light curves also "recovered" in the SPOC ones?
"""
from __future__ import annotations

import io
import json
import os
import sys
import warnings
from pathlib import Path

import numpy as np
import requests
from astropy.io import fits
from scipy.ndimage import median_filter

warnings.filterwarnings("ignore")

from newstars.lightcurve import prepare  # noqa: E402
from newstars.pipeline import load_raw  # noqa: E402

TAG = os.environ.get("NEWSTARS_TAG", "")     # appended to the names of the output files, so a run on other candidates does not overwrite the first
MAST = "https://mast.stsci.edu/api/v0"
UA = {"User-Agent": "newstars-transit-search/0.1"}


def mast(service: str, params: dict) -> list[dict]:
    req = {"service": service, "format": "json", "pagesize": 2000, "page": 1, "params": params}
    return requests.post(f"{MAST}/invoke", data={"request": json.dumps(req)}, headers=UA, timeout=180).json().get("data", [])


def light_curves(tic: int) -> list[dict]:
    """SPOC 2-minute and TESS-SPOC FFI light-curve files for a star: provenance, sector, URI."""
    out = []
    obs = mast("Mast.Caom.Filtered", {"columns": "obsid,obs_id,obs_collection,provenance_name,sequence_number,t_exptime",
                                      "filters": [{"paramName": "target_name", "values": [str(tic)]},
                                                  {"paramName": "provenance_name", "values": ["SPOC", "TESS-SPOC"]}]})
    for o in obs:
        for p in mast("Mast.Caom.Products", {"obsid": o["obsid"]}):
            name = str(p.get("productFilename", ""))
            if name.endswith("_lc.fits"):
                out.append(dict(source=f"{o['provenance_name']} ({float(o['t_exptime']):.0f} s)", sector=int(o["sequence_number"]), uri=p["dataURI"]))
    # One file per sector: where a sector has both a 2-minute and a full-frame light curve they come from the
    # same pixels, so only the 2-minute one is kept.
    best: dict[int, dict] = {}
    for x in sorted(out, key=lambda x: (x["sector"], not x["source"].startswith("SPOC"))):
        best.setdefault(x["sector"], x)
    return [best[k] for k in sorted(best)]


def depth_at(t, f, period, t0, dur, n_control=200, seed=1):
    """Mean depth inside the predicted transits, and the rms of the same measurement at control phases."""
    def measure(shift):
        ph = ((t - t0 - shift + 0.5 * period) % period) - 0.5 * period
        inside = np.abs(ph) < 0.5 * dur
        return (1.0 - f[inside].mean(), int(inside.sum())) if inside.sum() >= 5 else (np.nan, 0)

    d, n = measure(0.0)
    rng = np.random.default_rng(seed)
    ctrl = np.array([measure(s)[0] for s in rng.uniform(1.5 * dur, period - 1.5 * dur, n_control)])
    return d, float(np.nanstd(ctrl)), n


def one(c: dict, r: dict) -> list[dict]:
    best, dur = r["fit_prior"]["best"], r["fit_prior"]["t14_hours"]["median"] / 24.0
    return measure_all(c, best["period"], best["t0"], dur)


def measure_all(c: dict, period: float, t0: float, dur: float, invert: bool = False, offsets: dict | None = None) -> list[dict]:
    """Depth at a fixed ephemeris in every SPOC light curve of the star, and in the QLP light curves of the same sectors.

    With `offsets` (sector -> days, from scripts/shifted.py) the time stamps of the SPOC light curves are moved like those of
    the QLP light curves in the time-shifted null test, and sectors without an offset are left out."""
    best = dict(period=period, t0=t0)
    rows = []
    for lc in light_curves(c["tic"]):
        if offsets is not None and lc["sector"] not in offsets:
            continue
        try:
            content = requests.get(f"{MAST}.1/Download/file", params={"uri": lc["uri"]}, headers=UA, timeout=180).content
            with fits.open(io.BytesIO(content), memmap=False) as h:
                d = h[1].data
                t, f, q = np.array(d["TIME"], float), np.array(d["PDCSAP_FLUX"], float), np.array(d["QUALITY"])
            ok = np.isfinite(t) & np.isfinite(f) & (q == 0)
            t, f = t[ok], f[ok] / np.nanmedian(f[ok])
            if offsets is not None:
                t = t + offsets[lc["sector"]]
            if invert:
                f = 2.0 - f
            cad = float(np.median(np.diff(t)))
            trend = np.ones_like(f)
            for seg in np.split(np.arange(len(t)), np.flatnonzero(np.diff(t) > 0.5) + 1):       # each orbit separately
                if len(seg) > 10:
                    trend[seg] = median_filter(f[seg], size=int(round(1.0 / cad)) | 1, mode="nearest")
            keep = np.ones(len(t), bool)
            for seg in np.split(np.arange(len(t)), np.flatnonzero(np.diff(t) > 0.5) + 1):       # the filter is unreliable at the ends
                keep[seg[(t[seg] - t[seg[0]] < 0.5) | (t[seg[-1]] - t[seg] < 0.5)]] = False
            depth, err, n = depth_at(t[keep], (f / trend)[keep], best["period"], best["t0"], dur)
            rows.append(dict(tic=c["tic"], source=lc["source"], sector=lc["sector"], depth_ppm=1e6 * depth, err_ppm=1e6 * err, n_points=n))
        except Exception as exc:  # noqa: BLE001
            rows.append(dict(tic=c["tic"], source=lc["source"], sector=lc["sector"], error=repr(exc)[:120]))
    # The QLP light curve, detrended in the same way (one-day running median, half a day dropped at each end of an orbit) and
    # measured with the same function, sector by sector.
    try:
        raws, _ = load_raw(c["tic"], c["sectors"])
        if invert:
            for raw in raws:
                for key in ("f", "fs", "fl", "fraw"):
                    raw[key] = 2.0 * np.nanmedian(raw[key]) - raw[key]
        q = prepare(raws)
        for sec in q.sectors:
            mask = q.sector == sec
            if mask.sum() < 50:
                continue
            depth, err, n = depth_at(q.t[mask], q.f[mask], best["period"], best["t0"], dur)
            rows.append(dict(tic=c["tic"], source="QLP", sector=int(sec), depth_ppm=1e6 * depth, err_ppm=1e6 * err, n_points=n))
    except Exception as exc:  # noqa: BLE001
        rows.append(dict(tic=c["tic"], source="QLP", sector=-1, error=repr(exc)[:120]))
    return rows


def combined(rows: list[dict], spoc: bool) -> tuple[float, float]:
    """Weighted mean depth of the SPOC light curves, or of the QLP light curves of the same sectors."""
    ok = [x for x in rows if x.get("depth_ppm") is not None and np.isfinite(x["depth_ppm"]) and x.get("err_ppm", 0) > 0]
    sectors = {x["sector"] for x in ok if x["source"] != "QLP"}
    good = [x for x in ok if (x["source"] != "QLP") == spoc and x["sector"] in sectors]
    if not good:
        return float("nan"), float("nan")
    w, dd = np.array([1 / x["err_ppm"] ** 2 for x in good]), np.array([x["depth_ppm"] for x in good])
    return float((w * dd).sum() / w.sum()), float(1 / np.sqrt(w.sum()))


def inverted_one(c: dict) -> list[dict]:
    """One false alarm of the inverted search: the same measurement on flipped light curves."""
    try:
        rows = measure_all(c, c["period"], c["t0"], c["duration"], invert=True)
    except Exception as exc:  # noqa: BLE001
        rows = [dict(tic=c["tic"], source="none", sector=-1, error=repr(exc)[:120])]
    for x in rows:
        x.update(n_transits=c["n_transits"], snr=c["snr"])
    return rows


if __name__ == "__main__":
    if len(sys.argv) > 2 and sys.argv[1] == "--inverted":
        # An optional last argument is the number of stars measured at a time (the measurements do not depend on it).
        from concurrent.futures import ProcessPoolExecutor

        workers = int(sys.argv[3]) if len(sys.argv) > 3 else 1
        cands = [c for c in (json.loads(line) for line in Path(sys.argv[2]).read_text().splitlines()) if c.get("disposition") == "PC"]
        results = []
        with ProcessPoolExecutor(max_workers=workers) as pool:
            for c, rows in zip(cands, pool.map(inverted_one, cands)):
                results += rows
                (ds, es), (dq, eq) = combined(rows, True), combined(rows, False)
                print(f"TIC {c['tic']} ({c['n_transits']} events, S/N {c['snr']:.1f}): " + (f"SPOC {ds:.0f} +/- {es:.0f} ppm ({ds / es:.1f} sigma), QLP same sectors {dq:.0f} +/- {eq:.0f}" if np.isfinite(ds) else "no SPOC light curve"), flush=True)
        Path(f"results/validation/independent_reductions_inverted{TAG}.json").write_text(json.dumps(results))
        sys.exit()
    results = []
    for run in sys.argv[1:] or ["results/sgc", "results/sgc_north"]:
        for c in json.loads((Path(run) / "candidates.json").read_text()):
            if c.get("status") == "new" and (c.get("stress") or {}).get("verdict") == "SURVIVES":
                r = json.loads((Path(run) / "stress" / f"TIC{c['tic']}.json").read_text())
                rows = one(c, r)
                results += rows
                good = [x for x in rows if "depth_ppm" in x and np.isfinite(x["depth_ppm"]) and x["err_ppm"] > 0 and x["source"] != "QLP"]
                line = "; ".join(f"S{x['sector']} {x['source']}: {x['depth_ppm']:.0f} +/- {x['err_ppm']:.0f}" for x in good) or "no SPOC light curve at MAST"
                if good:
                    w = np.array([1 / x["err_ppm"] ** 2 for x in good]); dd = np.array([x["depth_ppm"] for x in good])
                    line += f"  ||  all SPOC files combined: {(w * dd).sum() / w.sum():.0f} +/- {1 / np.sqrt(w.sum()):.0f} ppm ({(w * dd).sum() / np.sqrt(w.sum()):.1f} sigma)"
                dq, eq = combined(rows, False)
                print(f"TIC {c['tic']} (QLP, same sectors and same measurement: {dq:.0f} +/- {eq:.0f} ppm): {line}", flush=True)
                for x in rows:
                    if "error" in x:
                        print("   failed:", x["source"], x["sector"], x["error"])
    Path(f"results/validation/independent_reductions{TAG}.json").write_text(json.dumps(results, indent=1))
