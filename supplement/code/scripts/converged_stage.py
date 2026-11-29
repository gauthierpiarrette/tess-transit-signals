"""Second stage of the vetting with converged chains (outside review of 29 November 2026).

    .venv/bin/python scripts/converged_stage.py --list          # the records that will be tested, nothing run
    .venv/bin/python scripts/converged_stage.py [workers]       # run under scripts/guarded.sh on the laptop

The transit fits of the vetting use 36 walkers and 3500 steps, of which the first half are discarded. That is 6 to 21
autocorrelation times for the candidates, too few for the limits that rest on the tails of the posteriors, and the verdict
of some candidates depends on the random seed. Here every record that passes the vetting (SURVIVES) is put through the
same stress test again with NSTEPS steps, and nothing else changed, with the nominal seed 7 and with seeds 1 and 2:

    survey       candidates of fields A, B and C and the additional candidate      results/*/candidates.json
    inverted     false alarms of the inverted search, on inverted data             results/null*/null_chain.csv
    shifted      detections of the time-shifted search, on shifted data           results/null_shift/null_chain_*.csv
    calibration  known planets and false positives                                results/validation/validation_stress.csv

A record that passes counts as passing in the paper only if it passes this stage too. The same rule for all four groups
keeps the reliability estimates and the calibration consistent with the candidates. Records that fail the vetting are not
repeated: the stage can only remove passes, in every group alike.

The chain length is the only change. newstars.transitfit.fit_transit is called with nsteps=NSTEPS through a wrapper in the
worker processes, and the package is not modified. Shifted detections are tested in worker processes of their own, because
the shift is installed by replacing two readers of the package (scripts/shifted.py). Each record goes to
results/converged/<group>/seed<n>/TIC<id>.json (with the usual .md and .png), and one summary row per test to
results/validation/converged.json. The run directories are not changed. Finished tests are kept when the run is restarted.
"""
from __future__ import annotations

import csv
import json
import os
import re
import sys
import time
import warnings
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

warnings.filterwarnings("ignore")
sys.path.insert(0, str(Path(__file__).resolve().parent))

NSTEPS = int(os.environ.get("NEWSTARS_NSTEPS", "40000"))
NWALKERS = 36
SEEDS = (7, 1, 2)
OUT = Path("results/converged")
SUMMARY = Path("results/validation/converged.json")
STAR_KEYS = ("tic", "ra", "dec", "tmag", "teff", "rad", "mass")
SURVEY = (("results/sgc", "A"), ("results/sgc_north", "B"), ("results/sgc_south", "C"), ("results/extra", "X"))
NULLS = (("results/null/search_inverted.jsonl", "results/null/null_chain.csv", "AB"),          # as in paper/make_assets.py
         ("results/null/search_inverted_rest.jsonl", "results/null_rest/null_chain.csv", "AB"),
         ("results/null_south/search_inverted.jsonl", "results/null_south/null_chain.csv", "C"))
ORDER = {"survey": 0, "inverted": 1, "shifted": 2, "calibration": 3}


def _star(c: dict) -> dict:
    return {k: c.get(k) for k in STAR_KEYS}


def _pc_lines(path: str | Path) -> list[dict]:
    return [json.loads(line) for line in Path(path).read_text().splitlines() if '"disposition": "PC"' in line]


def _match(lines: list[dict], tic: int, period: float, where: str) -> dict:
    """The planet candidate of the search file that the summary row describes (same star, same period)."""
    hit = [c for c in lines if int(c["tic"]) == tic and abs(float(c["period"]) / period - 1.0) < 1e-6]
    if len(hit) != 1:
        raise RuntimeError(f"{where}: {len(hit)} search lines for TIC {tic} at {period} d")
    return hit[0]


def survey_jobs() -> list[dict]:
    jobs = []
    for run, field in SURVEY:
        for c in json.loads((Path(run) / "candidates.json").read_text()):
            if c.get("status") == "new" and (c.get("stress") or {}).get("verdict") == "SURVIVES":
                jobs.append(dict(group="survey", field=field, tic=int(c["tic"]), cand={k: v for k, v in c.items() if k != "stress"},
                                 star=_star(c), source=f"{run}/candidates.json"))
    return jobs


def inverted_jobs() -> list[dict]:
    jobs = []
    for search, chain, group in NULLS:
        lines = _pc_lines(search)
        for r in csv.DictReader(open(chain)):
            if r.get("verdict") == "SURVIVES":
                c = _match(lines, int(r["tic"]), float(r["period"]), search)
                jobs.append(dict(group="inverted", field=group, tic=int(c["tic"]), cand=c, star=_star(c), source=chain))
    return jobs


def shifted_jobs() -> list[dict]:
    import shifted

    real = shifted.real_signals()
    jobs = []
    for name in ("A", "B", "C"):
        chain = Path(f"results/null_shift/null_chain_{name}.csv")
        lines = _pc_lines(f"results/null_shift/search_{name}.jsonl")
        for r in csv.DictReader(open(chain)):
            if r.get("verdict") == "SURVIVES":
                c = _match(lines, int(r["tic"]), float(r["period"]), str(chain))
                c = {**c, "real_period": real.get(int(c["tic"]))}          # as scripts/null_chain_shifted.py passes it
                jobs.append(dict(group="shifted", field=name, tic=int(c["tic"]), cand=c, star=_star(c), source=str(chain)))
    return jobs


def calibration_jobs() -> list[dict]:
    """The candidate and star as `newstars validate-stress` built them, read back from the saved record: the catalogued
    ephemeris, the sectors, and the stellar parameters of the catalogue, with those that the stress test filled from Gaia
    left blank again so that they are filled in the same way."""
    jobs = []
    for r in csv.DictReader(open("results/validation/validation_stress.csv")):
        if r.get("verdict") != "SURVIVES":
            continue
        rec = json.loads(Path(f"results/validation/stress_validation/TIC{int(r['tic'])}.json").read_text())
        s, st = rec["search"], rec["star"]
        filled = " ".join(st.get("filled") or [])
        cand = dict(tic=int(rec["tic"]), ra=float(rec["ra"]), dec=float(rec["dec"]), period=s["period"], t0=s["t0"],
                    duration=s["duration"], depth_ppm=s["depth_ppm"], sectors=list(rec["sectors"]))
        star = dict(tic=cand["tic"], ra=cand["ra"], dec=cand["dec"], tmag=st.get("tmag"),
                    teff=None if "temperature from Gaia" in filled else st.get("teff"),
                    rad=None if "radius from Gaia" in filled else st.get("rad"),
                    mass=None if ("mass from Gaia" in filled or "mass estimated" in filled) else st.get("mass"))
        jobs.append(dict(group="calibration", field=r["kind"], tic=cand["tic"], cand=cand, star=star, name=r["name"],
                         source="results/validation/validation_stress.csv"))
    return jobs


def key(j: dict) -> tuple:
    return (j["group"], j["field"], int(j["tic"]), int(j["seed"]))


def record_path(j: dict) -> Path:
    return OUT / j["group"] / f"seed{j['seed']}" / (f"{j['field']}" if j["group"] in ("inverted", "shifted") else "") / f"TIC{j['tic']}.json"


TRANSIENT = re.compile(r"HTTP (5\d\d|429)|Timeout|timed out|ConnectionError|RemoteDisconnected|ProtocolError|ChunkedEncodingError", re.I)


def _patient_cutouts() -> None:
    """Wait for TESScut instead of giving up. The package tries three times within about 12 s and then drops the sector;
    on 29 November 2026 TESScut answered 502 and 503 for long stretches, and dropped sectors changed the image tests.
    Here a failed sector is asked for again after 0.5, 1, 2, 4 and then 5 min, for up to about 27 min. Only the
    download is repeated: the images that arrive are analysed exactly as before."""
    from newstars import pixels

    if getattr(pixels.fetch_cutout, "_patient", False):
        return
    base, waits = pixels.fetch_cutout, (30, 60, 120, 240, 300, 300, 300, 300)

    def fetch_cutout(ra, dec, sector, size=15, retries=3, invert=False):
        for k in range(len(waits) + 1):
            try:
                return base(ra, dec, sector, size=size, retries=retries, invert=invert)
            except RuntimeError as exc:
                if k == len(waits) or not TRANSIENT.search(str(exc)):
                    raise
                time.sleep(waits[k])

    fetch_cutout._patient = True
    pixels.fetch_cutout = fetch_cutout


def as_run_record(group: str, field: str, tic: int) -> Path:
    """The record of the vetting as run, for comparison."""
    if group == "survey":
        run = next(r for r, f in SURVEY if f == field)
        return Path(run) / "stress" / f"TIC{tic}.json"
    if group == "inverted":
        for d in ("results/null", "results/null_rest", "results/null_south"):
            p = Path(d) / "stress" / f"TIC{tic}.json"
            if p.exists():
                return p
    if group == "shifted":
        return Path(f"results/null_shift/stress/TIC{tic}.json")
    return Path(f"results/validation/stress_validation/TIC{tic}.json")


def add_data_fields(row: dict) -> dict:
    """Image sectors and light-curve points of the record and of the record as run (added to rows of the first run too)."""
    if "image_sectors" not in row and row.get("record"):
        rec, old = json.loads(Path(row["record"]).read_text()), json.loads(as_run_record(row["group"], row["field"], row["tic"]).read_text())
        row.update(image_sectors=len((rec.get("localisation") or {}).get("sectors") or []),
                   image_sectors_as_run=len((old.get("localisation") or {}).get("sectors") or []),
                   n_points=(rec.get("fit_prior") or {}).get("n_points"), n_points_as_run=(old.get("fit_prior") or {}).get("n_points"))
    return row


def data_complete(row: dict) -> bool:
    """No download failed for a passing reason: no transient error, and as many light-curve points as in the vetting as
    run. A different number of image sectors without an error can follow from the new ephemeris (a transit that moves
    into or out of a gap) and is reported, not redone."""
    if any(TRANSIENT.search(e) for e in row.get("errors", [])):
        return False
    return row.get("n_points") == row.get("n_points_as_run")


def one(job: dict) -> dict:
    import warnings

    warnings.filterwarnings("ignore")
    from newstars import stress, transitfit

    _patient_cutouts()
    if job["group"] == "shifted":
        import shifted

        shifted.install()
    if not getattr(transitfit.fit_transit, "_converged", False):
        base = transitfit.fit_transit

        def fit_transit(*a, **k):
            k["nsteps"], k["nwalkers"] = NSTEPS, NWALKERS
            return base(*a, **k)

        fit_transit._converged = True
        transitfit.fit_transit = fit_transit
    row = dict(group=job["group"], field=job["field"], tic=int(job["tic"]), seed=int(job["seed"]), name=job.get("name"),
               nsteps=NSTEPS, verdict_run="SURVIVES")
    start = time.time()
    try:
        res = stress.stress_test(job["cand"], dict(job["star"]), fpp_runs=3, log=lambda *a, **k: None, seed=int(job["seed"]),
                                 invert=job["group"] == "inverted")
        if job["group"] == "shifted":
            res["time_shifted"] = True
        res["converged_stage"] = dict(nsteps=NSTEPS, nwalkers=NWALKERS, discard=NSTEPS // 2, group=job["group"], field=job["field"],
                                      source=job["source"])
        path = record_path(job)
        stress.save(res, path.parent)
        v, loc, src = res["verdict"], res.get("localisation") or {}, res.get("sources") or {}
        ff, fp = res.get("fit_free") or {}, res.get("fit_prior") or {}

        def ntau(f):
            t = f.get("autocorr_steps")
            return (NSTEPS // 2) / t if t and t == t and t > 0 else None

        row.update(verdict=v["label"], failed=v["failed"], cautions=[c[:120] for c in v["cautions"]], fpp=v["fpp"], code=res.get("code"),
                   tau_free=ff.get("autocorr_steps"), tau_prior=fp.get("autocorr_steps"), ntau_free=ntau(ff), ntau_prior=ntau(fp),
                   walkers_free=ff.get("n_walkers_kept"), walkers_prior=fp.get("n_walkers_kept"),
                   rho_tension=ff.get("rho_tension_sigma"), p_grazing=fp.get("p_grazing"), rp_rjup_upper95=fp.get("rp_rjup_upper95"),
                   rp_rearth=(fp.get("rp_rearth") or {}).get("median"), b=(fp.get("b") or {}).get("median"),
                   depth_ppm=(fp.get("depth_ppm") or {}).get("median"), period=(fp.get("period") or {}).get("median"),
                   image_sigma=src.get("detection_sigma"), offset_arcsec=loc.get("offset_arcsec"), offset_err=loc.get("offset_err"),
                   errors=[e[:160] for e in res.get("errors", [])], record=str(path))
        add_data_fields(row)
    except Exception as exc:  # noqa: BLE001 - one test must not stop the others
        row.update(verdict=None, error=repr(exc)[:300])
    row["minutes"] = round((time.time() - start) / 60.0, 1)
    return row


def all_jobs() -> list[dict]:
    base = survey_jobs() + inverted_jobs() + shifted_jobs() + calibration_jobs()
    jobs = [dict(j, seed=s) for s in SEEDS for j in base]
    return sorted(jobs, key=lambda j: (SEEDS.index(j["seed"]), ORDER[j["group"]]))


def write_summary(rows: list[dict]) -> None:
    tmp = SUMMARY.with_suffix(".tmp")
    tmp.write_text(json.dumps(sorted(rows, key=lambda r: (ORDER[r["group"]], r["field"], r["tic"], SEEDS.index(r["seed"]))), indent=1))
    tmp.replace(SUMMARY)


if __name__ == "__main__":
    jobs = all_jobs()
    if "--list" in sys.argv:
        from collections import Counter

        first = [j for j in jobs if j["seed"] == SEEDS[0]]
        print(f"{len(first)} records x {len(SEEDS)} seeds = {len(jobs)} tests, {NSTEPS} steps")
        for (g, f), n in sorted(Counter((j["group"], j["field"]) for j in first).items(), key=lambda x: ORDER[x[0][0]]):
            print(f"  {g:12s} {f:15s} {n:3d}: " + ", ".join(str(j["tic"]) for j in first if (j["group"], j["field"]) == (g, f)))
        sys.exit(0)
    workers = next((int(a) for a in sys.argv[1:] if a.isdigit()), 10)
    rows = [add_data_fields(r) for r in json.loads(SUMMARY.read_text()) if r.get("verdict")] if SUMMARY.exists() else []
    redo = [r for r in rows if not data_complete(r)]
    if redo:
        print(f"== {len(redo)} finished tests lost data to failed downloads and are run again: "
              + ", ".join(f"{r['group']} TIC {r['tic']} seed {r['seed']}" for r in redo), flush=True)
        rows = [r for r in rows if data_complete(r)]
    for r in rows:
        if r.get("image_sectors") != r.get("image_sectors_as_run"):
            print(f"   note: {r['group']} TIC {r['tic']} seed {r['seed']} has {r.get('image_sectors')} image sectors, "
                  f"{r.get('image_sectors_as_run')} as run, without a download error", flush=True)
    write_summary(rows)
    done = {(r["group"], r["field"], int(r["tic"]), int(r["seed"])) for r in rows if r.get("nsteps") == NSTEPS}
    todo = [j for j in jobs if key(j) not in done]
    plain, shift = [j for j in todo if j["group"] != "shifted"], [j for j in todo if j["group"] == "shifted"]
    n_shift = min(2, len(shift))
    print(f"== converged stage {time.strftime('%Y-%m-%d %H:%M:%S %Z')}: {len(jobs)} tests, {len(done)} done, {len(todo)} to run "
          f"({len(shift)} shifted), {NSTEPS} steps, {max(workers - n_shift, 1)} + {n_shift} workers", flush=True)
    SUMMARY.parent.mkdir(parents=True, exist_ok=True)
    pools = [ProcessPoolExecutor(max_workers=max(workers - n_shift, 1))] + ([ProcessPoolExecutor(max_workers=n_shift)] if shift else [])
    try:
        futures = [pools[0].submit(one, j) for j in plain] + ([pools[1].submit(one, j) for j in shift] if shift else [])
        for k, fut in enumerate(as_completed(futures), 1):
            r = fut.result()
            rows = [x for x in rows if (x["group"], x["field"], int(x["tic"]), int(x["seed"])) != (r["group"], r["field"], r["tic"], r["seed"])] + [r]
            write_summary(rows)
            tail = (f"{r['verdict']}" + (f" (failed: {' '.join(r['failed'])})" if r.get("failed") else "")
                    + (f" | tau {r['tau_free']:.0f}/{r['tau_prior']:.0f} steps, {r['ntau_free']:.0f}/{r['ntau_prior']:.0f} tau kept"
                       if r.get("ntau_free") and r.get("ntau_prior") else "")
                    if r.get("verdict") else "ERROR " + str(r.get("error"))[:160])
            print(f"  [{k}/{len(futures)}] {r['group']} {r['field']} TIC {r['tic']} seed {r['seed']} ({r['minutes']} min): {tail}", flush=True)
    finally:
        for p in pools:
            p.shutdown(wait=True)
    print(f"== finished {time.strftime('%Y-%m-%d %H:%M:%S %Z')}", flush=True)
