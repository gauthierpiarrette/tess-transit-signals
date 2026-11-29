"""Command line: pick targets, search them, validate the pipeline, vet the survivors."""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np
import pandas as pd


GAIA_RV_SWING_KMS = 20.0  # peak-to-peak; hot Jupiters produce well under 1


def _worker_init():
    for var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
        os.environ[var] = "1"


def _run_batch(stars: list[dict], out_path: Path, workers: int, retry_passes: int = 4, max_hours: float = 0.0) -> list[dict]:
    """Search many stars in parallel, appending one JSON line per star. Resumable.

    A star counts as done only if every one of its light curves could be downloaded. Stars hit by
    an archive hiccup are tried again at the end, and again on the next resume. With `max_hours`
    the run stops cleanly at that point; whatever is left is picked up by the next run.
    """
    from .pipeline import process_star

    def complete(rec: dict) -> bool:
        return rec.get("disposition") != "ERROR" and not rec.get("download_failures")

    done: dict[int, dict] = {}
    if out_path.exists():
        for line in out_path.read_text().splitlines():
            try:
                rec = json.loads(line)
            except json.JSONDecodeError:
                continue
            done[int(rec["tic"])] = rec          # a later line for the same star replaces an earlier one
    out_path.parent.mkdir(parents=True, exist_ok=True)
    deadline = time.time() + max_hours * 3600.0 if max_hours > 0 else None
    for attempt in range(1 + retry_passes):
        todo = [s for s in stars if int(s["tic"]) not in done or not complete(done[int(s["tic"])])]
        if not todo:
            break
        if deadline and time.time() > deadline:
            print(f"time limit of {max_hours} h reached with {len(todo)} stars left; run again to continue", flush=True)
            break
        what = "to search" if attempt == 0 else f"with failed downloads, retry {attempt}"
        print(f"{len(stars) - len(todo)} stars already done, {len(todo)} {what} with {workers} workers", flush=True)
        if attempt:
            time.sleep(120)                       # give the archive a moment before going back
        t_start, n = time.time(), 0
        try:
            with out_path.open("a") as fh, ProcessPoolExecutor(max_workers=workers, initializer=_worker_init) as pool:
                futures = [pool.submit(process_star, s) for s in todo]
                for fut in as_completed(futures):
                    rec = fut.result()
                    fh.write(json.dumps(rec) + "\n")
                    fh.flush()
                    done[int(rec["tic"])] = rec
                    n += 1
                    if n % 500 == 0 or n == len(todo):
                        rate = n / (time.time() - t_start)
                        eta = (len(todo) - n) / rate / 60 if rate > 0 else 0
                        counts = pd.Series([r["disposition"] for r in done.values()]).value_counts().to_dict()
                        failed = sum(1 for r in done.values() if not complete(r))
                        print(f"[{n}/{len(todo)}] {rate:.2f} stars/s, ~{eta:.0f} min left  {counts}  incomplete downloads: {failed}", flush=True)
                    if deadline and time.time() > deadline:
                        pool.shutdown(wait=False, cancel_futures=True)     # stars already running finish; the rest wait for next time
                        break
        except Exception as exc:  # noqa: BLE001 - a crashed worker takes the pool with it; the next pass picks up what is left
            print(f"worker pool stopped after {n} stars ({exc!r}); continuing with a fresh one", flush=True)
    return [done[int(s["tic"])] for s in stars if int(s["tic"]) in done]


def _stars_from_frame(df: pd.DataFrame) -> list[dict]:
    stars = []
    for row in df.to_dict("records"):
        secs = row["sectors"]
        if isinstance(secs, str):
            secs = json.loads(secs)
        if not secs:
            continue
        star = {k: (None if isinstance(v, float) and not np.isfinite(v) else v) for k, v in row.items()
                if k in ("tic", "ra", "dec", "tmag", "teff", "rad", "mass", "dist")}
        star["sectors"] = [int(s) for s in secs]
        stars.append(star)
    return stars


# ---------------------------------------------------------------------------------------
def cmd_targets(args):
    from .catalogs import Known
    from .targets import add_sectors, select_region, select_targets

    if args.ra_range and args.dec_range:
        df = select_region(*args.ra_range, *args.dec_range, tmin=args.tmin, tmax=args.tmax)
    elif args.ra is not None and args.dec is not None:
        df = select_targets(args.ra, args.dec, args.width, args.height, args.tmin, args.tmax)
    else:
        sys.exit("give either --ra and --dec (one box) or --ra-range and --dec-range (a large region)")
    print(f"{len(df)} dwarf stars with {args.tmin} < Tmag < {args.tmax} in the box")
    known = Known()
    is_known = df["tic"].isin(known.known_tics)
    print(f"  dropping {int(is_known.sum())} that already host a catalogued planet, candidate or eclipsing binary")
    df = add_sectors(df[~is_known])
    df = df[df["n_sectors"] >= args.min_sectors]
    if args.max_stars and len(df) > args.max_stars:
        df = df.sample(args.max_stars, random_state=1).sort_values("tic")
    if args.max_light_curves and df["n_sectors"].sum() > args.max_light_curves:
        # Search time goes with the number of light curves, not stars. Keep a random subset that fits.
        df = df.sample(frac=1.0, random_state=1)
        df = df[df["n_sectors"].cumsum() <= args.max_light_curves].sort_values("tic")
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    df = df.assign(sectors=df["sectors"].map(json.dumps))
    df.to_csv(out, index=False)
    print(f"  {len(df)} targets with >= {args.min_sectors} sectors (mean {df['n_sectors'].mean():.1f}, "
          f"{int(df['n_sectors'].sum())} light curves) -> {out}")


def cmd_search(args):
    df = pd.read_csv(args.targets)
    if args.sample:
        df = df.sample(n=min(args.sample, len(df)), random_state=args.seed)
    stars = _stars_from_frame(df)
    if args.invert:
        stars = [{**st, "invert": True} for st in stars]
    recs = _run_batch(stars, Path(args.out), args.workers, max_hours=args.max_hours)
    counts = pd.Series([r["disposition"] for r in recs]).value_counts().to_dict()
    print(f"done: {len(recs)} of {len(stars)} stars searched", counts)


def cmd_validate(args):
    """Blind test on stars whose answer is known: confirmed planets, and known false positives."""
    from .catalogs import Known, period_related
    from .targets import add_sectors

    known = Known()
    toi = known.toi.copy()
    toi = toi[(toi["st_tmag"].between(args.tmin, args.tmax)) & (toi["pl_orbper"].between(0.5, 12.0)) & (toi["pl_trandep"] >= args.min_depth)]
    rng = np.random.default_rng(7)

    def sample(frame, n):
        frame = frame.drop_duplicates("tid")
        return frame.iloc[rng.permutation(len(frame))[:n]]

    planets = sample(toi[toi["tfopwg_disp"].isin(["CP", "KP"])], args.n)
    fps = sample(toi[toi["tfopwg_disp"] == "FP"], args.n)
    eb = known.table[known.table["source"] == "TESS EB catalog"]
    ebcat = pd.read_csv("data/catalogs/tess_ebs.csv")
    ebcat = ebcat[ebcat["Tmag"].between(args.tmin, args.tmax) & ebcat["period"].between(0.5, 12.0)].drop_duplicates("tess_id")
    ebs = ebcat.iloc[rng.permutation(len(ebcat))[:args.n]]
    del eb

    frames = [
        pd.DataFrame({"tic": planets["tid"], "ra": planets["ra"], "dec": planets["dec"], "tmag": planets["st_tmag"],
                      "rad": planets["st_rad"], "true_period": planets["pl_orbper"], "kind": "planet",
                      "name": "TOI-" + planets["toi"].astype(str)}),
        pd.DataFrame({"tic": fps["tid"], "ra": fps["ra"], "dec": fps["dec"], "tmag": fps["st_tmag"],
                      "rad": fps["st_rad"], "true_period": fps["pl_orbper"], "kind": "false positive",
                      "name": "TOI-" + fps["toi"].astype(str)}),
        pd.DataFrame({"tic": ebs["tess_id"], "ra": ebs["ra"], "dec": ebs["dec"], "tmag": ebs["Tmag"], "rad": np.nan,
                      "true_period": ebs["period"], "kind": "eclipsing binary", "name": "EB " + ebs["tess_id"].astype(str)}),
    ]
    truth = pd.concat(frames, ignore_index=True).drop_duplicates("tic")
    truth["tic"] = truth["tic"].astype(np.int64)
    truth = add_sectors(truth)
    truth = truth[truth["n_sectors"] > 0]
    out = Path(args.out)
    recs = _run_batch(_stars_from_frame(truth), out / "validation.jsonl", args.workers)
    res = pd.DataFrame(recs).merge(truth[["tic", "kind", "name", "true_period"]], on="tic")
    res = res[~res["disposition"].isin(["NODATA", "ERROR"])]
    res["period_ok"] = [period_related(p, q) if p is not None and pd.notna(p) else False for p, q in zip(res.get("period"), res["true_period"])]
    res["is_pc"] = res["disposition"] == "PC"
    res.to_csv(out / "validation.csv", index=False)
    print("\n=== validation on stars with known answers ===")
    for kind, g in res.groupby("kind"):
        n = len(g)
        if kind == "planet":
            found = int(g["period_ok"].sum()); kept = int((g["period_ok"] & g["is_pc"]).sum())
            print(f"known planets: {n} searched; correct period found for {found} ({found / n:.0%}); "
                  f"{kept} ({kept / n:.0%}) also pass vetting as planet candidates")
            lost = g[g["period_ok"] & ~g["is_pc"]]
            if len(lost):
                print("   real planets rejected by vetting:", lost["disposition"].value_counts().to_dict())
        else:
            passed = int(g["is_pc"].sum())
            print(f"{kind}: {n} searched; {n - passed} ({(n - passed) / n:.0%}) rejected, {passed} wrongly pass as planet candidates "
                  f"-> {g['disposition'].value_counts().to_dict()}")
    print(f"details: {out / 'validation.csv'}")


def _ephemeris_twins(cand: dict, recs: list[dict], beyond_arcmin: float = 3.0) -> list[str]:
    """Distant stars showing the same period and transit times.

    Stars too far apart to share a pixel-scale blend should not share an ephemeris; when they do,
    it is an instrument artifact or a very bright contaminant. Close neighbours are handled by
    `neighbour_check`, which works out which star is the source.

    The match is deliberately strict (a real detection, the same period to 0.1%, mid-times within
    half a duration). Looser rules matched by chance: among thousands of stars, marginal signals at
    any harmonic of the period line up with a candidate about four times per field.
    """
    notes = []
    for r in recs:
        if r["tic"] == cand["tic"] or r.get("period") is None or r.get("disposition") in ("LOW", "NODATA", "ERROR"):
            continue
        if (r.get("snr") or 0) < 8 or abs(r["period"] / cand["period"] - 1.0) > 1e-3 or None in (r.get("ra"), cand.get("ra")):
            continue
        dphase = abs(((r["t0"] - cand["t0"]) / cand["period"] + 0.5) % 1.0 - 0.5) * cand["period"]
        sep = np.hypot((r["ra"] - cand["ra"]) * np.cos(np.radians(cand["dec"])), r["dec"] - cand["dec"]) * 60
        if dphase < 0.5 * cand["duration"] and sep > beyond_arcmin:
            notes.append(f"same period and timing as TIC {r['tic']}, {sep:.1f}' away (depth {r['depth_ppm']:.0f} ppm): "
                         "an artifact or a bright distant contaminant")
    return notes


def _assess(cand: dict, nov: dict, twins: list[str]) -> tuple[str, str | None, list[str]]:
    """Status (new / known / shared / unchecked), tier for new ones, and the cautions that set the tier."""
    g = nov.get("gaia") or {}
    cautions = []
    if g.get("n_threats"):
        th = g["threats"][0]
        cautions.append(f"{g['n_threats']} neighbouring star(s) could produce this dip if eclipsing; the easiest, "
                        f"{th['sep_arcsec']}\" away, would need a {th['needed_depth_pct']}% eclipse")
    if g.get("ruwe") and g["ruwe"] > 1.4:
        cautions.append(f"Gaia astrometry (RUWE {g['ruwe']:.2f}) hints at an unresolved companion star")
    if g.get("non_single_star"):
        cautions.append("Gaia flags the star as a binary")
    if g.get("gaia_variable") == "VARIABLE":
        cautions.append("Gaia flags the star as photometrically variable")
    if not g.get("gaia_found", True):
        cautions.append("no Gaia counterpart found at the catalogue position")
    cautions.extend(nov.get("notes", []))
    if nov["known_reasons"]:
        return "known", None, cautions
    if twins:
        return "shared", None, cautions
    if nov["errors"]:
        return "unchecked", None, cautions
    clean = not cautions and not cand["flags"] and cand["n_transits"] >= 3
    return "new", ("A" if clean else "B"), cautions


def _write_report(results: list[dict], n_searched: int, out: Path) -> None:
    def verdict(c):
        return (c.get("stress") or {}).get("verdict")

    fresh = [c for c in results if c["status"] == "new"]

    def order(c):
        # Survivors of the stress test first, then the untested, then the doubtful; strongest signal first within each.
        return ({"SURVIVES": 0, None: 1}.get(verdict(c), 2), c["tier"], -c["snr"])
    new = [c for c in fresh if verdict(c) != "REJECTED"]
    rejected = [c for c in fresh if verdict(c) == "REJECTED"]
    tested = [c for c in fresh if verdict(c)]
    lines = ["# Planet candidates", "",
             f"{n_searched} stars searched. {len(results)} signals passed the light-curve tests; "
             f"{len(fresh)} of them survive the second look and match nothing in any catalog.", ""]
    if tested:
        lines += [f"{len(tested)} of those {len(fresh)} have been through the stress test (`newstars stress`): "
                  f"{sum(1 for c in tested if verdict(c) == 'SURVIVES')} survive, "
                  f"{sum(1 for c in tested if verdict(c) == 'DOUBTFUL')} doubtful, {len(rejected)} rejected.", ""]
    lines += ["Tier A: no warning from any search test. Tier B: passes, with the cautions listed. "
              "Every entry is a candidate that needs follow-up observation, not a confirmed planet.", ""]
    if new:
        lines += ["| TIC | Tier | Stress test | Period (d) | Depth (ppm) | Radius (R_Earth) | Transits | SNR | Tmag |", "|---|---|---|---|---|---|---|---|---|"]
        for c in sorted(new, key=order):
            rp = c.get("rp_rearth_masked") or c.get("rp_rearth")
            depth = c.get("depth_masked_ppm") or c["depth_ppm"]
            lines.append(f"| {c['tic']} | {c['tier']} | {(verdict(c) or 'not run').lower()} | {c['period']:.5f} | {depth:.0f} | {f'{rp:.1f}' if rp else '?'} | {c['n_transits']} | {c['snr']:.1f} | {c['tmag']:.2f} |")
        lines.append("")
        for c in sorted(new, key=order):
            lines += [f"## TIC {c['tic']} (tier {c['tier']})", "",
                      f"RA {c['ra']:.5f}, Dec {c['dec']:+.5f}. Period {c['period']:.5f} d, mid-transit BTJD {c['t0']:.4f}, "
                      f"duration {c['dur_hours']:.2f} h, depth {(c.get('depth_masked_ppm') or c['depth_ppm']):.0f} ppm.", ""]
            for note in c["flags"] + c["cautions"]:
                lines.append(f"- {note}")
            st = c.get("stress")
            if st:
                lines += ["", f"Stress test: **{st['verdict'].lower()}** ([full report]({st['report']}))."]
                lines += [f"- caution: {n}" for n in st["cautions"]] + [f"- passed: {n}" for n in st["passed"]]
            if c.get("sheet"):
                lines += ["", f"![TIC {c['tic']}](sheets/{Path(c['sheet']).name})"]
            if st and st.get("figure"):
                lines += ["", f"![TIC {c['tic']} stress test]({st['figure']})"]
            lines.append("")
    if rejected:
        lines += ["## Rejected by the stress test", "",
                  "Passed the search and the catalog check, then failed a deeper test. Not planets.", ""]
        for c in rejected:
            st = c["stress"]
            lines += [f"### TIC {c['tic']}: {st['nature'] or 'false positive'}", "",
                      f"RA {c['ra']:.5f}, Dec {c['dec']:+.5f}. Found at {c['period']:.5f} d with a depth of "
                      f"{(c.get('depth_masked_ppm') or c['depth_ppm']):.0f} ppm ([full report]({st['report']})).", ""]
            lines += [f"- {n}" for n in st["reasons"]]
            if st.get("figure"):
                lines += ["", f"![TIC {c['tic']} stress test]({st['figure']})"]
            lines.append("")
    binaries = [c for c in results if c["status"] == "binary"]
    if binaries:
        lines += ["## New eclipsing binaries (not planets)", "",
                  "Uncatalogued signals that passed every light-curve test but whose companion is a star.", "",
                  "| TIC | Period (d) | Depth (ppm) | Companion (R_Jup) | Why it is a star |", "|---|---|---|---|---|"]
        for c in binaries:
            rp = c.get("rp_rjup_masked") or c.get("rp_rjup")
            lines.append(f"| {c['tic']} | {c['period']:.5f} | {(c.get('depth_masked_ppm') or c['depth_ppm']):.0f} | {f'{rp:.1f}' if rp else '?'} | {'; '.join(c['binary_reasons'])} |")
        lines.append("")
    others = [c for c in results if c["status"] not in ("new", "binary")]
    if others:
        lines += ["## Passed vetting but not new", "", "| TIC | Period (d) | Depth (ppm) | SNR | Why it is not new |", "|---|---|---|---|---|"]
        for c in others:
            why = (c["novelty"]["known_reasons"] or c["twins"] or c["novelty"]["errors"] or ["?"])[0]
            lines.append(f"| {c['tic']} | {c['period']:.5f} | {c['depth_ppm']:.0f} | {c['snr']:.1f} | {why} |")
    (out / "CANDIDATES.md").write_text("\n".join(lines) + "\n")


def cmd_vet(args):
    """Take the search output, check each planet candidate against everything known, and plot the survivors."""
    from .catalogs import Known, neighbour_check, novelty
    from .pipeline import load_raw, load_star, second_look
    from .sheet import make_sheet

    latest: dict[int, dict] = {}
    for line in Path(args.search).read_text().splitlines():
        if not line.strip():
            continue
        try:
            rec = json.loads(line)
        except json.JSONDecodeError:
            continue                               # a line cut short by an interruption; the search redoes that star
        latest[int(rec["tic"])] = rec              # a star retried after a failed download appears twice; keep the last
    recs = list(latest.values())
    out = Path(args.out)
    # Verdicts from an earlier stress test stay attached if this is a rerun and the signal is unchanged.
    earlier = {}
    if (out / "candidates.json").exists():
        earlier = {int(c["tic"]): c for c in json.loads((out / "candidates.json").read_text()) if c.get("stress")}
    # Planet candidates, plus signals that passed every planet test until the second look showed a star.
    cands = sorted((r for r in recs if r["disposition"] == "PC" or r.get("binary_reasons")), key=lambda r: -r["snr"])
    print(f"{len(recs)} stars searched, {len(cands)} signals pass the light-curve tests")
    known = Known()
    results = []
    for c in cands:
        if "binary_reasons" not in c:  # searched before the second look existed
            raws, _ = load_raw(c["tic"], c["sectors"])
            look = second_look(raws, c, c)
            look.pop("disposition", None); look.pop("flags", None)
            c.update(look)
        binary = c.get("binary_reasons", [])
        nov = novelty(known, c)
        twins = _ephemeris_twins(c, recs)
        if not nov["known_reasons"]:
            # Look at the neighbours' own light curves: whichever star loses the most light is the source.
            try:
                c["neighbours"] = neighbour_check(c)
                for nb in c["neighbours"]:
                    if nb["sigma"] >= 5.0 and nb["flux_drop_ratio"] > 1.0:
                        twins.append(f"TIC {nb['tic']} ({nb['sep_arcsec']:.0f}\" away, Tmag {nb['tmag']}) dims {nb['flux_drop_ratio']:.1f}x "
                                     "more than this star at the same times: it is the likelier source")
            except Exception as exc:
                nov["errors"].append(f"neighbour check: {exc}"[:120])
        status, tier, cautions = _assess(c, nov, twins)
        rv_swing = (nov.get("gaia") or {}).get("rv_amplitude_kms")
        if rv_swing and rv_swing > GAIA_RV_SWING_KMS:
            binary = binary + [f"Gaia measures its radial velocity swinging by {rv_swing:.0f} km/s; a planet moves its star by under 1 km/s"]
            c["binary_reasons"] = binary
        if binary and status in ("new", "unchecked"):
            status, tier = "binary", None
        for nb in c.get("neighbours", []):
            if nb["sigma"] >= 5.0 and nb["flux_drop_ratio"] <= 1.0:
                cautions.append(f"neighbour TIC {nb['tic']} ({nb['sep_arcsec']:.0f}\" away) shows the same dip at {nb['flux_drop_ratio']:.2f}x "
                                "this star's flux drop, as expected if this star is the source")
        c.update(novelty=nov, twins=twins, cautions=cautions, status=status, tier=tier)
        old = earlier.get(int(c["tic"]))
        if old and abs(old["period"] / c["period"] - 1.0) < 1e-4:
            c["stress"] = old["stress"]
        why = (nov["known_reasons"] or twins or binary or nov["errors"] or [""])[0]
        print(f"  TIC {c['tic']}: P={c['period']:.4f} d depth={c['depth_ppm']:.0f} ppm SNR={c['snr']:.1f} n={c['n_transits']} -> {status}"
              + (f" tier {tier}" if tier else "") + (f" | {why}" if why else ""), flush=True)
        if status in ("new", "unchecked", "binary") or args.all_sheets:
            lc, _, _ = load_star(c["tic"], c["sectors"], window_days=c.get("detrend_window_days") or 1.0)
            if lc is not None:
                sheet = out / "sheets" / f"TIC{c['tic']}.png"
                make_sheet(lc, c, c, sheet, notes=binary + cautions + nov["known_reasons"] + twins)
                c["sheet"] = str(sheet)
        results.append(c)
    out.mkdir(parents=True, exist_ok=True)
    (out / "candidates.json").write_text(json.dumps(results, indent=1))
    cols = ["tic", "status", "tier", "ra", "dec", "tmag", "period", "t0", "dur_hours", "depth_ppm", "snr", "n_transits",
            "rp_rearth", "rp_rjup", "teff", "rad"]
    if results:
        pd.DataFrame(results).reindex(columns=cols).to_csv(out / "candidates.csv", index=False)
    _write_report(results, len(recs), out)
    counts = pd.Series([c["status"] for c in results]).value_counts().to_dict() if results else {}
    n_a = sum(1 for c in results if c["tier"] == "A")
    print(f"\n{counts.get('new', 0)} new planet candidates ({n_a} tier A); {counts.get('binary', 0)} new eclipsing binaries; "
          f"{counts.get('known', 0)} already known; {counts.get('shared', 0)} traced to another star or a shared artifact; "
          f"{counts.get('unchecked', 0)} unchecked. -> {out / 'CANDIDATES.md'}")


def cmd_validate_images(args):
    """Run the image-level stress tests (which star is dimming, odd/even) on the validation sample."""
    import ast
    import warnings
    from concurrent.futures import ThreadPoolExecutor

    warnings.filterwarnings("ignore")
    from . import pixels, stress
    from .catalogs import gaia_cone

    out = Path(args.out)
    df = pd.read_csv(out / "validation.csv")
    df = df[((df.kind == "planet") & (df.period_ok == True)) | ((df.kind == "false positive") & (df.is_pc == True))]  # noqa: E712
    print(f"{len(df)} stars: confirmed planets found at the right period, and retired false positives that pass the search", flush=True)

    def one(r):
        row = dict(tic=r["tic"], kind=r["kind"], name=r["name"], period=r["period"], depth_ppm=r["depth_ppm"], tmag=r["tmag"])
        try:
            g = gaia_cone(r["ra"], r["dec"], 1.9)
            g.attrs.update(ra=r["ra"], dec=r["dec"])
            if not len(g) or g.iloc[0]["sep_arcsec"] > 2.5:
                raise RuntimeError("no Gaia counterpart")
            target_g = float(g.iloc[0]["phot_g_mean_mag"])
            loc = pixels.localise(r["ra"], r["dec"], ast.literal_eval(r["sectors"])[:6], r["period"], r["t0"], r["duration"],
                                  neighbours=pixels.visible_neighbours(g, target_g))
            src = pixels.assess_sources(loc, g, target_g, r["depth_ppm"] * 1e-6) if loc.get("sectors") else None
            where = stress.locate(loc, src)
            oe = pixels.odd_even(loc["events"]) if len(loc.get("events", [])) else None
            best = (src or {}).get("best_neighbour")
            row.update(position=where["status"], detection_sigma=src["detection_sigma"] if src else None,
                       offset=loc.get("offset_arcsec"), offset_sigma=loc.get("offset_sigma"),
                       best_neighbour_sep=best["sep_arcsec"] if best else None, best_neighbour_margin=best["margin"] if best else None,
                       oe_sigma=oe["sigma"] if oe else None, oe_rel=oe["relative_diff"] if oe else None,
                       n_sectors=len(loc.get("sectors", [])))
        except Exception as exc:  # noqa: BLE001
            row["error"] = repr(exc)[:120]
        return row

    with ThreadPoolExecutor(3) as ex:
        rows = list(ex.map(one, df.to_dict("records")))
    res = pd.DataFrame(rows)
    res.to_csv(out / "validation_images.csv", index=False)
    for kind in ("planet", "false positive"):
        d = res[res.kind == kind]
        counts = d["position"].value_counts().to_dict() if "position" in d else {}
        n_oe = int((d.oe_sigma >= stress.ODD_EVEN_SIGMA_IMAGES).sum())
        print(f"{kind}: {len(d)} stars; position verdicts {counts}; odd/even above {stress.ODD_EVEN_SIGMA_IMAGES} sigma: {n_oe}; "
              f"largest odd/even difference {d.oe_sigma.max():.1f} sigma; errors {int(d.get('error', pd.Series(dtype=object)).notna().sum())}")


def cmd_inject(args):
    """Plant synthetic transits in real light curves of searched stars and run the search on them: how many come back?"""
    from .pipeline import process_star

    rng = np.random.default_rng(args.seed)
    df = pd.concat([pd.read_csv(t) for t in args.targets], ignore_index=True)
    df = df[(df["rad"] > 0) & (df["mass"] > 0)]
    stars = _stars_from_frame(df.sample(n=args.n, random_state=args.seed, replace=len(df) < args.n))
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    done = set()
    if out.exists():
        for line in out.read_text().splitlines():
            try:
                done.add(int(json.loads(line)["inj_id"]))
            except (json.JSONDecodeError, KeyError):
                pass
    jobs = []
    for i, star in enumerate(stars):
        period = float(np.exp(rng.uniform(np.log(args.pmin), np.log(args.pmax))))
        inj = dict(inj_id=i, rp_rearth=float(np.exp(rng.uniform(np.log(args.rmin), np.log(args.rmax)))), period=period,
                   t0=1325.0 + float(rng.uniform(0.0, period)), b=float(rng.uniform(0.0, 0.9)))
        if i not in done:
            jobs.append({**star, "inject": inj})
    print(f"{len(jobs)} injections to run with {args.workers} at a time ({len(done)} already done)", flush=True)
    t_start, n = time.time(), 0
    with ProcessPoolExecutor(max_workers=args.workers) as pool, out.open("a") as f:
        for fut, job in [(pool.submit(process_star, j), j) for j in jobs]:
            rec = fut.result()
            rec.update({f"inj_{k}" if k != "inj_id" else k: v for k, v in job["inject"].items()}, n_sectors=len(job["sectors"]))
            f.write(json.dumps(rec) + "\n"); f.flush()
            n += 1
            if n % 250 == 0:
                print(f"[{n}/{len(jobs)}] {n / (time.time() - t_start):.2f} per second", flush=True)
    recs = [json.loads(line) for line in out.read_text().splitlines()]
    hit = [r for r in recs if r.get("period") and abs(r["period"] / r["inj_period"] - 1.0) < 0.01]
    print(f"done: {len(recs)} injections; period recovered in {len(hit)}; recovered and classified as a planet candidate in "
          f"{sum(1 for r in hit if r['disposition'] == 'PC')}")


def _tic_rows(tics: list[int]) -> dict[int, dict]:
    """TESS Input Catalog entries for a list of stars, by ID."""
    from .catalogs import _http

    out: dict[int, dict] = {}
    for i in range(0, len(tics), 200):
        req = {"service": "Mast.Catalogs.Filtered.Tic", "format": "json", "pagesize": 5000, "page": 1,
               "params": {"columns": "ID,ra,dec,Tmag,Teff,rad,mass", "filters": [{"paramName": "ID", "values": [str(t) for t in tics[i:i + 200]]}]}}
        r = _http("https://mast.stsci.edu/api/v0/invoke", data={"request": json.dumps(req)}, timeout=180)
        for x in r.json().get("data", []):
            out[int(x["ID"])] = x
    return out


def cmd_validate_stress(args):
    """Run the whole stress test on catalogued small planets and retired false positives, using the catalogued ephemerides.

    The question is how often each kind comes out SURVIVES. Only stars with a single catalogued
    signal are used, in the brightness, depth and period range of the search.
    """
    import warnings
    from concurrent.futures import ProcessPoolExecutor, as_completed

    warnings.filterwarnings("ignore")
    from .catalogs import load_bulk
    from .targets import add_sectors

    out = Path(args.out)
    (out / "stress_validation").mkdir(parents=True, exist_ok=True)
    toi = load_bulk("toi")
    toi = toi[toi.groupby("tid")["tid"].transform("size") == 1]
    size = np.sqrt(toi["pl_trandep"] * 1e-6) * toi["st_rad"] * 109.2
    keep = (toi["st_tmag"].between(args.tmin, args.tmax) & toi["pl_orbper"].between(0.5, args.max_period) & toi["pl_trandep"].between(150, 5000)
            & (size < args.max_rearth) & toi["pl_tranmid"].notna() & toi["pl_trandurh"].notna())
    toi = toi[keep].assign(size_rearth=size[keep])
    kinds = {"planet": toi[toi["tfopwg_disp"].isin(["CP", "KP"])], "false positive": toi[toi["tfopwg_disp"] == "FP"]}
    picked = []
    for kind, d in kinds.items():
        d = d.rename(columns={"tid": "tic"})
        d = add_sectors(d.sample(n=min(len(d), 4 * args.n), random_state=args.seed))
        d = d[d["n_sectors"].between(3, 8)].head(args.n)
        picked.append(d.assign(kind=kind))
        print(f"{kind}: {len(kinds[kind])} in range, {len(d)} taken", flush=True)
    df = pd.concat(picked, ignore_index=True)
    try:
        tic = _tic_rows([int(t) for t in df["tic"]])
    except Exception as exc:  # noqa: BLE001
        print(f"TESS Input Catalog lookup failed ({exc!r}); radii from the TOI table, masses from Gaia"); tic = {}
    done = {}
    summary = out / "validation_stress.csv"
    if summary.exists() and not args.redo:
        done = {int(r["tic"]): r for r in pd.read_csv(summary).to_dict("records") if isinstance(r.get("verdict"), str)}
    jobs = []
    for r in df.to_dict("records"):
        if int(r["tic"]) in done:
            continue
        t = tic.get(int(r["tic"]), {})
        cand = dict(tic=int(r["tic"]), ra=float(r["ra"]), dec=float(r["dec"]), period=float(r["pl_orbper"]), t0=float(r["pl_tranmid"]) - 2457000.0,
                    duration=float(r["pl_trandurh"]) / 24.0, depth_ppm=float(r["pl_trandep"]), sectors=list(r["sectors"]))
        star = dict(tic=cand["tic"], ra=cand["ra"], dec=cand["dec"], tmag=r["st_tmag"], teff=t.get("Teff"), rad=t.get("rad") or r["st_rad"], mass=t.get("mass"))
        jobs.append((cand, star, str(out / "stress_validation"), args.fpp_runs, False))
    print(f"{len(jobs)} stress tests to run with {args.workers} at a time ({len(done)} already done)", flush=True)
    info = {int(r["tic"]): r for r in df.to_dict("records")}
    rows = list(done.values())

    def flush():
        pd.DataFrame(rows).to_csv(summary, index=False)

    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        for fut in as_completed([pool.submit(_stress_one, j) for j in jobs]):
            r = fut.result()
            i = info[int(r["tic"])]
            row = dict(tic=int(r["tic"]), kind=i["kind"], name=f"TOI-{i['toi']}", disp=i["tfopwg_disp"], tmag=i["st_tmag"], period=i["pl_orbper"],
                       depth_ppm=i["pl_trandep"], size_rearth=round(float(i["size_rearth"]), 2), n_sectors=i["n_sectors"])
            if "error" in r:
                row.update(verdict=None, error=r["error"])
            else:
                v = r["verdict"]
                row.update(verdict=v["label"], failed=" ".join(v["failed"]), fpp=v["fpp"], n_cautions=len(v["cautions"]),
                           cautions=" | ".join(c[:90] for c in v["cautions"]))
            rows.append(row)
            flush()
            print(f"  {row['name']} ({row['kind']}): {row.get('verdict') or 'FAILED: ' + str(row.get('error'))[:120]}", flush=True)
    res = pd.DataFrame(rows)
    for kind in ("planet", "false positive"):
        d = res[res["kind"] == kind]
        print(f"{kind}: {len(d)} tested -> {d['verdict'].value_counts(dropna=False).to_dict()}")


def _stress_one(job: tuple) -> dict:
    """One candidate's stress test, start to finish, in a worker process. Returns only the small summary."""
    import warnings

    warnings.filterwarnings("ignore")
    from . import stress

    cand, star, out_dir, fpp_runs, refresh = job
    tic = int(cand["tic"])
    saved = Path(out_dir) / f"TIC{tic}.json"
    try:
        if refresh:
            if not saved.exists():
                return dict(tic=tic, error=f"no saved measurements at {saved}")
            res = stress.refresh(saved)
            paths = dict(md=saved.with_suffix(".md"), png=saved.with_suffix(".png") if saved.with_suffix(".png").exists() else None)
        else:
            res = stress.stress_test(cand, star, fpp_runs=fpp_runs, log=lambda *a, **k: None)
            paths = stress.save(res, Path(out_dir))
    except Exception as exc:  # noqa: BLE001 - one candidate must not stop the others
        return dict(tic=tic, error=repr(exc)[:300])
    v = res["verdict"]
    return dict(tic=tic, verdict=v, errors=res["errors"], period=res["ephemeris"]["period"],
                md=str(paths["md"]), png=str(paths["png"]) if paths["png"] else None)


def cmd_stress(args):
    """Deep checks on candidates the search produced (or on any star, given an ephemeris)."""
    out = Path(args.out)
    cands = json.loads((out / "candidates.json").read_text()) if (out / "candidates.json").exists() else []
    by_tic = {int(c["tic"]): c for c in cands}
    tics = args.tic or [int(c["tic"]) for c in cands if c.get("status") == "new" and (args.redo or args.refresh or not c.get("stress"))]
    if not tics:
        sys.exit(f"no candidates to test: give --tic, or run `newstars vet` so that {out}/candidates.json exists (--redo repeats finished ones)")
    jobs = []
    for tic in tics:
        cand = dict(by_tic.get(tic, {}))
        if args.period:
            cand.update(tic=tic, period=args.period, t0=args.t0, duration=args.duration / 24.0)
        if "period" not in cand:
            print(f"TIC {tic}: not in {out}/candidates.json; give --period, --t0 and --duration"); continue
        if args.sectors:
            cand["sectors"] = args.sectors
        star = {k: cand.get(k) for k in ("tic", "ra", "dec", "tmag", "teff", "rad", "mass")}
        if any(star[k] is None for k in ("ra", "dec")) or "sectors" not in cand:      # radius and mass are filled from Gaia if absent
            print(f"TIC {tic}: needs ra, dec and sectors (a candidates.json entry has them)"); continue
        cand.pop("stress", None)
        jobs.append((cand, star, str(out / "stress"), 0 if args.no_fpp else args.fpp_runs, args.refresh))
    print(f"{len(jobs)} candidates to stress-test with {args.workers} at a time", flush=True)
    n_searched = sum(1 for _ in open(out / "search.jsonl")) if (out / "search.jsonl").exists() else len(cands)
    summary = []

    def record(r: dict) -> None:
        tic = r["tic"]
        if "error" in r:
            print(f"TIC {tic}: FAILED TO RUN: {r['error']}", flush=True)
            return
        v = r["verdict"]
        print(f"TIC {tic}: {v['label']}" + (f" ({v['nature']})" if v["nature"] else ""))
        for label, key in (("why:    ", "reasons"), ("caution:", "cautions"), ("passes: ", "passed")):
            for line in v[key]:
                print(f"    {label} {line}")
        for e in r["errors"]:
            print(f"    problem: {e}")
        print(f"    report:  {r['md']}", flush=True)
        summary.append(dict(tic=tic, verdict=v["label"], nature=v["nature"], fpp=v["fpp"], failed=v["failed"],
                            period=r["period"], report=r["md"]))
        if tic in by_tic:
            by_tic[tic]["stress"] = dict(verdict=v["label"], nature=v["nature"], reasons=v["reasons"], cautions=v["cautions"],
                                         passed=v["passed"], fpp=v["fpp"], period=r["period"],
                                         report=f"stress/{Path(r['md']).name}",
                                         figure=f"stress/{Path(r['png']).name}" if r["png"] else None)
            (out / "candidates.json").write_text(json.dumps(cands, indent=1))
            _write_report(cands, n_searched, out)

    if args.workers > 1 and len(jobs) > 1:
        with ProcessPoolExecutor(max_workers=args.workers) as pool:
            for fut in as_completed([pool.submit(_stress_one, j) for j in jobs]):
                record(fut.result())
    else:
        for j in jobs:
            record(_stress_one(j))
    if summary:
        prev = {}
        f = out / "stress" / "summary.json"
        if f.exists():
            prev = {int(r["tic"]): r for r in json.loads(f.read_text())}
        prev.update({r["tic"]: r for r in summary})
        f.write_text(json.dumps(list(prev.values()), indent=1))
        tally = pd.Series([r["verdict"] for r in prev.values()]).value_counts().to_dict()
        print(f"stress test totals: {tally}", flush=True)


def main(argv=None):
    from . import code_fingerprint

    ap = argparse.ArgumentParser(prog="newstars", description=__doc__)
    sub = ap.add_subparsers(dest="cmd", required=True)

    p = sub.add_parser("targets", help="select uncatalogued dwarf stars in a sky box")
    p.add_argument("--ra", type=float); p.add_argument("--dec", type=float)
    p.add_argument("--ra-range", type=float, nargs=2, metavar=("MIN", "MAX"), help="large region instead of one box (MIN > MAX wraps through 0)")
    p.add_argument("--dec-range", type=float, nargs=2, metavar=("MIN", "MAX"))
    p.add_argument("--max-light-curves", type=int, default=0, help="cap on total star-sectors, which is what search time scales with")
    p.add_argument("--width", type=float, default=4.0, help="box width in degrees")
    p.add_argument("--height", type=float, default=None)
    p.add_argument("--tmin", type=float, default=10.5); p.add_argument("--tmax", type=float, default=13.5)
    p.add_argument("--min-sectors", type=int, default=2); p.add_argument("--max-stars", type=int, default=0)
    p.add_argument("--out", default="results/run/targets.csv"); p.set_defaults(func=cmd_targets)

    p = sub.add_parser("search", help="download and search every target")
    p.add_argument("--targets", default="results/run/targets.csv"); p.add_argument("--out", default="results/run/search.jsonl")
    p.add_argument("--workers", type=int, default=8)
    p.add_argument("--max-hours", type=float, default=0.0, help="stop cleanly after this long; a later run continues")
    p.add_argument("--invert", action="store_true", help="null test: search the light curves flipped upside down")
    p.add_argument("--sample", type=int, default=0, help="search only this many targets, drawn at random")
    p.add_argument("--seed", type=int, default=1)
    p.set_defaults(func=cmd_search)

    p = sub.add_parser("validate", help="blind test on known planets and known false positives")
    p.add_argument("--n", type=int, default=40); p.add_argument("--tmin", type=float, default=10.5)
    p.add_argument("--tmax", type=float, default=13.5); p.add_argument("--min-depth", type=float, default=2500.0)
    p.add_argument("--out", default="results/validation"); p.add_argument("--workers", type=int, default=8)
    p.set_defaults(func=cmd_validate)

    p = sub.add_parser("vet", help="cross-match candidates against known catalogs and draw vetting sheets")
    p.add_argument("--search", default="results/run/search.jsonl"); p.add_argument("--out", default="results/run")
    p.add_argument("--all-sheets", action="store_true", help="also plot candidates that turn out to be known")
    p.set_defaults(func=cmd_vet)

    p = sub.add_parser("inject", help="plant synthetic transits in real light curves and search them (completeness)")
    p.add_argument("--targets", nargs="+", required=True); p.add_argument("--out", default="results/injection/injections.jsonl")
    p.add_argument("--n", type=int, default=3000); p.add_argument("--workers", type=int, default=4); p.add_argument("--seed", type=int, default=1)
    p.add_argument("--rmin", type=float, default=1.0); p.add_argument("--rmax", type=float, default=10.0)
    p.add_argument("--pmin", type=float, default=0.6); p.add_argument("--pmax", type=float, default=25.0)
    p.set_defaults(func=cmd_inject)
    p = sub.add_parser("validate-stress", help="whole stress test on catalogued small planets and retired false positives")
    p.add_argument("--out", default="results/validation"); p.add_argument("--n", type=int, default=30, help="stars of each kind")
    p.add_argument("--tmin", type=float, default=10.5); p.add_argument("--tmax", type=float, default=13.5)
    p.add_argument("--max-period", type=float, default=15.0); p.add_argument("--max-rearth", type=float, default=5.0)
    p.add_argument("--fpp-runs", type=int, default=3); p.add_argument("--workers", type=int, default=3)
    p.add_argument("--seed", type=int, default=1); p.add_argument("--redo", action="store_true")
    p.set_defaults(func=cmd_validate_stress)
    p = sub.add_parser("validate-images", help="image-level stress tests on the validation sample (run `validate` first)")
    p.add_argument("--out", default="results/validation"); p.set_defaults(func=cmd_validate_images)

    p = sub.add_parser("stress", help="deep checks on candidates: pixel-level position, odd/even, transit shape, companion mass, FPP")
    p.add_argument("--out", default="results/run", help="run directory holding candidates.json; reports go to <out>/stress/")
    p.add_argument("--tic", type=int, nargs="*", help="TIC IDs to test (default: every candidate with status 'new')")
    p.add_argument("--period", type=float, help="override or supply the ephemeris: period in days")
    p.add_argument("--t0", type=float, help="mid-transit time, BTJD"); p.add_argument("--duration", type=float, help="transit duration, hours")
    p.add_argument("--sectors", type=int, nargs="*")
    p.add_argument("--fpp-runs", type=int, default=3, help="TRICERATOPS runs to average (needs the optional `deep` extra)")
    p.add_argument("--no-fpp", action="store_true")
    p.add_argument("--refresh", action="store_true", help="re-derive verdicts and reports from saved measurements only")
    p.add_argument("--redo", action="store_true", help="repeat candidates that already have a verdict")
    p.add_argument("--workers", type=int, default=1, help="candidates to test at once")
    p.set_defaults(func=cmd_stress)

    args = ap.parse_args(argv)
    print(f"newstars {args.cmd}, code {code_fingerprint()}", flush=True)
    args.func(args)


if __name__ == "__main__":
    sys.exit(main())
