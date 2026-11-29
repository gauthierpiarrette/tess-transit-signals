"""Does every candidate that passes (or is ambiguous) have the measurements its disposition rests on?

    .venv/bin/python scripts/check_required.py [folders ...]

The vetting (newstars.stress.verdict) skips a test in silence when its measurement is missing, for example when the
transit fit raised an error: the candidate then gets neither a failure nor a flag for that test. The package is frozen
(its code fingerprint is stamped into every result), so this is checked from outside instead, on the saved results.

For every saved vetting record (results/**/stress*/TIC*.json) whose verdict is SURVIVES or DOUBTFUL, the record is
reported if a test was skipped in silence: the free fit or the fit with the density prior is missing (an error of the
transit fit), the transit template lacks its overall depth or the depth at phase 0.5, or the period is at most 4 d, the
phase curve that limits the mass of a companion could not be fitted, and the companion is not shown to be small (the
case in which the vetting raises a flag for longer periods but not for these). Failures that the vetting already turns
into a flag are not reported: no result from TRICERATOPS, no usable images, a sector that could not be used. A record
that passes with a skipped test would have been at least ambiguous; an ambiguous one could have been a false positive.
Prints one line per reported record and a count per folder; exit code 1 if a record that passes is reported, 2 if no
record was checked. Nothing is written to disk.
"""
from __future__ import annotations

import glob
import json
import sys
from collections import Counter
from pathlib import Path

from newstars.stress import GRAZING_PROB, STAR_MIN_RJUP
from newstars.transitfit import TIDAL_MAX_PERIOD


def verdict_of(r: dict) -> str | None:
    v = r.get("verdict")
    if isinstance(v, dict):
        v = v.get("label")
    return v if isinstance(v, str) else None


def mass_test_skipped(r: dict) -> bool:
    """Period of at most 4 d, no phase curve, and a companion not shown to be small: the vetting skipped the mass test."""
    fp = r.get("fit_prior") or {}
    rp_hi = fp.get("rp_rjup_upper95")
    small = rp_hi is not None and rp_hi < STAR_MIN_RJUP and fp.get("p_grazing", 1.0) <= GRAZING_PROB
    period = (r.get("ephemeris") or {}).get("period")
    return period is not None and period <= TIDAL_MAX_PERIOD and not (r.get("phase") or {}) and not small


def missing(r: dict) -> list[str]:
    out = []
    other = [e for e in (r.get("errors") or []) if not str(e).startswith(("TRICERATOPS", "sector "))]
    if other:
        out.append("errors: " + "; ".join(str(e)[:80] for e in other))
    for key in ("fit_free", "fit_prior"):
        if not r.get(key):
            out.append(key)
    tp = r.get("template") or {}
    if not tp.get("all"):
        out.append("template depth")
    if not tp.get("secondary"):
        out.append("depth at phase 0.5")
    if mass_test_skipped(r):
        out.append("companion mass (no phase curve at a period of 4 d or less)")
    return out


if __name__ == "__main__":
    folders = sys.argv[1:] or sorted({str(Path(f).parent) for f in glob.glob("results/**/stress*/TIC*.json", recursive=True)})
    bad, bad_pass, seen = 0, 0, Counter()
    for folder in folders:
        for f in sorted(Path(folder).glob("TIC*.json")):
            try:
                r = json.loads(f.read_text())
            except (OSError, ValueError):
                continue
            v = verdict_of(r)
            if v not in ("SURVIVES", "DOUBTFUL"):
                continue
            seen[(folder, v)] += 1
            gaps = missing(r)
            if gaps:
                bad += 1
                bad_pass += v == "SURVIVES"
                print(f"{f}: {v} with {', '.join(gaps)}")
    for (folder, v), n in sorted(seen.items()):
        print(f"  {folder}: {n} {v}")
    if not seen:
        print("no record with a verdict SURVIVES or DOUBTFUL was found: nothing was checked")
        sys.exit(2)
    print(f"records with a test skipped in silence: {bad}, of which {bad_pass} pass")
    sys.exit(1 if bad_pass else 0)
