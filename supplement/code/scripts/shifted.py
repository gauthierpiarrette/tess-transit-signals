"""Time-shifted copies of the data, for a null test that keeps the sign of the systematics.

The inverted search (`newstars search --invert`) turns dips into brightenings, and with them the
systematics: a ramp that dims the star becomes one that brightens it. This module gives a second
null. Every uninterrupted run of sectors of a star (sectors with consecutive numbers) is moved in
time by its own random amount, the same for its light curves and for its image cutouts:

    t' = t + 30 d x k + u,     u uniform in [0, 30 d),  k = 0, 1, 2, ... the rank of the run

A real periodic signal stays periodic inside a run but loses its common ephemeris between runs,
so a planet that needs several seasons to be detected is no longer found. Noise and systematics
are untouched inside a run, sign included, and so are systematics tied to the orbit of the
spacecraft, which stay coherent from one sector to the next within a run. The term 30 d x k only
makes sure that two runs never overlap. This follows the "scrambling" of observing seasons used
for the Kepler DR25 catalogue (Thompson et al. 2018), with shifts in place of a permutation
because most of our stars have only two to four runs.

The shift of a sector depends only on the star and on the list of sectors in which it fell on a
detector (the target lists), so the search, the vetting and the tests of the detections all see
the same shifted data. Nothing in the package is changed: `install()` replaces the two functions
that read data, in this process and in the workers forked from it.

    NEWSTARS_SHIFT_STEP=0   sets every shift to zero (a check that the wrapper changes nothing else)
"""
from __future__ import annotations

import json
import os
from pathlib import Path

import numpy as np

STEP = float(os.environ.get("NEWSTARS_SHIFT_STEP", "30.0"))       # days
SEED = 20261127
TARGET_FILES = ("results/sgc/targets.csv", "results/sgc_north/targets.csv", "results/sgc_south/targets.csv")
CURRENT = {"tic": None}          # the star whose light curves were read last in this process: its cutouts get the same shifts
_SECTORS: dict[int, list[int]] | None = None


def registry() -> dict[int, list[int]]:
    """Star -> the sectors in which it fell on a detector, from the target lists."""
    global _SECTORS
    if _SECTORS is None:
        import pandas as pd

        _SECTORS = {}
        for f in TARGET_FILES:
            if Path(f).exists():
                t = pd.read_csv(f, usecols=["tic", "sectors"])
                for tic, s in zip(t["tic"], t["sectors"]):
                    _SECTORS[int(tic)] = sorted(int(x) for x in json.loads(s))
    return _SECTORS


def runs_of(sectors: list[int]) -> list[list[int]]:
    """Runs of consecutive sector numbers: [3, 4, 30, 97, 98] -> [[3, 4], [30], [97, 98]]."""
    out: list[list[int]] = []
    for s in sorted(set(int(x) for x in sectors)):
        if out and s == out[-1][-1] + 1:
            out[-1].append(s)
        else:
            out.append([s])
    return out


def offsets(tic: int, extra: list[int] | None = None) -> dict[int, float]:
    """Sector -> days added to its time stamps, for one star."""
    secs = registry().get(int(tic))
    if secs is None:
        raise KeyError(f"TIC {tic} is in none of the target lists {TARGET_FILES}")
    if extra and not set(int(x) for x in extra) <= set(secs):
        raise KeyError(f"TIC {tic}: sectors {sorted(set(extra) - set(secs))} are not in its target list")
    out = {}
    for k, run in enumerate(runs_of(secs)):
        u = float(np.random.default_rng([SEED, int(tic), run[0]]).uniform(0.0, 1.0))
        for s in run:
            out[s] = STEP * (k + u)
    return out


def install():
    """Replace the readers of light curves and of image cutouts by versions that shift the time stamps. Returns the new `load_raw`."""
    from newstars import pipeline, pixels, stress

    if getattr(pipeline.load_raw, "_shifted", False):
        return pipeline.load_raw
    read_raw, read_cut = pipeline.load_raw, pixels.fetch_cutout

    def load_raw(tic, sectors, threads=4):
        raws, failures = read_raw(tic, sectors, threads)
        off = offsets(tic, [int(r["sector"]) for r in raws])
        for raw in raws:
            raw["t"] = raw["t"] + off[int(raw["sector"])]
        CURRENT["tic"] = int(tic)
        return raws, failures

    def fetch_cutout(ra, dec, sector, size=15, retries=3, invert=False):
        cut = read_cut(ra, dec, sector, size=size, retries=retries, invert=invert)
        if cut is not None:
            if CURRENT["tic"] is None:
                raise RuntimeError("a cutout was read before any light curve: the star is not known")
            cut["t"] = cut["t"] + offsets(CURRENT["tic"], [int(sector)])[int(sector)]
        return cut

    load_raw._shifted = True
    pipeline.load_raw = stress.load_raw = load_raw
    pixels.fetch_cutout = fetch_cutout
    return load_raw


def real_signals(runs=("results/sgc", "results/sgc_north", "results/sgc_south")) -> dict[int, float]:
    """Star -> period of the threshold-crossing event that the search of the real data found on it (any class).

    A signal that is strong inside one run of sectors is found in the shifted data as well, at the same
    period. Such a detection is the real signal again and not a false alarm of the shifted search.
    """
    out: dict[int, float] = {}
    for run in runs:
        f = Path(run) / "search.jsonl"
        if not f.exists():
            continue
        with f.open() as fh:
            for line in fh:
                if '"disposition": "LOW"' in line or '"period"' not in line:
                    continue
                try:
                    r = json.loads(line)
                except json.JSONDecodeError:
                    continue
                if r.get("period") and r.get("disposition") not in (None, "LOW", "NODATA", "ERROR"):
                    out[int(r["tic"])] = float(r["period"])
    return out
