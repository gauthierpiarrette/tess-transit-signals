"""TRICERATOPS with the catalogued neighbours kept, for every candidate that passes.

    .venv/bin/python scripts/fpp_neighbours.py results/sgc results/sgc_north results/sgc_south 8

In the second stage the neighbours are removed from the calculation once the difference images
place the signal on the target. For candidates whose image statistic is also reached at epochs
without a signal, that step carries no weight. The calculation is therefore repeated here with the
neighbours kept (`on_target=False`), with the light curve, the ephemeris, the duration, the stellar
parameters, the number of runs and the seed of the stored result, so that the two numbers differ
only by the neighbours. The last argument is the number of candidates treated at a time.
Writes results/validation/fpp_neighbours.json.
"""
from __future__ import annotations

import json
import sys
import warnings
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np

warnings.filterwarnings("ignore")


def one(job: tuple) -> list[dict]:
    from newstars import fpp as fpp_mod
    from newstars import transitfit
    from newstars.pipeline import load_raw

    c, r = job
    tic = int(c["tic"])
    raws, _ = load_raw(tic, c["sectors"])
    lc = transitfit.masked_curve(raws, c)
    eph, t14 = r["ephemeris"], r["fit_prior"]["t14_hours"]["median"] / 24.0
    gstar = (r.get("star") or {}).get("gaia") or {}
    rows = []
    for name, stored in (r.get("fpp") or {}).items():
        override = dict(stored.get("star_used") or {})
        if name == "Gaia star" and gstar.get("mass_flame") and gstar.get("radius_flame"):
            override["logg"] = 4.438 + np.log10(gstar["mass_flame"] / gstar["radius_flame"] ** 2)       # as in the second stage
        row = dict(tic=tic, variant=name, stored_fpp=stored.get("fpp"), stored_nfpp=stored.get("nfpp"), stored_on_target=stored.get("on_target"))
        try:
            res = fpp_mod.run(tic, c["sectors"], lc, eph["period"], eph["t0"], t14, star=override, on_target=False,
                              n_runs=int(stored.get("n_runs") or 3), seed=int(r.get("seed", 7)))
            top = sorted((res.get("scenarios") or {}).items(), key=lambda kv: -kv[1])[:4]
            row.update(fpp=res.get("fpp"), fpp_std=res.get("fpp_std"), nfpp=res.get("nfpp"), nfpp_std=res.get("nfpp_std"),
                       n_neighbours=res.get("n_neighbours_considered"), label=res.get("label"), top_scenarios=top)
        except Exception as exc:  # noqa: BLE001
            row["error"] = repr(exc)[:200]
        rows.append(row)
    return rows


if __name__ == "__main__":
    runs = [a for a in sys.argv[1:] if not a.isdigit()] or ["results/sgc", "results/sgc_north", "results/sgc_south"]
    workers = next((int(a) for a in sys.argv[1:] if a.isdigit()), 4)
    jobs = []
    for run in runs:
        for c in json.loads((Path(run) / "candidates.json").read_text()):
            if c.get("status") == "new" and (c.get("stress") or {}).get("verdict") == "SURVIVES":
                jobs.append((c, json.loads((Path(run) / "stress" / f"TIC{c['tic']}.json").read_text())))
    print(f"{len(jobs)} candidates, {workers} at a time", flush=True)
    out = []
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for fut in as_completed([pool.submit(one, j) for j in jobs]):
            rows = fut.result()
            out += rows
            for x in rows:
                print(f"TIC {x['tic']} ({x['variant']}): " + (f"FPP {x['fpp']:.3f} with {x['n_neighbours']} neighbours (NFPP {x['nfpp']:.3f}); {x['stored_fpp']:.3f} without them"
                                                                if "fpp" in x and x["fpp"] is not None else f"failed: {x.get('error')}"), flush=True)
            Path("results/validation/fpp_neighbours.json").write_text(json.dumps(out, indent=1))
    print("== finished", flush=True)
