"""Long free fits of the candidates: is the density test of the converged stage converged itself? (review, 29 Nov 2026)

    .venv/bin/python scripts/converged_free.py [workers]         # after scripts/converged_stage.py, under scripts/guarded.sh

The converged stage (scripts/converged_stage.py) runs both transit fits with 40 000 steps. The fits with the density prior
then hold a hundred or more autocorrelation times, but the free fits mix slowly along the degeneracy between impact
parameter and stellar density (autocorrelation times of 1000 to 2400 steps) and hold only 8 to 20. The free fit enters
the vetting in two places: the best free fit against the best fit with the prior (a failure if the latter is worse by
chi2 > 9), and the tension between the density of the free fit and the catalogue (a caution beyond 2 sigma). Here, for
each candidate of the survey and for the additional candidate, the free fit is repeated with NSTEPS_FREE steps and the
nominal seed, on the same light curve and with the same star as in the converged stage (the stellar parameters as filled
there), and both quantities are compared with those of the 40 000-step runs. Nothing else is run.

Writes results/validation/converged_free.json; finished candidates are kept when the run is restarted.
"""
from __future__ import annotations

import json
import os
import sys
import time
import warnings
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

warnings.filterwarnings("ignore")
sys.path.insert(0, str(Path(__file__).resolve().parent))

NSTEPS_FREE = int(os.environ.get("NEWSTARS_NSTEPS_FREE", "240000"))
OUT = Path("results/validation/converged_free.json")
SHAPE_DCHI2, DENSITY_SIGMA = 9.0, 2.0          # newstars.stress


def one(job: dict) -> dict:
    import warnings

    warnings.filterwarnings("ignore")
    import numpy as np

    from newstars import transitfit
    from newstars.pipeline import load_raw

    row, cand, star0 = job["row"], job["cand"], job["star"]
    rec = json.loads(Path(row["record"]).read_text())
    st = rec["star"]
    star = dict(star0, teff=st["teff"], rad=st["rad"], mass=st["mass"], rho_gaia=st.get("rho_gaia"))      # as stress_test fills it
    out = dict(tic=int(row["tic"]), field=row["field"], nsteps=NSTEPS_FREE)
    start = time.time()
    try:
        raws, _ = load_raw(int(cand["tic"]), cand["sectors"])
        lc = transitfit.masked_curve(raws, cand)
        free = transitfit.fit_transit(lc, cand, star, density_prior=False, seed=7, nsteps=NSTEPS_FREE)
        ff, fp = rec["fit_free"], rec["fit_prior"]
        if abs(free["rho_catalog"] / ff["rho_catalog"] - 1.0) > 1e-9:
            raise RuntimeError("the reference density differs from that of the converged stage: not the same star")
        tau = free["autocorr_steps"]
        worse_long, worse_40k = fp["chi2"] - free["chi2"], fp["chi2"] - ff["chi2"]
        out.update(tau=tau, ntau=(NSTEPS_FREE // 2) / tau if tau and np.isfinite(tau) else None, n_walkers_kept=free["n_walkers_kept"],
                   chi2=free["chi2"], rho=free["rho"], rho_catalog=free["rho_catalog"], b=free["b"],
                   rho_tension=free["rho_tension_sigma"], rho_tension_40k=ff["rho_tension_sigma"], tau_40k=ff["autocorr_steps"],
                   worse_by=worse_long, worse_by_40k=worse_40k,
                   density_failure=bool(worse_long > SHAPE_DCHI2), density_failure_40k=bool(worse_40k > SHAPE_DCHI2),
                   density_caution=bool(worse_long <= SHAPE_DCHI2 and free["rho_tension_sigma"] > DENSITY_SIGMA),
                   density_caution_40k=bool(worse_40k <= SHAPE_DCHI2 and ff["rho_tension_sigma"] > DENSITY_SIGMA))
    except Exception as exc:  # noqa: BLE001
        out.update(error=repr(exc)[:300])
    out["minutes"] = round((time.time() - start) / 60.0, 1)
    return out


if __name__ == "__main__":
    from converged_stage import survey_jobs

    workers = next((int(a) for a in sys.argv[1:] if a.isdigit()), 6)
    stage = [r for r in json.loads(Path("results/validation/converged.json").read_text())
             if r["group"] == "survey" and r["seed"] == 7 and r.get("verdict")]
    cands = {(j["field"], j["tic"]): j for j in survey_jobs()}
    rows = [r for r in json.loads(OUT.read_text()) if "error" not in r and r.get("nsteps") == NSTEPS_FREE] if OUT.exists() else []
    done = {(r["field"], r["tic"]) for r in rows}
    jobs = [dict(row=r, cand=cands[(r["field"], r["tic"])]["cand"], star=cands[(r["field"], r["tic"])]["star"])
            for r in stage if (r["field"], r["tic"]) not in done]
    print(f"== long free fits {time.strftime('%Y-%m-%d %H:%M:%S %Z')}: {len(stage)} candidates, {len(done)} done, {len(jobs)} to run, "
          f"{NSTEPS_FREE} steps, {workers} workers", flush=True)
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for fut in as_completed([pool.submit(one, j) for j in jobs]):
            r = fut.result()
            rows = [x for x in rows if (x["field"], x["tic"]) != (r["field"], r["tic"])] + [r]
            tmp = OUT.with_suffix(".tmp")
            tmp.write_text(json.dumps(sorted(rows, key=lambda x: (x["field"], x["tic"])), indent=1))
            tmp.replace(OUT)
            print(f"  TIC {r['tic']} ({r['minutes']} min): " + (f"tau {r['tau']:.0f} steps ({r['ntau']:.0f} kept; 40k run: {r['tau_40k']:.0f}), "
                  f"density tension {r['rho_tension']:.2f} (40k: {r['rho_tension_40k']:.2f}), prior fit worse by {r['worse_by']:.1f} (40k: {r['worse_by_40k']:.1f})"
                  if "error" not in r else "ERROR " + r["error"]), flush=True)
    print(f"== finished {time.strftime('%Y-%m-%d %H:%M:%S %Z')}", flush=True)
