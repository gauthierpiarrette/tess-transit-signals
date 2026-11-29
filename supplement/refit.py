"""Optional slow MCMC rerun with saved stellar properties; writes full posterior samples.

Run: python refit.py --tic 116156680 --steps 40000 --seed 7 --out refit_output
This does not rerun imaging, catalogue queries, population calibration or TRICERATOPS.
"""
import argparse
import json
from pathlib import Path
import sys

import numpy as np

BASE = Path(__file__).resolve().parent
sys.path.insert(0, str(BASE / "code/src"))
from newstars.lightcurve import parse_qlp
from newstars.transitfit import masked_curve, fit_transit


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--tic", type=int, choices=[116156680, 197831112], required=True)
    p.add_argument("--steps", type=int, default=40000)
    p.add_argument("--seed", type=int, default=7)
    p.add_argument("--out", type=Path, default=Path("refit_output"))
    a = p.parse_args()
    if a.steps < 100: p.error("--steps must be at least 100")
    c = json.loads((BASE / f"data/TIC{a.tic}/search_candidate.json").read_text())
    r = json.loads((BASE / f"data/TIC{a.tic}/fit_seed7.json").read_text())
    raws = [parse_qlp((BASE / f"raw/TIC{a.tic}/qlp_s{s:04d}.fits").read_bytes(), s) for s in c["sectors"]]
    lc = masked_curve(raws, c)
    a.out.mkdir(parents=True, exist_ok=True)
    for prior in [False, True]:
        label = "density_prior" if prior else "free_density"
        dest = a.out / f"TIC{a.tic}_{label}_seed{a.seed}"
        if dest.with_suffix(".json").exists() or dest.with_suffix(".npz").exists():
            raise FileExistsError(f"Choose another output directory: {dest}")
        fit = fit_transit(lc, c, r["star"], density_prior=prior, nwalkers=36, nsteps=a.steps, seed=a.seed)
        np.savez_compressed(dest.with_suffix(".npz"), posterior=fit.pop("chain"))
        fit.pop("data")
        dest.with_suffix(".json").write_text(json.dumps(fit, indent=2)+"\n")
        print(dest)


if __name__ == "__main__":
    main()
