"""Did the model of the neighbours succeed in every sector of the saved pixel test?

    .venv/bin/python scripts/pixel_template_check.py [workers]

Version 2 of scripts/pixel_injection.py fell back in silence on the template of the first version (neighbours included)
when the fit of the neighbouring stars raised an error, and still recorded the result as version 2 with a neighbour
share of zero. This script repeats, for every candidate and every sector, exactly the step that builds the template
(the same cutout from TESScut, the same neighbours, the same fit, which has no random element) and records what
happened: "no neighbours", "fitted" or "failed". It also compares the number of sectors fetched and the median neighbour
share with those stored in the saved results. Nothing is written to disk except
results/validation/pixel_template_check.json.
"""
from __future__ import annotations

import json
import sys
import warnings
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

warnings.filterwarnings("ignore")
sys.path.insert(0, str(Path(__file__).parent))
RUNS = (("results/sgc", ""), ("results/sgc_north", ""), ("results/sgc_south", "_C"), ("results/extra", "_X"))


def one(c: dict) -> dict:
    from newstars import pixels
    from newstars.catalogs import gaia_cone
    from pixel_injection import target_image

    ra, dec = c["ra"], c["dec"]
    gaia = gaia_cone(ra, dec, 1.6)
    gaia.attrs.update(ra=ra, dec=dec)
    seen = pixels.visible_neighbours(gaia, float(gaia.iloc[0]["phot_g_mean_mag"]))
    rows = {}
    for s in c["sectors"]:
        try:
            cut = pixels.fetch_cutout(ra, dec, s)
            if not cut:
                rows[int(s)] = dict(status="no cutout")
                continue
            _, _, _, share, status = target_image(cut, ra, dec, seen)
            rows[int(s)] = dict(status=status, share=share)
        except Exception as exc:  # noqa: BLE001
            rows[int(s)] = dict(status="no cutout: " + repr(exc)[:100])
    return dict(tic=int(c["tic"]), n_neighbours=len(seen), sectors=rows)


if __name__ == "__main__":
    workers = next((int(a) for a in sys.argv[1:] if a.isdigit()), 3)
    jobs, saved = [], {}
    for run, tag in RUNS:
        for x in json.loads(Path(f"results/validation/pixel_injection{tag}.json").read_text()):
            saved[int(x["tic"])] = x
        for c in json.loads((Path(run) / "candidates.json").read_text()):
            if c.get("status") == "new" and (c.get("stress") or {}).get("verdict") == "SURVIVES":
                jobs.append(c)
    out = Path("results/validation/pixel_template_check.json")
    results = []
    with ProcessPoolExecutor(workers) as pool:
        for res in pool.map(one, jobs):
            st = [v["status"] for v in res["sectors"].values()]
            used = [v["share"] for v in res["sectors"].values() if v["status"] in ("fitted", "no neighbours")]
            sv = saved.get(res["tic"], {})
            res.update(n_fitted=sum(x == "fitted" for x in st), n_no_neighbours=sum(x == "no neighbours" for x in st),
                       n_failed=sum(x.startswith("failed") for x in st), n_no_cutout=sum(x.startswith("no cutout") for x in st),
                       share_median=float(np.median(used)) if used else None,
                       saved_n_sectors=sv.get("n_sectors"), saved_share=sv.get("neighbour_share"), saved_version=sv.get("version"))
            results.append(res)
            out.write_text(json.dumps(results))
            print(f"TIC {res['tic']}: {len(st)} sectors, {res['n_neighbours']} neighbours | fitted {res['n_fitted']}, no neighbours {res['n_no_neighbours']}, "
                  f"FAILED {res['n_failed']}, no cutout {res['n_no_cutout']} | share now {res['share_median']}, saved {res['saved_share']} "
                  f"(saved run used {res['saved_n_sectors']} sectors)", flush=True)
    print("sectors in which the fit of the neighbours failed:", sum(r["n_failed"] for r in results), "of", sum(len(r["sectors"]) for r in results))
