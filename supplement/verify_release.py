"""Validate the frozen supplement and key cross-file scientific values offline."""
import hashlib
import json
import math
from pathlib import Path
import sys

BASE = Path(__file__).resolve().parent
sys.path.insert(0, str(BASE / "code/src"))
from newstars import code_fingerprint


def main():
    files = []
    for line in (BASE / "SHA256SUMS.txt").read_text().splitlines():
        expected, rel = line.split("  ", 1)
        path = BASE / rel
        assert path.is_file(), f"Missing {rel}"
        assert hashlib.sha256(path.read_bytes()).hexdigest() == expected, f"Hash mismatch: {rel}"
        files.append(rel)
    manifest = json.loads((BASE / "archive_manifest.json").read_text())["products"]
    assert len(manifest) == 21
    summary = json.loads((BASE / "derived/summary.json").read_text())
    assert {x["tic"] for x in summary} == {116156680, 197831112}
    context = json.loads((BASE / "survey_context.json").read_text())
    assert context["survey"]["released_tics"] == [116156680, 197831112]
    ab = context["fields_AB"]
    assert ab["nominal_vetted"] == ab["nominal_passing"] + ab["nominal_failing"]
    assert math.isclose(ab["expected_false_alarms"],
                        ab["nominal_failing"] * ab["inverted_passing"] /
                        (ab["inverted_vetted"] - ab["inverted_passing"]), rel_tol=1e-12)
    ranking = json.loads((BASE / "data/TIC197831112/archived_ranking.json").read_text())["signal"]
    c = context["field_C"]
    assert [c["inverted_controls_nominal_exceedances"], c["inverted_controls_with_Q"]] == ranking["south"]["many"]
    assert [c["inverted_controls_minimum_Q_exceedances"], c["inverted_controls_with_Q"]] == ranking["south"]["many_robust"]
    for s in summary:
        tic = s["tic"]
        record = json.loads((BASE / f"data/TIC{tic}/fit_seed7.json").read_text())
        cand = json.loads((BASE / f"data/TIC{tic}/search_candidate.json").read_text())
        fit = record["fit_prior"]
        assert s["period_days"] == fit["period"]
        assert s["epoch_btjd"] == fit["t0"]
        assert s["conditional_radius_earth"] == fit["rp_rearth"]
        assert s["source_fingerprint"] == record["code"] == code_fingerprint()
        assert s["reproduced_prior_n_points"] == fit["n_points"]
        assert math.isclose(s["reproduced_prior_chi2"], fit["chi2"], rel_tol=1e-7)
        assert math.isclose(s["conditional_radius_earth"]["median"],
                            fit["k"]["median"] * record["star"]["rad"] * 109.1, rel_tol=1e-12)
        assert s["search_n_transits"] == cand["n_transits"]
        assert sorted(x["sector"] for x in manifest if x["tic"] == tic and x["source"] == "QLP") == s["sectors"]
        rows = json.loads((BASE / f"derived/TIC{tic}_reduction_comparison.json").read_text())
        spoc = [r for r in rows if r["source"] != "QLP"]
        weight = sum(1/r["err_ppm"]**2 for r in spoc)
        depth = sum(r["depth_ppm"]/r["err_ppm"]**2 for r in spoc)/weight
        err = weight**-.5
        assert math.isclose(depth, s["spoc_depth_ppm"], rel_tol=1e-12)
        assert math.isclose(err, s["spoc_error_ppm"], rel_tol=1e-12)
        assert isinstance(s["gaia_dr3"], str) and len(s["gaia_dr3"]) == 19
    print(f"PASS: {len(files)} file hashes; 21 FITS products; two target parameter records; source fingerprint; depth combinations; survey-context consistency.")


if __name__ == "__main__":
    main()
