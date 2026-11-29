"""Rebuild this note's tables and figures offline, without repeating MCMC or image analysis.

Run: python reproduce.py --out reproduced
The source FITS files, saved fits and frozen newstars code are read, never modified.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

import numpy as np

BASE = Path(__file__).resolve().parent
sys.path.insert(0, str(BASE / "code/src"))
sys.path.insert(0, str(BASE / "code/scripts"))
from newstars import code_fingerprint, transitfit
from newstars.lightcurve import parse_qlp, prepare
from independent_reductions import combined, depth_at


def dump(path, data):
    path.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")


def spoc_arrays(path):
    from astropy.io import fits
    from scipy.ndimage import median_filter

    with fits.open(path, memmap=False) as h:
        d = h[1].data
        t, f, q = np.array(d["TIME"], float), np.array(d["PDCSAP_FLUX"], float), np.array(d["QUALITY"])
    good = np.isfinite(t) & np.isfinite(f) & (q == 0)
    t, f = t[good], f[good] / np.nanmedian(f[good])
    cad = float(np.median(np.diff(t)))
    trend, keep = np.ones_like(f), np.ones(len(t), bool)
    for seg in np.split(np.arange(len(t)), np.flatnonzero(np.diff(t) > 0.5) + 1):
        if len(seg) > 10:
            trend[seg] = median_filter(f[seg], size=int(round(1 / cad)) | 1, mode="nearest")
        keep[seg[(t[seg] - t[seg[0]] < .5) | (t[seg[-1]] - t[seg] < .5)]] = False
    return t[keep], (f / trend)[keep]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=Path("reproduced"))
    args = parser.parse_args()
    out = args.out.resolve()
    out.mkdir(parents=True, exist_ok=True)
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    matplotlib.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False,
                               "pdf.fonttype": 42, "savefig.bbox": "tight"})
    manifest = json.loads((BASE / "archive_manifest.json").read_text())["products"]
    for p in manifest:
        assert hashlib.sha256((BASE / p["path"]).read_bytes()).hexdigest() == p["sha256"], p["path"]
    fig, axes = plt.subplots(2, 2, figsize=(7, 6.8), gridspec_kw={"hspace": .44, "wspace": .32})
    summaries = []
    for col, tic in enumerate([116156680, 197831112]):
        folder = BASE / f"data/TIC{tic}"
        c = json.loads((folder / "search_candidate.json").read_text())
        rec = json.loads((folder / "fit_seed7.json").read_text())
        assert code_fingerprint() == rec["code"], "Source fingerprint differs from archived fit."
        fp, b = rec["fit_prior"], rec["fit_prior"]["best"]
        products = [p for p in manifest if p["tic"] == tic]
        raws = [parse_qlp((BASE / p["path"]).read_bytes(), p["sector"]) for p in products if p["source"] == "QLP"]
        assert sorted(r["sector"] for r in raws) == c["sectors"]
        lc = transitfit.masked_curve(raws, c)
        data = transitfit.TransitData.near_transit(lc, c["period"], c["t0"], c["duration"], beta=fp["beta"])
        model = data.model(**b)
        chi2 = float(np.sum(((data.f - model) / data.e) ** 2))
        assert len(data.t) == fp["n_points"], (tic, len(data.t), fp["n_points"])
        assert np.isclose(chi2, fp["chi2"], rtol=1e-7), (tic, chi2, fp["chi2"])
        np.savetxt(out / f"TIC{tic}_masked_lightcurve.csv", np.column_stack([lc.t, lc.f, lc.e, lc.sector, lc.dt]),
                   delimiter=",", header="time_btjd,normalized_flux,sector_scatter,sector,exposure_days", comments="")
        phase = ((lc.t - b["t0"] + .5 * b["period"]) % b["period"] - .5 * b["period"]) * 24
        half, width = 3 * fp["t14_hours"]["median"], fp["t14_hours"]["median"] / 7
        edges = np.arange(-half, half + width, width)
        points = []
        for left, right in zip(edges[:-1], edges[1:]):
            m = (phase >= left) & (phase < right)
            if m.sum() >= 4:
                w = 1 / (lc.e[m] * 1e6) ** 2
                points.append([.5 * (left + right), float(np.sum(w * (lc.f[m] - 1) * 1e6) / w.sum()),
                               float(1 / np.sqrt(w.sum())), int(m.sum())])
        points = np.array(points)
        np.savetxt(out / f"TIC{tic}_phase_bins.csv", points, delimiter=",", header="hours,relative_flux_ppm,formal_error_ppm,n_points", comments="")
        ax = axes[0, col]
        m = np.abs(phase) < half
        ax.scatter(phase[m], (lc.f[m] - 1) * 1e6, s=3, color="#B4BDC5", alpha=.35, rasterized=True)
        ax.errorbar(*points[:, :3].T, fmt="o", ms=3, color="#173B51", elinewidth=.7)
        grid = np.linspace(-half, half, 801)
        grid_data = transitfit.TransitData(grid / 24 + b["t0"], np.ones(len(grid)), np.ones(len(grid)), np.full(len(grid), 10/1440))
        curve = (grid_data.model(**b) - 1) * 1e6
        ax.plot(grid, curve, color="#B64338", lw=1.4)
        np.savetxt(out / f"TIC{tic}_display_model.csv", np.column_stack([grid, curve]), delimiter=",", header="hours,relative_flux_ppm_10min", comments="")
        ax.axhline(0, color=".5", lw=.5)
        ax.set(xlim=(-half, half), ylim=(-8000, 7000), xlabel="Hours from fitted mid-transit", ylabel="Relative flux (ppm)", title=f"TIC {tic}\nFold P = {b['period']:.7f} d")
        qlp = prepare(raws)
        rows = []
        for p in products:
            if p["source"] == "QLP":
                sel = qlp.sector == p["sector"]
                t, f = qlp.t[sel], qlp.f[sel]
            else:
                t, f = spoc_arrays(BASE / p["path"])
            dep, err, n = depth_at(t, f, b["period"], b["t0"], fp["t14_hours"]["median"] / 24)
            rows.append(dict(tic=tic, source=p["source"], sector=p["sector"], depth_ppm=dep*1e6, err_ppm=err*1e6, n_points=n))
        dump(out / f"TIC{tic}_reduction_comparison.json", rows)
        ax = axes[1, col]
        for source, offset, color, marker in [("QLP", -.13, "#173B51", "o"), ("SPOC", .13, "#B64338", "s")]:
            selected = [r for r in rows if (r["source"] == "QLP") == (source == "QLP")]
            xs = [c["sectors"].index(r["sector"]) + offset for r in selected]
            label = "TESS-SPOC" if source == "SPOC" else source
            ax.errorbar(xs, [r["depth_ppm"] for r in selected], yerr=[r["err_ppm"] for r in selected], fmt=marker, color=color, label=label, ms=4, elinewidth=.8)
        ax.axhline(0, color=".5", lw=.5)
        ax.set(xticks=range(len(c["sectors"])), xticklabels=[str(s) for s in c["sectors"]], xlabel="TESS sector", ylabel="Fixed-ephemeris depth (ppm)", title="Separate reductions of TESS data")
        ax.legend(frameon=False, fontsize=8)
        ds, es = combined(rows, True); dq, eq = combined(rows, False)
        ff = rec["fit_free"]
        summaries.append(dict(tic=tic, gaia_dr3=c["novelty"]["gaia"]["gaia_id"], ra_deg=c["ra"], dec_deg=c["dec"],
                              tmag=c["tmag"], teff_K=c["teff"], radius_solar=rec["star"]["rad"], mass_solar=rec["star"]["mass"],
                              distance_pc=c["dist"], sectors=c["sectors"], search_snr=c["snr"], search_n_transits=c["n_transits"],
                              period_days=fp["period"], epoch_btjd=fp["t0"], epoch_bjd_tdb=fp["t0"]["median"]+2457000,
                              duration_hours=fp["t14_hours"], radius_ratio=fp["k"], nominal_k_squared_ppm=fp["depth_ppm"],
                              conditional_radius_earth=fp["rp_rearth"], prior_rho_solar=fp["rho_catalog"], prior_ln_sigma=fp["rho_catalog_ln_sigma"],
                              spoc_depth_ppm=ds, spoc_error_ppm=es, spoc_depth_over_error=ds/es,
                              qlp_matched_depth_ppm=dq, qlp_matched_error_ppm=eq,
                              spoc_sectors=sorted(r["sector"] for r in rows if r["source"] != "QLP"),
                              reproduced_prior_chi2=chi2, reproduced_prior_n_points=len(data.t),
                              prior_tau_steps=fp["autocorr_steps"], prior_postburn_tau=20000/fp["autocorr_steps"],
                              free_tau_steps=ff["autocorr_steps"], free_postburn_tau=20000/ff["autocorr_steps"],
                              odd_even_sigma=rec["template"]["odd_even_sigma"], secondary=rec["template"]["secondary"],
                              offset_arcsec=rec["localisation"]["offset_arcsec"], offset_error_arcsec=rec["localisation"]["offset_err"],
                              aperture_ratio=c["aperture_ratio"], aperture_difference_sigma=c["aperture_sigma"],
                              source_fingerprint=rec["code"]))
    fig.savefig(out / "photometry.pdf")
    fig.savefig(out / "photometry.png", dpi=160)
    plt.close(fig)
    dump(out / "summary.json", summaries)
    # Numerical table source used by report.tex. The intervals below are the saved marginal 16th/84th percentiles.
    def val(d, n):
        return f"${d['median']:.{n}f}^{{+{d['plus']:.{n}f}}}_{{-{d['minus']:.{n}f}}}$"
    a, b = summaries
    rows = [
        ("RA (deg; TIC)", f"{a['ra_deg']:.7f}", f"{b['ra_deg']:.7f}"),
        ("Dec (deg; TIC)", f"${a['dec_deg']:.7f}$", f"${b['dec_deg']:.7f}$"),
        ("TESS magnitude", f"{a['tmag']:.3f}", f"{b['tmag']:.3f}"),
        ("Adopted $R_\\star$ ($R_\\odot$)", f"{a['radius_solar']:.3f}", f"{b['radius_solar']:.3f}"),
        ("Adopted $M_\\star$ ($M_\\odot$)", f"{a['mass_solar']:.3f}", f"{b['mass_solar']:.3f}"),
        ("Period (days)", val(a['period_days'],7), val(b['period_days'],7)),
        ("Mid-transit epoch (BTJD)", val(a['epoch_btjd'],5), val(b['epoch_btjd'],5)),
        ("Approx. duration $T_{14}$ (hours)", val(a['duration_hours'],2), val(b['duration_hours'],2)),
        ("$R_\\mathrm{p}/R_\\star$", val(a['radius_ratio'],4), val(b['radius_ratio'],4)),
        ("$k^2$ (ppm)", val(a['nominal_k_squared_ppm'],0), val(b['nominal_k_squared_ppm'],0)),
        ("Conditional $R_\\mathrm{p}$ ($R_\\oplus$)", val(a['conditional_radius_earth'],2), val(b['conditional_radius_earth'],2)),
        ("Search S/N; events", f"{a['search_snr']:.1f}; {a['search_n_transits']}", f"{b['search_snr']:.1f}; {b['search_n_transits']}"),
        ("TESS-SPOC depth (ppm)", f"${a['spoc_depth_ppm']:.0f} \\pm {a['spoc_error_ppm']:.0f}$", f"${b['spoc_depth_ppm']:.0f} \\pm {b['spoc_error_ppm']:.0f}$"),
        ("TESS-SPOC depth / error", f"{a['spoc_depth_over_error']:.1f}", f"{b['spoc_depth_over_error']:.1f}"),
    ]
    table = r"\begin{tabular}{@{}lcc@{}}\toprule Quantity & TIC 116156680 & TIC 197831112 \\ \midrule" + "\n"
    table += "\n".join(" & ".join(row) + r" \\" for row in rows)
    table += "\n" + r"\bottomrule\end{tabular}" + "\n"
    (out / "parameters.tex").write_text(table)
    print(json.dumps({"source_fingerprint":code_fingerprint(), "raw_files_verified":len(manifest), "fits_reproduced":[{"tic":r["tic"],"n_points":r["reproduced_prior_n_points"],"chi2":r["reproduced_prior_chi2"],"spoc_snr":r["spoc_depth_over_error"]} for r in summaries]}, indent=2))


if __name__ == "__main__":
    main()
