PRELIMINARY TRANSIT SIGNALS: TIC 116156680 AND TIC 197831112
Gauthier Piarrette | University of Colorado Boulder
Contact: gauthier.piarrette@colorado.edu
Version 1.1 | prepared 30 November 2026
Report DOI: 10.5281/zenodo.24666130
Record: https://zenodo.org/records/24666130

AUTHOR STATUS
The author is a CU Boulder graduate student. This work was carried out
independently, in the author's own time, without funding or university supervision.

STATUS
These are unvalidated transit-like signals. Neither is a confirmed planet.
This deposit is a preliminary report and has not been peer reviewed. Read the
limitations in the report before using an automated label or fitted radius.

WHAT IS INCLUDED
raw/                         13 QLP and 8 TESS-SPOC public FITS light curves.
archive_manifest.json        Archive URIs, retrieval time, file sizes and hashes.
data/TIC*/search_candidate   Selected original search records.
data/TIC*/fit_seed{7,1}      Saved 40,000-step fits and associated diagnostics.
data/TIC*/archived_checks    Selected earlier validation/check records.
data/TIC*/archived_ranking   Selected internal survey-ranking summaries.
data/TIC*/sampling_diagnostics  Saved chain-length/autocorrelation summaries.
catalogue_status.json        ExoFOP status refreshed on 29 November 2026.
survey_context.json          Selection and relevant control counts with provenance.
derived/summary.json         Parameters and recalculated reduction comparison.
derived/*csv                Masked light curves, plotted bins and model curves.
derived/*comparison.json    Recalculated per-sector QLP and TESS-SPOC depths.
derived/photometry.pdf      Figure 1, regenerated from the included FITS files.
code/src/newstars/          Frozen original analysis implementation.
code/scripts/               Selected original diagnostic implementations.
code/tests/                 Existing offline synthetic-data tests.
environment.json            Environment used to prepare this release.
source_provenance.json      Snapshot time and original-source hashes.
report.tex                  Report source; requires generated derived/ assets.
reproduce.py                Offline reproduction of displayed photometry/tables.
refit.py                    Optional slow rerun, saving new posterior samples.
verify_release.py           File integrity and scientific consistency checks.
SHA256SUMS.txt              SHA-256 hashes of all supplied supplement files.
LICENSE.txt                 Licensing of original text/data and third-party data.
code/LICENSE.txt            MIT license for original project source code.

QUICK REPRODUCTION
The pinned dependencies require Python 3.12 or later; Python 3.13 is the tested
reference environment. Exact preparation-environment versions are in
environment.json; the historically used full environment was not independently
captured. The frozen code/pyproject.toml permits Python 3.11 with compatible
unpinned dependencies; it does not describe this release's newer dependency pins.
No credentials are needed. In a new environment, from this directory:

    python -m pip install -r requirements-reproduce.txt
    python verify_release.py
    python reproduce.py --out reproduced
    PYTHONPATH=code/src python -m pytest code/tests -q

Use your platform's equivalent of PYTHONPATH if not using a POSIX shell.
The first Matplotlib invocation may create a font cache. Set MPLCONFIGDIR to a
writable directory if needed. Reproduction reads the supplied FITS files without
network access and writes only to the chosen output directory.

The reproduction verifies all 21 FITS hashes and the analysis source fingerprint,
reconstructs the masked fit data and checks point counts and chi-squared against
the saved density-prior fits. It recalculates the reduction comparison at the
current saved maximum-posterior ephemerides; older archived comparison outputs
used slightly different ephemerides and are retained for provenance only.

ARCHIVE FILE INTEGRITY
All eight supplied TESS-SPOC files have FITS CHECKSUM values that fail Astropy's
verification in the LIGHTCURVE and APERTURE extensions; DATASUM is absent.
Fresh downloads from the recorded MAST URLs on 29 November 2026 were byte-for-
byte identical and showed the same warnings. The archive bytes are preserved,
including those headers. Use the supplied SHA-256 hashes to verify this copy;
they establish byte identity, not independent scientific validation of the data.

The supplied derived/ directory is the reference output. Numerical CSV and JSON
outputs should agree in the pinned environment. Plot binary hashes can differ
with rendering libraries, fonts or creation timestamps. Compare numerical data,
not the byte identity of a regenerated figure.

REBUILD THE REPORT
Requires a LaTeX installation providing the packages listed in report.tex.
The bundled derived/ files permit a PDF build without rerunning computations:

    pdflatex -interaction=nonstopmode -halt-on-error report.tex
    pdflatex -interaction=nonstopmode -halt-on-error report.tex

OPTIONAL MCMC RERUN
This can take tens of minutes or longer per target. It is not part of the quick
reproduction and was not repeated during preparation of the public note:

    python refit.py --tic 116156680 --steps 40000 --seed 7 --out refit_output
    python refit.py --tic 197831112 --steps 40000 --seed 7 --out refit_output

The output NPZ contains flattened post-burn-in, thinned posterior samples.
Column order: t0 (BTJD), period (days), k, b, ln(rho/rho_solar), u1, u2.
This retains the original sampler and summary logic. Additional sampling and
diagnostics may be needed; the free-density fits were not shown to converge.
The script refuses to overwrite existing fit outputs. It does not compute FPP,
download pixel cutouts, repeat the survey, or make a discovery claim.

INTERPRETATION AND IMPORTANT LIMITS
- This focused release presents two signals from the 16 retained after vetting
  in a search of 250,381 stars. Recurrence and source-location checks informed
  further assessment. The selection criteria were developed after inspecting
  the data and do not establish calibrated planet probabilities.
- The survey's conditional model estimates about two false alarms among seven
  passing candidates in fields A and B (95% upper estimate 6.7). For the field-C
  target TIC 197831112, 8/169 inverted controls reach its nominal Q and 9/169
  reach Q_min over the tested durations. These are not planet probabilities.
  The assumptions, counts and source hashes are recorded in survey_context.json;
  the full survey and control population are not reproduced in this release.
- Report parameters use seed 7 with the stellar-density prior. Seed 1 is a
  consistency comparison. The small-radius intervals fix the host radius and
  omit dilution and stellar-radius uncertainties. They do not exclude all
  stellar or brown-dwarf explanations.
- BTJD means BJD_TDB minus 2457000. Never treat it as UTC. Epoch-period covariance
  is not preserved in the saved summaries; obtain a joint posterior before
  assigning precise uncertainties to future transit windows.
- The saved duration summaries approximate sin(i) as 1 in the circular-orbit
  formula T14 = (P/pi) asin(sqrt((1+k)^2-b^2)/(a/Rstar)). The batman light-curve
  model itself uses the fitted inclination. At the density-prior marginal
  medians the omitted 1/sin(i) factor changes this geometric duration by about
  0.005% and 0.032%, respectively; these are not recalculated posterior intervals.
- Gaia source IDs are strings. Preserve all digits; do not convert them through
  floating-point spreadsheet cells. Coordinates are catalogue values, not
  proper-motion-corrected observing coordinates.
- "SURVIVES", "PC", "new" and numerical tiers in historical JSON are internal
  software labels. They are not official catalog designations or calibrated
  probabilities. The original labels are preserved for traceability. Some
  automated prose overstates what conditional radii exclude;
  the report's qualified interpretation takes precedence.
- Historical TRICERATOPS outputs depend on modeling choices and do not validate
  these signals. They must not be read as a measured probability of a planet.
- The archived checks include results from different processing stages. Their
  own stored ephemerides, seeds, versions and source names identify their scope.
  The report explicitly distinguishes the refreshed photometric comparison
  from earlier image injections and recurrence checks.
- Historical Gaia-check centroid offsets are not the updated image offsets
  reported from fit_seed7.json. Older and current values are retained with their
  source records; do not combine them as independent or same-stage measurements.
- For TIC 197831112, the sector-2 image centroid is 2.7 arcsec from Gaia DR3
  4729658805724520192 and 24.9 arcsec from the target. The combined eight-sector
  source fit favors the target over that neighbor by delta chi-squared = 95.4.
  This comparison is not a calibrated localization probability. The combined
  centroid uncertainty includes inter-sector scatter; the sector discrepancy
  and unresolved blends remain relevant. Deeper dips in larger apertures for
  both targets can reflect contamination or reduction effects.
- No historical posterior chains or raw pixel cutouts are included. Pixel
  diagnostics, false-alarm calibration, FPP and the original survey search were
  not independently rerun for this release. The wider diagnostic drivers may
  require additional survey files and network downloads that are not supplied.
- No statistically calibrated occurrence, detection completeness, population
  reliability, companion mass, or first-discovery priority is claimed.
- No dedicated follow-up observations or independent expert validation are
  presented. A date-stamped report documents the claims made public; it does
  not reserve a star, validate a planet or exclude prior unindexed work.

DIAGNOSTIC PROVENANCE
The report's image odd-even results and centroid/source comparisons are in each
target's data/TIC*/fit_seed7.json under odd_even_images, localisation and sources.
Template odd-even and phase-0.5 results are separate diagnostics under template.
The strongest additional phase dips are from signal_checks records inside
archived_checks.json: 584 +/- 229 ppm at phase 0.43 and 341 +/- 144 ppm at phase
0.76, respectively. Phase is relative to the primary transit; the second value
converts the saved phase -0.2421 to the equivalent phase 0.7579. These earlier
ephemerides differ from the current fit. Many phases were searched, so local
depth errors are not global detection significances or established eclipses.
Pixel-injection records in archived_checks.json contain Gaia-neighbor trials
classified as on target in 0/30 and 0/18 cases. These supplement, rather than
replace, the on-target and 21-arcsec-offset trials reported in the table. None
of these finite trial fractions is a calibrated planet probability.

AI ASSISTANCE
Claude (Anthropic) assisted with the original pipeline, analyses and survey
manuscript. Codex (OpenAI) assisted with drafting this report from that
manuscript and review. Gauthier Piarrette is responsible for the content.

ATTRIBUTION
Credit the original TESS observations, QLP and TESS-SPOC products and methods,
TIC, Gaia, ExoFOP and the software references in the report. QLP and TESS-SPOC
data access and dataset identifiers:
https://archive.stsci.edu/hlsp/qlp
https://doi.org/10.17909/t9-r086-e880
https://archive.stsci.edu/hlsp/tess-spoc
https://doi.org/10.17909/t9-wpz1-8s54

The report credits Gaia/DPAC and its national funders, MAST at STScI/AURA under
NASA contract NAS5-26555, and the TESS, QLP and TESS-SPOC teams. See LICENSE.txt
for the distinct terms of copied Gaia catalogue values and original analysis.

This research has made use of the Exoplanet Follow-up Observation Program
(ExoFOP; DOI: 10.26134/ExoFOP5) website, which is operated by the California
Institute of Technology, under contract with the National Aeronautics and Space
Administration under the Exoplanet Exploration Program.

For this preliminary analysis, cite Gauthier Piarrette (2026), Preliminary
transit signals in archival TESS data for TIC 116156680 and TIC 197831112,
version 1.1, Zenodo, https://doi.org/10.5281/zenodo.24666130.
Cite the exact version when reporting corrections.

PACKAGING
In the GitHub repository these files are expanded under supplement/. The
Zenodo record contains the same files in supporting_material.zip.
Extract that ZIP before running the supplement commands above. Git is not
required for the supplement or for verification of a GitHub Download ZIP.

VERSION 1.1 ADDITION
Section 5 adds a fixed-ephemeris check of TIC 116156680 in sectors 106 and 107.
See new_sectors/README.txt for extracted aperture photometry, source FFI names,
retrieval hashes, all phase controls, covariance and sensitivity checks, and
offline reproduction. The original transit fits and survey data are unchanged.
Run from this supplement directory:
  python new_sectors/analyze.py --out reproduced_new_sectors
  python new_sectors/verify.py --reproduced reproduced_new_sectors
  python -m pytest new_sectors/test_analysis.py -q -p no:cacheprovider
The original v1.0 remains at https://doi.org/10.5281/zenodo.24662462.
