# Preliminary TESS transit signals

Evidence and reproducible photometry for two transit-like signals in archival TESS observations, prepared by **Gauthier Piarrette, University of Colorado Boulder**.

The author is a CU Boulder graduate student. This work was carried out independently, in the author's own time, without funding or university supervision.

**Neither signal is a confirmed or statistically validated planet.** The report is preliminary and has not undergone peer review or independent expert validation.

## Read the report

[Seven-page report (PDF)](report/Piarrette_Two_TESS_Transit_Signals_v1.1.pdf) · [Zenodo record](https://zenodo.org/records/24666130) · [Detailed reproduction instructions](supplement/README.txt) · [Machine-readable parameters](supplement/derived/summary.json)

| Target | Period | Conditional companion radius | QLP sectors |
| --- | ---: | ---: | --- |
| TIC 116156680 | 11.4674163 days | About 2.1 Earth radii | 2, 29, 69, 96, 105 |
| TIC 197831112 | 5.1185045 days | About 2.3 Earth radii | 2, 4, 29, 30, 31, 69, 96, 97 |

The radii assume the adopted host stars, a stellar-density prior and the specified transit model. They do not exclude all stellar or blended-eclipse explanations. Both signals are measurable in QLP and TESS-SPOC reductions of overlapping observations; those reductions share the same underlying TESS data.

![Phase-folded QLP photometry and per-sector QLP and TESS-SPOC depth measurements for both targets](supplement/derived/photometry.png)

The report describes the aperture dependence, unresolved-blend risk, limited sampling of free-density transit geometries, and sensitivity of TIC 197831112's ranking to the comparison sample. For TIC 197831112, the sector-2 centroid is 2.7 arcsec from a neighboring star and 24.9 arcsec from the target, although the combined eight-sector source fit favors the target over that neighbor by Δχ² = 95.4. This model comparison does not establish a calibrated localization probability. No calibrated planet probability or global discovery-priority claim is made.

This focused release presents two signals from the 16 retained after vetting in a search of 250,381 stars. Recurrence and source-location checks informed further assessment. The selection criteria were developed after inspecting the data and do not establish calibrated planet probabilities. Under the survey's conditional false-alarm model, about two false alarms are expected among seven passing candidates in fields A and B, with a model-based 95% upper estimate of 6.7. For TIC 197831112 in field C, 8/169 inverted-search controls reach its nominal recurrence statistic and 9/169 reach its duration-sensitive minimum. These group estimates and empirical counts are not individual planet probabilities. [Survey context and provenance](supplement/survey_context.json) record the counts and assumptions.

## Contents

| Location | Contents |
| --- | --- |
| [report/](report/) | The seven-page preliminary report |
| [supplement/raw/](supplement/raw/) | 13 QLP and eight TESS-SPOC FITS light curves |
| [supplement/data/](supplement/data/) | Saved fits for two seeds and selected earlier diagnostics |
| [supplement/derived/](supplement/derived/) | Parameters, processed photometry, figure data and reduction comparisons |
| [supplement/code/](supplement/code/) | Frozen analysis code, diagnostic implementations and existing tests |
| [supplement/archive_manifest.json](supplement/archive_manifest.json) | Archive product identifiers, retrieval time and file hashes |
| [supplement/survey_context.json](supplement/survey_context.json) | Selection counts and relevant survey control results |
| [supplement/report.tex](supplement/report.tex) | LaTeX source of the report |
| [supplement/new_sectors/](supplement/new_sectors/) | Additional-sector aperture photometry, provenance, checks and reproduction |

This repository contains the two-target release, with the supplement expanded for browsing. The accompanying [Zenodo record](https://zenodo.org/records/24666130) packages the same supplement as `supporting_material.zip`; that ZIP is not needed for the GitHub copy. The frozen analysis source fingerprint is preserved, and checksums cover the current release files. The larger survey's working manuscript, private correspondence and unrelated results are outside this release.

## Added in version 1.1

A fixed-ephemeris check of TIC 116156680 in sectors 106 and 107 gives **2,561 +/- 589 ppm** from three usable events. The observations were excluded from v1.0. This supports recurrence, with source location and planetary status unresolved. The nominal depth/error ratio of 4.35 is not a calibrated false-alarm or planet probability.

The [new analysis](supplement/new_sectors/README.txt) includes extracted aperture photometry, individual source-image identifiers, retrieval hashes, all phase controls and sensitivity checks. The report's new figure uses the same local baselines as the measured depths. The original transit fits, survey context and TIC 197831112 analysis are unchanged. [Version 1.0 remains available](https://doi.org/10.5281/zenodo.24662462).

After installing the dependencies below, reproduce this addition from the repository root:

```sh
python supplement/new_sectors/analyze.py --out build/new_sectors
python supplement/new_sectors/verify.py --reproduced build/new_sectors
python -m pytest supplement/new_sectors/test_analysis.py -q -p no:cacheprovider
```

## Reproduce the photometry

Python **3.13** is the tested reference environment; the pinned dependencies require Python 3.12 or later. The frozen original project's `requires-python >=3.11` describes its unpinned package, not this release's newer dependency pins. From a Git checkout or an extracted GitHub **Download ZIP**:

```sh
python3.13 -m venv .venv
. .venv/bin/activate
python -m pip install -r requirements.txt
python scripts/verify_repository.py
python supplement/verify_release.py
python supplement/reproduce.py --out build/reproduced
python scripts/verify_repository.py --reproduced build/reproduced
PYTHONPATH=supplement/code/src python -m pytest supplement/code/tests -q
```

On Windows, activate the environment and set `PYTHONPATH` using your shell's equivalent commands. The data are included, so the checks and reproduction run offline after dependencies are installed. Output goes to the ignored `build/` directory. Package versions and their scope are recorded in [environment.json](supplement/environment.json).

The reproduction verifies the FITS hashes, reconstructs the saved fit data, checks both density-prior model likelihoods, and rebuilds the tables and photometric comparison. It does **not** rerun the full survey, MCMC, pixel analysis or false-positive calculations. Historical posterior chains and raw pixel cutouts are not included. The [optional refit script](supplement/refit.py) can run new chains and save posterior samples; see the detailed instructions before running it.

## Scientific status and follow-up

The appropriate next steps are independent reanalysis, source-localized transit photometry, and constraints on unresolved companions. Archived software labels and model probabilities are internal outputs, not official designations or planetary validation.

The ExoFOP checks dated 29 November 2026 returned no TOI or CTOI entries for these targets. This does not establish priority over unpublished or unindexed work. The [dated catalogue results](supplement/catalogue_status.json) and [source provenance](supplement/source_provenance.json) are included.

Claude (Anthropic) assisted with the original pipeline, analyses and survey manuscript. Codex (OpenAI) assisted with drafting this report from that manuscript and review. Gauthier Piarrette is responsible for the content.

For questions or independent follow-up, contact **gauthier.piarrette@colorado.edu**. Corrections should identify the target, the relevant file or claim, and enough detail to reproduce the issue.

## Citation and licenses

Please cite:

> Piarrette, Gauthier (2026). *Preliminary transit signals in archival TESS data for TIC 116156680 and TIC 197831112*. Version 1.1, preliminary report. Zenodo. [doi:10.5281/zenodo.24666130](https://doi.org/10.5281/zenodo.24666130).

[CITATION.cff](CITATION.cff) provides machine-readable citation information. Cite the exact version used. This preprint has not been accepted by a journal.

Original project code is [MIT-licensed](LICENSE). The original report, documentation, figures and derived analysis products are [CC BY 4.0](DATA_LICENSE.txt). Copied Gaia catalogue values retain **CC BY-NC 3.0 IGO** terms, including when embedded in mixed JSON files; the original-work license does not replace those terms. Other third-party products retain their applicable terms and attribution. Credit the TESS mission, QLP, TESS-SPOC, TIC, Gaia/DPAC, MAST, ExoFOP and the methods cited in the report. QLP and TESS-SPOC dataset identifiers are [10.17909/t9-r086-e880](https://doi.org/10.17909/t9-r086-e880) and [10.17909/t9-wpz1-8s54](https://doi.org/10.17909/t9-wpz1-8s54). GitHub's repository license badge does not describe every component's license.

This research has made use of the Exoplanet Follow-up Observation Program ([ExoFOP; DOI: 10.26134/ExoFOP5](https://doi.org/10.26134/ExoFOP5)) website, which is operated by the California Institute of Technology, under contract with the National Aeronautics and Space Administration under the Exoplanet Exploration Program.
