TIC 116156680: fixed-ephemeris check added in version 1.1

Sectors 106 and 107 were not included in the original released analysis. They
were observed in July-September 2026; this additional analysis was performed
after the publication of v1.0 on 29 November 2026. It uses that version's rounded
posterior-median period and epoch. This is a retrospective archival check, not
a publicly preregistered experiment. TIC 197831112 has no added analysis here.

REPRODUCE OFFLINE (from the supplement directory)
python new_sectors/analyze.py --out reproduced_new_sectors
python new_sectors/verify.py --reproduced reproduced_new_sectors
python -m pytest new_sectors/test_analysis.py -q -p no:cacheprovider

The same pinned dependencies as the original release are sufficient.
analyze.py reads the seven supplied aperture CSVs and writes analysis.json plus
the report figure. It does not change the input data or reference results.

OPTIONAL EXTRACTION CHECK (requires network, about 280 MB of downloads)
python new_sectors/fetch_images.py --out reextracted

fetch_images.py retrieves the seven recorded TESScut requests, applies the
published quality rule, extracts apertures, and compares to the supplied CSVs.
It caches downloaded images. FITS/ZIP hashes identify the actual retrieved
artifacts; a later regenerated cutout may have different header bytes. FFI
filenames and original row numbers provide the underlying image identifiers.
The complete image cutouts are not distributed in this supplement.

FILES
manifest.json: retrieval URLs, UTC retrieval dates, hashes, camera/CCD, image
  and time-system metadata, quality rule and aperture pixel counts.
data/*_aperture.csv: original FITS row, BTJD, sky median, and sky-subtracted
  fluxes for circular radii 1.5, 1.8 and 2.2 pixels; fluxes are electrons/s.
data/*_ffi_files.csv: original FITS row and source FFI filename, before filtering.
reference/analysis.json: every event's coverage and fit; all shifted controls;
  full covariance checks; aperture, per-sector and leave-one-event-out checks.
reference/new_sectors.pdf and .png: regenerated figure using the fitted local
  baselines, including only events accepted by the coverage rule.
original/: the first analysis scripts and stored JSON, retained for provenance.
  Those scripts use the parent project's import layout and are not the offline
  entry point. Their initial claim of a pre-inspection decision rule was not
  independently established; it is not a preregistration claim in this release.

MEASUREMENT
P=11.4674163 days, T0=3199.03883 BTJD. D=0.09625043 days is the original search
duration used by the image test, not a new fitted T14. Within each predicted
event, fit y = b0 + b1*x - a*I, where x=(t-Tc)/D. Fit the core |x|<0.35 and
baseline 1<|x|<3.5; require >=2 core frames and >=3 baseline frames on each
side. Normalize depth by b0. Aperture radius is 1.8 pixels; sky is the median
of pixels beyond 3.5 pixels. Keep QUALITY=0, finite times and pixels, and
nonzero total frame flux. The extraction uses the saved fixed TIC position.

Five events fall in the new sectors. Epoch 92 has no frames in the window;
epoch 94 lacks post-event baseline. Epochs 91, 93 and 95 meet the same coverage
rule as the original image test. Their reported depths use the original
residual-scatter error and inverse-variance combination: 2561 +/- 589 ppm.
The old sectors give 3099 +/- 301 ppm formally; the larger shifted-control
robust scatter is 358 ppm, which is used for the old/new comparison (0.78 sigma).
The first extraction's saved numbers are reproduced to numerical precision.

ERROR AND ROBUSTNESS CHECKS
The original error is s/b0 * sqrt(1/Nin + 1/Nout), where s is the residual
standard deviation with three fitted coefficients. The cross-check propagates
the full OLS covariance s^2*(X'X)^(-1) through a/b0 using its gradient. It gives
2561 +/- 588 ppm for the new data. The difference is negligible at the quoted
precision. Conditional white-noise errors are not a complete noise model.

For sensitivity to time correlation, analyze.py evaluates a Bartlett-weighted
sandwich covariance at 20, 40 and 60 minute bandwidths, using actual elapsed
times between residuals. With influence q_i = r_i * X_i * (X'X)^(-1) * gradient,
the variance is N/(N-3) * sum_ij q_i q_j max(0,1-|t_i-t_j|/bandwidth).
The OLS variance is retained as a floor. These choices were examined during
this review and are exploratory; they are not an independent calibration or
a guarantee against longer-timescale systematics. They do not enlarge the
nominal new-event errors in this data set. See Newey & West (1987),
https://doi.org/10.2307/1913610, for the general sandwich covariance approach;
the implementation here uses elapsed time to account for gaps.

110 phase shifts run from 5D to P-5D in steps D. They reuse the same extraction
and combination. Their windows overlap, and usable event counts vary, so they
are not 110 independent trials and do not resolve a Gaussian 4.35-sigma tail.
Both raw depths and depth/error ratios are retained. None exceeds the value
at the published ephemeris. No false-alarm or planet probability is inferred.

The separate 1.5/2.2-pixel apertures are exploratory sensitivity checks, not
independent observations or an optimization of the reported aperture. Their
new combined depth/error ratios are about 4.11/3.13 with the 60-minute check
and OLS floor. Both sector measurements are positive (nominal ratios 2.21 and
3.81); all three leave-one-event-out ratios exceed 3.2 under the same errors.
This supports recurrence but does not identify the eclipsed source, exclude
all systematics, or distinguish a planet from an eclipsing stellar system.

FIGURE
All displayed points use the same per-event fitted line as the measurement:
(flux - b0 - b1*x)/b0. Blue points are inverse-variance 30-minute means, using
per-event residual variance; their nominal errors do not include temporal
correlation or fitted-baseline covariance. Shading marks the fitted transit
core, not the full fitted duration. The dashed line is the old-sector depth.
This replaces the initial diagnostic plot's running-median normalization.

REVIEW SCOPE
A separate extraction/fit implementation reproduced the saved result from
fresh archive downloads. This was a computational check within the same
AI-assisted project, not independent scientific validation by another team.
The original transit fits, survey selection and source-location calculations
have not been refitted by this addition.
