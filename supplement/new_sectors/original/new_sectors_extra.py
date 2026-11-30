"""Robustness checks for scripts/new_sectors_check.py (TIC 116156680, sectors 106 and 107).

Prints the data coverage of every predicted transit, the distribution of the shifted-time controls
(to show they are centered on zero), the depth with the maximum-posterior ephemeris, and a scan of
the assumed transit time from -3 to +3 hours. Reads the cutouts into memory only.

    .venv/bin/python scripts/new_sectors_extra.py
"""
import sys

sys.path.insert(0, "scripts")
import numpy as np  # noqa: E402

import new_sectors_check as n  # noqa: E402
from newstars import pixels  # noqa: E402

cuts = [pixels.fetch_cutout(n.RA, n.DEC, s) for s in n.NEW]
for c in cuts:
    t = np.sort(c["t"])
    gaps = np.where(np.diff(t) > 0.1)[0]
    print(f"sector {c['sector']}: BTJD {t[0]:.2f}-{t[-1]:.2f}; gaps > 2.4 h:",
          [(round(float(t[i]), 2), round(float(t[i + 1]), 2)) for i in gaps])
for e in range(91, 96):
    tc = n.T0 + e * n.P
    nin = sum(int((np.abs(c["t"] - tc) < 0.35 * n.DUR).sum()) for c in cuts)
    npre = sum(int(((c["t"] - tc) / n.DUR > -3.5).sum() - ((c["t"] - tc) / n.DUR > -1.0).sum()) for c in cuts)
    npost = sum(int(((c["t"] - tc) / n.DUR < 3.5).sum() - ((c["t"] - tc) / n.DUR < 1.0).sum()) for c in cuts)
    print(f"epoch {e} at BTJD {tc:.3f}: in-transit frames {nin}, before {npre}, after {npost}")

ctrl = n.control_depths(cuts, n.P, n.T0) * 1e6
print(f"controls (n={len(ctrl)}): mean {ctrl.mean():.0f}, median {np.median(ctrl):.0f}, robust std {n.robust_std(ctrl):.0f},"
      f" std {ctrl.std(ddof=1):.0f}, min {ctrl.min():.0f}, max {ctrl.max():.0f} ppm")

d, e, k = n.combined(n.depths(cuts, n.P_MAP, n.T0_MAP))
print(f"MAP ephemeris: {d * 1e6:.0f} +/- {e * 1e6:.0f} ppm from {k} transits")

sig = max(n.robust_std(ctrl / 1e6), 1e-9)
print("timing scan (offset from predicted time, minutes: depth ppm, S/N):")
best = None
for off in np.arange(-180, 181, 10):
    d, e, k = n.combined(n.depths(cuts, n.P, n.T0 + off / 1440.0))
    snr = d / max(e, sig)
    if best is None or snr > best[2]:
        best = (int(off), d * 1e6, snr)
    print(f"  {off:+4d}: {d * 1e6:6.0f}  {snr:4.1f}  (n={k})")
print("peak:", best)
