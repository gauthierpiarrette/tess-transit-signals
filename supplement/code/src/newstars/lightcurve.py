"""Download and clean QLP light curves (TESS full-frame-image photometry, Tmag < 13.5).

Files are fetched straight from MAST by TIC ID + sector and parsed in memory;
nothing is written to disk.
"""
from __future__ import annotations

import io
import threading
import time
from dataclasses import dataclass

import numpy as np
import requests
from astropy.io import fits
from scipy.ndimage import median_filter

MAST_DOWNLOAD = "https://mast.stsci.edu/api/v0.1/Download/file?uri="
USER_AGENT = "newstars-transit-search/0.1"

_local = threading.local()


class DownloadError(RuntimeError):
    pass


def _session() -> requests.Session:
    s = getattr(_local, "session", None)
    if s is None:
        s = requests.Session()
        s.headers["User-Agent"] = USER_AGENT
        _local.session = s
    return s


def qlp_uri(tic: int, sector: int) -> str:
    t = f"{int(tic):016d}"
    return (
        f"mast:HLSP/qlp/s{sector:04d}/{t[0:4]}/{t[4:8]}/{t[8:12]}/{t[12:16]}/"
        f"hlsp_qlp_tess_ffi_s{sector:04d}-{t}_tess_v01_llc.fits"
    )


def fetch_sector(tic: int, sector: int, retries: int = 5, timeout: tuple[float, float] = (8.0, 25.0)):
    """Return the parsed light curve for one sector, or None if QLP has no file for it.

    Timeouts are short (connect, read): files are under 1 MB and normally arrive in
    0.3 s, so a connection that hangs is dropped and retried on a fresh one.
    """
    url = MAST_DOWNLOAD + qlp_uri(tic, sector)
    last = "no attempt"
    for k in range(retries):
        try:
            r = _session().get(url, timeout=timeout)
        except requests.RequestException as exc:
            last = type(exc).__name__
            _local.session = None  # start the retry on a new connection
            time.sleep(0.5 * (k + 1))
            continue
        if r.status_code == 404:
            return None
        if r.status_code == 200 and r.content[:6] == b"SIMPLE":
            try:
                return parse_qlp(r.content, sector)
            except Exception as exc:  # corrupt / truncated file
                last = f"parse:{type(exc).__name__}"
        else:
            last = f"http{r.status_code}"
        time.sleep(1.5 * (k + 1))
    raise DownloadError(f"TIC {tic} sector {sector}: {last}")


def parse_qlp(content: bytes, sector: int) -> dict:
    with fits.open(io.BytesIO(content), memmap=False) as hdul:
        hdr = hdul[0].header
        d = hdul[1].data
        names = set(d.columns.names)
        # Sectors 1-55 call the detrended flux KSPSAP_FLUX; later ones DET_FLUX.
        pre = "KSPSAP_FLUX" if "KSPSAP_FLUX" in names else "DET_FLUX"
        raw = {
            "sector": sector,
            "t": np.array(d["TIME"], dtype=float),
            "f": np.array(d[pre], dtype=float),
            "fs": np.array(d[pre + "_SML"], dtype=float),
            "fl": np.array(d[pre + "_LAG"], dtype=float),
            # Flux before QLP's own spline detrending, used when transits must be masked first.
            "fraw": np.array(d["SYS_RM_FLUX" if "SYS_RM_FLUX" in names else "SAP_FLUX"], dtype=float),
            "q": np.array(d["QUALITY"], dtype=np.int64),
            "x": np.array(d["SAP_X"], dtype=float),
            "y": np.array(d["SAP_Y"], dtype=float),
            "cad": np.array(d["CADENCENO"], dtype=np.int64),
            "tessmag": hdr.get("TESSMAG"),
            "radius": hdr.get("RADIUS"),
            "teff": hdr.get("TEFF"),
            "ra": hdr.get("RA_OBJ"),
            "dec": hdr.get("DEC_OBJ"),
        }
    return raw


@dataclass
class LightCurve:
    """Cleaned, detrended, concatenated light curve. Flux is normalised to 1."""

    t: np.ndarray       # BTJD
    f: np.ndarray       # default aperture
    e: np.ndarray       # per-point 1-sigma (robust, per sector)
    fs: np.ndarray      # small aperture (NaN where unavailable)
    fl: np.ndarray      # large aperture
    x: np.ndarray       # detrended centroid column (pixels, zero mean)
    y: np.ndarray       # detrended centroid row
    sector: np.ndarray  # sector number per point
    dt: np.ndarray      # cadence per point (days)
    edge: np.ndarray    # days to the nearest end of the contiguous segment (orbit)

    def __len__(self) -> int:
        return len(self.t)

    @property
    def sectors(self) -> list[int]:
        return sorted(set(int(s) for s in self.sector))

    @property
    def baseline(self) -> float:
        return float(self.t.max() - self.t.min())

    @property
    def obs_days(self) -> float:
        return float(self.dt.sum())

    def select(self, mask: np.ndarray) -> "LightCurve":
        return LightCurve(*(getattr(self, k)[mask] for k in self.__dataclass_fields__))


def _mad_sigma(v: np.ndarray) -> float:
    v = v[np.isfinite(v)]
    if len(v) == 0:
        return np.nan
    return 1.4826 * float(np.median(np.abs(v - np.median(v))))


def _bin_by_key(key: np.ndarray, arrays: list[np.ndarray], min_count: int):
    _, inv, cnt = np.unique(key, return_inverse=True, return_counts=True)
    out = [np.bincount(inv, weights=a) / cnt for a in arrays]
    keep = cnt >= min_count
    return [o[keep] for o in out]


def _running_median(v: np.ndarray, size: int) -> np.ndarray:
    bad = ~np.isfinite(v)
    if bad.all():
        return np.full_like(v, np.nan)
    if bad.any():
        v = v.copy()
        v[bad] = np.interp(np.flatnonzero(bad), np.flatnonzero(~bad), v[~bad])
    return median_filter(v, size=size, mode="nearest")


def prepare(
    raw_sectors: list[dict],
    window_days: float = 1.0,
    bin_minutes: float = 10.0,
    edge_trim_days: float | None = None,
    transit_mask: tuple[float, float, float] | None = None,
) -> LightCurve | None:
    """Quality-filter, bin 200-s data to 10 min, high-pass filter and sigma-clip.

    A running median of `window_days` removes stellar variability and
    residual systematics while leaving transits (hours long) intact. The filter
    is one-sided within half a window of each segment end and cannot follow the
    ramps there, so that half-window is discarded: untrimmed, it held 56% of
    all artifact events in 11% of the data.
    """
    if edge_trim_days is None:
        edge_trim_days = 0.5 * window_days
    # With a known ephemeris (period, t0, duration) the trend is fitted to out-of-transit data
    # only, starting from the flux QLP has not already detrended. Any filter that sees the
    # transit is pulled down by it, which makes the dip shallower and leaves bright shoulders.
    masked = transit_mask is not None
    cols: dict[str, list[np.ndarray]] = {k: [] for k in ("t", "f", "e", "fs", "fl", "x", "y", "sector", "dt", "edge")}
    for raw in sorted(raw_sectors, key=lambda r: r["sector"]):
        ok = (raw["q"] == 0) & np.isfinite(raw["t"]) & np.isfinite(raw["f"])
        if ok.sum() < 100:
            continue
        flux_key = "fraw" if masked and np.isfinite(raw["fraw"][ok]).mean() > 0.9 else "f"
        ok &= np.isfinite(raw[flux_key])
        t, f, fs, fl, x, y, cad = (raw[k][ok] for k in ("t", flux_key, "fs", "fl", "x", "y", "cad"))
        order = np.argsort(t)
        t, f, fs, fl, x, y, cad = (a[order] for a in (t, f, fs, fl, x, y, cad))
        dt = float(np.median(np.diff(t)))
        nbin = int(round(bin_minutes / (dt * 1440.0)))
        if nbin >= 2:
            key = (cad - cad.min()) // nbin
            t, f, fs, fl, x, y = _bin_by_key(key, [t, f, fs, fl, x, y], min_count=(nbin + 1) // 2)
            dt *= nbin
        size = int(round(window_days / dt)) | 1
        # Contiguous segments (orbits): split on gaps longer than half a day.
        breaks = np.flatnonzero(np.diff(t) > 0.5) + 1
        seg_parts = []
        for seg in np.split(np.arange(len(t)), breaks):
            if len(seg) < 30:
                continue
            ts = t[seg]
            keep = (ts >= ts[0] + edge_trim_days) & (ts <= ts[-1] - edge_trim_days)
            if keep.sum() < 30:
                continue
            if masked:
                period, t0, dur = transit_mask
                in_tr = np.abs((ts - t0 + 0.5 * period) % period - 0.5 * period) < 0.5 * dur
                trend = _running_median(np.where(in_tr, np.nan, f[seg]), size)
            else:
                trend = _running_median(f[seg], size)
            with np.errstate(invalid="ignore", divide="ignore"):
                fd = f[seg] / trend
                fsd = fs[seg] / _running_median(fs[seg], size)
                fld = fl[seg] / _running_median(fl[seg], size)
            xd = x[seg] - _running_median(x[seg], size)
            yd = y[seg] - _running_median(y[seg], size)
            seg_parts.append((ts[keep], fd[keep], fsd[keep], fld[keep], xd[keep], yd[keep], np.minimum(ts - ts[0], ts[-1] - ts)[keep]))
        if not seg_parts:
            continue
        ts, fd, fsd, fld, xd, yd, edge = (np.concatenate(p) for p in zip(*seg_parts))
        resid = fd - 1.0
        sig = _mad_sigma(resid)
        if not np.isfinite(sig) or sig <= 0:
            continue
        # Clip flares / cosmic rays (upward) and isolated single-point dips.
        bad = resid > 4.0 * sig
        low = resid < -5.0 * sig
        prev_ok = np.r_[True, resid[:-1] > -2.5 * sig]
        next_ok = np.r_[resid[1:] > -2.5 * sig, True]
        bad |= low & prev_ok & next_ok
        g = ~bad & np.isfinite(fd)
        n = int(g.sum())
        if n < 100:
            continue
        cols["t"].append(ts[g]); cols["f"].append(fd[g]); cols["e"].append(np.full(n, sig))
        cols["fs"].append(fsd[g]); cols["fl"].append(fld[g]); cols["x"].append(xd[g]); cols["y"].append(yd[g])
        cols["sector"].append(np.full(n, raw["sector"], dtype=np.int64))
        cols["dt"].append(np.full(n, dt)); cols["edge"].append(edge[g])
    if not cols["t"]:
        return None
    return LightCurve(**{k: np.concatenate(v) for k, v in cols.items()})


def rebin(lc: LightCurve, minutes: float = 30.0) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Bin to a coarser cadence (for the coarse period search). Returns t, f, e."""
    width = minutes / 1440.0
    if np.median(lc.dt) >= 0.9 * width:
        return lc.t, lc.f, lc.e
    key = np.floor(lc.t / width).astype(np.int64)
    _, inv, cnt = np.unique(key, return_inverse=True, return_counts=True)
    w = 1.0 / lc.e**2
    sw = np.bincount(inv, weights=w)
    t = np.bincount(inv, weights=lc.t) / cnt
    f = np.bincount(inv, weights=lc.f * w) / sw
    return t, f, 1.0 / np.sqrt(sw)
