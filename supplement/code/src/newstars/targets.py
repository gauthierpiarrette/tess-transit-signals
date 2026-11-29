"""Choose which stars to search and work out which TESS sectors observed them."""
from __future__ import annotations

import io
import json

import numpy as np
import pandas as pd

from .catalogs import _http

# VizieR mirrors of the TESS Input Catalog (v8.2); tried in order.
VIZIER_MIRRORS = ("vizier.idia.ac.za", "vizier.cds.unistra.fr", "vizier.cfa.harvard.edu")
# Last sector with QLP light curves at the archive (105 on 2026-11-25). Raise it as new sectors arrive:
# asking for sectors that are not there costs half a second each, a quarter of a large run's requests.
MAX_QLP_SECTOR = 105


def _tic_box_vizier(ra: float, dec: float, width: float, height: float, tmin: float, tmax: float) -> pd.DataFrame:
    params = {
        "-source": "IV/39/tic82", "-c": f"{ra:.5f} {dec:+.5f}", "-c.bd": f"{width:.4f}x{height:.4f}",
        "Tmag": f"{tmin}..{tmax}", "-out.max": "unlimited",
        "-out": "TIC,RAJ2000,DEJ2000,Tmag,Teff,Rad,Mass,logg,LClass,GAIA,Dist,Disp,objType",
    }
    last = None
    for host in VIZIER_MIRRORS:
        try:
            r = _http(f"https://{host}/viz-bin/asu-tsv", params=params, timeout=180, retries=2)
        except RuntimeError as exc:
            last = exc
            continue
        lines = [ln for ln in r.text.splitlines() if ln and not ln.startswith("#")]
        if len(lines) < 4 or "TIC" not in lines[0]:
            last = RuntimeError(f"{host}: no table in response")
            continue
        df = pd.read_csv(io.StringIO("\n".join([lines[0]] + lines[3:])), sep="\t", skipinitialspace=True)
        df.columns = [c.strip() for c in df.columns]
        df = df.rename(columns={"TIC": "tic", "RAJ2000": "ra", "DEJ2000": "dec", "Tmag": "tmag", "Teff": "teff", "Rad": "rad",
                                "Mass": "mass", "logg": "logg", "LClass": "lumclass", "GAIA": "gaia", "Dist": "dist",
                                "Disp": "disp", "S/G": "objtype", "objType": "objtype"})
        for c in ("ra", "dec", "tmag", "teff", "rad", "mass", "logg", "dist"):
            df[c] = pd.to_numeric(df[c], errors="coerce")
        for c in ("lumclass", "disp", "objtype"):
            df[c] = df[c].astype(str).str.strip()
        return df
    raise RuntimeError(f"no VizieR mirror answered: {last}")


def _tic_box_mast(ra: float, dec: float, width: float, height: float, tmin: float, tmax: float) -> pd.DataFrame:
    """Fallback: tile the box with MAST cone searches (slower, but independent of VizieR)."""
    step, radius = 0.6, 0.45
    rows = []
    cosd = max(np.cos(np.radians(dec)), 0.05)
    for d in np.arange(dec - height / 2 + step / 2, dec + height / 2, step):
        for a in np.arange(ra - width / 2 / cosd + step / 2 / cosd, ra + width / 2 / cosd, step / cosd):
            req = {"service": "Mast.Catalogs.Tic.Cone", "format": "json", "pagesize": 200000, "page": 1,
                   "params": {"ra": float(a), "dec": float(d), "radius": radius}}
            r = _http("https://mast.stsci.edu/api/v0/invoke", data={"request": json.dumps(req)}, timeout=180)
            rows.extend(x for x in r.json().get("data", []) if x.get("Tmag") is not None and tmin <= x["Tmag"] <= tmax)
    df = pd.DataFrame(rows).drop_duplicates("ID") if rows else pd.DataFrame()
    if df.empty:
        return df
    df = df.rename(columns={"ID": "tic", "Tmag": "tmag", "Teff": "teff", "GAIA": "gaia", "d": "dist",
                            "disposition": "disp", "objType": "objtype"})
    df["disp"] = df["disp"].fillna("").astype(str)
    return df[["tic", "ra", "dec", "tmag", "teff", "rad", "mass", "logg", "lumclass", "gaia", "dist", "disp", "objtype"]]


def select_targets(ra: float, dec: float, width: float, height: float | None = None,
                   tmin: float = 10.5, tmax: float = 13.5) -> pd.DataFrame:
    """Dwarf stars in a sky box, in the magnitude range where QLP light curves exist but few have been vetted."""
    height = height or width
    try:
        df = _tic_box_vizier(ra, dec, width, height, tmin, tmax)
    except RuntimeError:
        df = _tic_box_mast(ra, dec, width, height, tmin, tmax)
    if df.empty:
        return df
    keep = (df["objtype"] == "STAR") & (df["lumclass"] == "DWARF") & ~df["disp"].isin(["DUPLICATE", "ARTIFACT", "SPLIT"])
    df = df[keep].copy()
    df["tic"] = df["tic"].astype(np.int64)
    return df.sort_values("tic").reset_index(drop=True)


def select_region(ra_min: float, ra_max: float, dec_min: float, dec_max: float, tile: float = 5.0,
                  tmin: float = 10.5, tmax: float = 13.5, log=print) -> pd.DataFrame:
    """Dwarf stars in a large RA/Dec rectangle, fetched tile by tile. `ra_min > ra_max` wraps through 0h."""
    span = (ra_max - ra_min) % 360.0 or 360.0
    n_ra, n_dec = int(np.ceil(span / tile)), int(np.ceil((dec_max - dec_min) / tile))
    d_ra, d_dec = span / n_ra, (dec_max - dec_min) / n_dec
    parts = []
    for j in range(n_dec):
        dec0 = dec_min + (j + 0.5) * d_dec
        for i in range(n_ra):
            ra0 = (ra_min + (i + 0.5) * d_ra) % 360.0
            # The catalogue service measures box width on the sky, so asking for the coordinate width
            # always returns at least the tile; the exact tile is then cut out below.
            df = select_targets(ra0, dec0, d_ra * 1.02, d_dec * 1.02, tmin, tmax)
            if df.empty:
                continue
            off = (df["ra"] - ra0 + 180.0) % 360.0 - 180.0
            df = df[(off.abs() <= d_ra / 2) & ((df["dec"] - dec0).abs() <= d_dec / 2)]
            parts.append(df)
            log(f"  tile RA {ra0:6.2f} Dec {dec0:+6.2f}: {len(df)} stars", flush=True)
    if not parts:
        return pd.DataFrame()
    return pd.concat(parts).drop_duplicates("tic").sort_values("tic").reset_index(drop=True)


def add_sectors(df: pd.DataFrame, max_sector: int = MAX_QLP_SECTOR) -> pd.DataFrame:
    """Attach the list of sectors in which each star fell on a TESS detector."""
    from tess_stars2px import tess_stars2px_function_entry

    out = tess_stars2px_function_entry(df["tic"].to_numpy(), df["ra"].to_numpy(float), df["dec"].to_numpy(float))
    ids, secs = np.asarray(out[0]), np.asarray(out[3])
    by_star: dict[int, list[int]] = {}
    for i, s in zip(ids, secs):
        if 0 < s <= max_sector:
            by_star.setdefault(int(i), []).append(int(s))
    df = df.copy()
    df["sectors"] = [sorted(by_star.get(int(t), [])) for t in df["tic"]]
    df["n_sectors"] = df["sectors"].map(len)
    return df
