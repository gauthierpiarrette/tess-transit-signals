"""Everything already known: planets, candidates, eclipsing binaries, variables.

A signal only counts as new if nothing here explains it. Bulk tables are
downloaded once and cached; per-candidate cone searches hit live services.
"""
from __future__ import annotations

import io
import re
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import requests

from .lightcurve import USER_AGENT

CACHE = Path("data/catalogs")
EXO_TAP = "https://exoplanetarchive.ipac.caltech.edu/TAP/sync"
BULK = {
    "toi": ("tap", "select tid,toi,tfopwg_disp,pl_orbper,pl_tranmid,pl_trandep,pl_trandurh,st_tmag,st_rad,ra,dec from toi"),
    "planets": ("tap", "select pl_name,hostname,tic_id,ra,dec,pl_orbper,tran_flag,sy_tmag,pl_rade from pscomppars"),
    "k2": ("tap", "select pl_name,disposition,tic_id,ra,dec,pl_orbper from k2pandc"),
    "koi": ("tap", "select kepoi_name,koi_disposition,ra,dec,koi_period from cumulative"),
    "ctoi": ("url", "https://exofop.ipac.caltech.edu/tess/download_ctoi.php?sort=ctoi&output=csv"),
    "tess_ebs": ("url", "https://archive.stsci.edu/hlsps/tess-ebs/hlsp_tess-ebs_tess_lcf-ffi_s0001-s0026_tess_v1.0_cat.csv"),
}
MAX_AGE_DAYS = 7


def _http(url: str, params=None, data=None, timeout: float = 120.0, retries: int = 3) -> requests.Response:
    last: Exception | None = None
    for k in range(retries):
        try:
            if data is not None:
                r = requests.post(url, data=data, timeout=timeout, headers={"User-Agent": USER_AGENT})
            else:
                r = requests.get(url, params=params, timeout=timeout, headers={"User-Agent": USER_AGENT})
            if r.status_code == 200:
                return r
            last = RuntimeError(f"HTTP {r.status_code} from {url}")
        except requests.RequestException as exc:
            last = exc
        time.sleep(2.0 * (k + 1))
    raise RuntimeError(f"request failed: {last}")


def load_bulk(name: str, refresh: bool = False) -> pd.DataFrame:
    CACHE.mkdir(parents=True, exist_ok=True)
    path = CACHE / f"{name}.csv"
    fresh = path.exists() and (time.time() - path.stat().st_mtime) < MAX_AGE_DAYS * 86400
    if refresh or not fresh:
        kind, src = BULK[name]
        r = _http(EXO_TAP, params={"query": src, "format": "csv"}) if kind == "tap" else _http(src)
        if len(r.content) < 1000:
            raise RuntimeError(f"catalog {name} came back empty")
        path.write_bytes(r.content)
    return pd.read_csv(path, low_memory=False)


def _tic_number(v) -> float:
    try:
        return float(str(v).replace("TIC", "").strip())
    except ValueError:
        return np.nan


class Known:
    """One flat table of every catalogued transit-like signal, searchable by star or position."""

    def __init__(self, refresh: bool = False):
        rows = []

        def add(source, label, tic, ra, dec, period, disp=""):
            rows.append(pd.DataFrame({"source": source, "label": label, "tic": tic, "ra": ra, "dec": dec,
                                      "period": period, "disp": disp}))

        toi = load_bulk("toi", refresh)
        add("TOI", "TOI-" + toi["toi"].astype(str), toi["tid"].astype(float), toi["ra"], toi["dec"], toi["pl_orbper"], toi["tfopwg_disp"].fillna(""))
        pl = load_bulk("planets", refresh)
        add("confirmed planet", pl["pl_name"], pl["tic_id"].map(_tic_number), pl["ra"], pl["dec"], pl["pl_orbper"], "CONFIRMED")
        k2 = load_bulk("k2", refresh)
        add("K2", k2["pl_name"], k2["tic_id"].map(_tic_number), k2["ra"], k2["dec"], k2["pl_orbper"], k2["disposition"].fillna(""))
        koi = load_bulk("koi", refresh)
        add("KOI", koi["kepoi_name"], np.nan, koi["ra"], koi["dec"], koi["koi_period"], koi["koi_disposition"].fillna(""))
        ctoi = load_bulk("ctoi", refresh)
        add("CTOI", "CTOI-" + ctoi["CTOI"].astype(str), ctoi["TIC ID"].astype(float), pd.to_numeric(ctoi["RA"], errors="coerce"),
            pd.to_numeric(ctoi["Dec"], errors="coerce"), pd.to_numeric(ctoi["Period (days)"], errors="coerce"),
            ctoi["User Disposition"].fillna(""))
        eb = load_bulk("tess_ebs", refresh)
        add("TESS EB catalog", "TESS-EB " + eb["tess_id"].astype(str), eb["tess_id"].astype(float), eb["ra"], eb["dec"], eb["period"], "EB")
        self.table = pd.concat(rows, ignore_index=True)
        self.toi = toi
        self._tic = self.table["tic"].to_numpy(float)
        self._ra = self.table["ra"].to_numpy(float)
        self._dec = self.table["dec"].to_numpy(float)
        self.known_tics = set(int(t) for t in self._tic[np.isfinite(self._tic)])

    def match(self, tic: int, ra: float, dec: float, period: float | None = None, radius_arcmin: float = 3.5) -> list[dict]:
        """Catalogued signals on this star, or on a neighbour close enough to contaminate it."""
        sep = np.hypot((self._ra - ra) * np.cos(np.radians(dec)), self._dec - dec) * 60.0
        # Same star: matching TIC ID, or a catalogue position within 6 arcsec (KOIs carry no TIC ID).
        same = (self._tic == tic) | (sep < 0.1)
        near = (sep < radius_arcmin) & ~same
        out = []
        for i in np.flatnonzero(same | near):
            row = self.table.iloc[i]
            p = row["period"]
            out.append({
                "source": row["source"], "label": str(row["label"]), "disp": str(row["disp"]),
                "same_star": bool(same[i]), "sep_arcmin": round(float(sep[i]), 2) if np.isfinite(sep[i]) else None,
                "period": float(p) if pd.notna(p) else None,
                "period_match": bool(period_related(period, p)) if period and pd.notna(p) else False,
            })
        return out


def period_related(p: float, q: float, tol: float = 0.005) -> bool:
    """True if the two periods are equal or simple multiples (the usual catalogue disagreement)."""
    if not (p and q and np.isfinite(p) and np.isfinite(q) and p > 0 and q > 0):
        return False
    r = p / q
    return any(abs(r / h - 1.0) < tol for h in (1.0, 2.0, 0.5, 3.0, 1.0 / 3.0))


# --------------------------------------------------------------------------------------
# Live per-candidate checks
# --------------------------------------------------------------------------------------

def _number(v) -> float | None:
    """A catalogue number that may carry an uncertainty mark, as in "97:" or "(0.35)"; None if there is no number in it."""
    m = re.search(r"[-+]?\d*\.?\d+(?:[eE][-+]?\d+)?", str(v)) if v not in (None, "") else None
    return float(m.group()) if m else None


def vsx_cone(ra: float, dec: float, radius_arcmin: float = 3.0) -> list[dict]:
    """AAVSO Variable Star Index: the most complete list of known variables and eclipsing binaries."""
    r = _http("https://vsx.aavso.org/index.php",
              params={"view": "api.list", "ra": f"{ra:.6f}", "dec": f"{dec:.6f}", "radius": f"{radius_arcmin / 60:.5f}", "format": "json"})
    objs = (r.json().get("VSXObjects") or {}).get("VSXObject") or []
    if isinstance(objs, dict):
        objs = [objs]
    out = []
    for o in objs:
        try:
            ora, odec = float(o["RA2000"]), float(o["Declination2000"])
        except (KeyError, ValueError):
            continue
        sep = float(np.hypot((ora - ra) * np.cos(np.radians(dec)), odec - dec) * 3600.0)
        per = o.get("Period")
        out.append({"name": o.get("Name"), "type": o.get("VariabilityType", ""), "sep_arcsec": round(sep, 1),
                    "period": _number(per), "max_mag": o.get("MaxMag", "")})
    return sorted(out, key=lambda d: d["sep_arcsec"])


def simbad_cone(ra: float, dec: float, radius_arcmin: float = 3.0) -> list[dict]:
    query = ("SELECT main_id, otype, ra, dec FROM basic WHERE CONTAINS(POINT('ICRS',ra,dec),"
             f"CIRCLE('ICRS',{ra:.6f},{dec:.6f},{radius_arcmin / 60:.5f}))=1")
    r = _http("https://simbad.cfa.harvard.edu/simbad/sim-tap/sync",
              data={"request": "doQuery", "lang": "ADQL", "format": "csv", "query": query})
    df = pd.read_csv(io.StringIO(r.text))
    out = []
    for _, row in df.iterrows():
        sep = float(np.hypot((row["ra"] - ra) * np.cos(np.radians(dec)), row["dec"] - dec) * 3600.0)
        out.append({"name": str(row["main_id"]), "otype": str(row["otype"]), "sep_arcsec": round(sep, 1)})
    return sorted(out, key=lambda d: d["sep_arcsec"])


# Gaia DR3 over TAP. The Heidelberg mirror carries the same tables under the same names and
# takes over when ESA's archive is down or answers with a web page instead of data.
GAIA_TAP = ("https://gea.esac.esa.int/tap-server/tap/sync", "https://gaia.ari.uni-heidelberg.de/tap/sync")


def _gaia_query(query: str) -> pd.DataFrame:
    last: Exception | None = None
    for url in GAIA_TAP:
        try:
            r = _http(url, data={"REQUEST": "doQuery", "LANG": "ADQL", "FORMAT": "csv", "QUERY": query}, retries=2)
            text = r.text.lstrip()
            if text.startswith("<"):
                raise RuntimeError(f"{url} answered with a web page, not a table")
            return pd.read_csv(io.StringIO(text))
        except Exception as exc:  # noqa: BLE001 - try the next mirror
            last = exc
    raise RuntimeError(f"Gaia archive unavailable: {last}")


def gaia_cone(ra: float, dec: float, radius_arcmin: float = 3.0) -> pd.DataFrame:
    """Gaia DR3 sources around the target, with binarity/variability flags and the Gaia eclipsing-binary table."""
    query = (
        "SELECT g.source_id, g.ra, g.dec, g.phot_g_mean_mag, g.phot_rp_mean_mag, g.ruwe, g.non_single_star, "
        "g.phot_variable_flag, g.radial_velocity_error, g.rv_nb_transits, g.rv_amplitude_robust, g.parallax, e.frequency "
        "FROM gaiadr3.gaia_source AS g LEFT JOIN gaiadr3.vari_eclipsing_binary AS e ON g.source_id = e.source_id "
        f"WHERE CONTAINS(POINT('ICRS',g.ra,g.dec),CIRCLE('ICRS',{ra:.6f},{dec:.6f},{radius_arcmin / 60:.5f}))=1 "
        "AND g.phot_g_mean_mag < 19.5"
    )
    df = _gaia_query(query)
    df["sep_arcsec"] = np.hypot((df["ra"] - ra) * np.cos(np.radians(dec)), df["dec"] - dec) * 3600.0
    return df.sort_values("sep_arcsec").reset_index(drop=True)


def gaia_star(source_id: str | int) -> dict:
    """Gaia DR3 stellar parameters and signs of an unresolved companion for one source."""
    q = ("SELECT g.phot_g_mean_mag, g.bp_rp, g.parallax, g.ruwe, g.astrometric_excess_noise, g.astrometric_excess_noise_sig, "
         "g.ipd_frac_multi_peak, g.radial_velocity, g.radial_velocity_error, g.rv_nb_transits, g.teff_gspphot, "
         "a.radius_flame, a.radius_flame_lower, a.radius_flame_upper, a.mass_flame, a.mass_flame_lower, a.mass_flame_upper, a.lum_flame "
         "FROM gaiadr3.gaia_source AS g LEFT JOIN gaiadr3.astrophysical_parameters AS a ON g.source_id = a.source_id "
         f"WHERE g.source_id = {int(source_id)}")
    df = _gaia_query(q)
    if df.empty:
        return {}
    out = {k: (float(v) if pd.notna(v) else None) for k, v in df.iloc[0].items()}
    if out.get("mass_flame") and out.get("radius_flame"):
        out["rho_gaia"] = out["mass_flame"] / out["radius_flame"] ** 3
    return out


# Variable-star types that mean "this star is already known to eclipse or be transited".
VSX_ECLIPSING_PREFIXES = ("E", "HB", "CBS", "R")   # E, EA, EB, EW, ELL, EP (planet transit), heartbeat, reflection
SIMBAD_KNOWN = ("EB*", "SB*", "El*", "Pl", "Pl?")
SIMBAD_CAUTION = ("**", "V*", "BY*", "RS*", "Ro*", "Er*", "Pu*", "dS*", "RR*", "LP*", "gD*", "cC*")


def _vsx_is_eclipsing(vtype: str) -> bool:
    parts = [t.strip().upper() for t in (vtype or "").replace("|", "+").replace("/", "+").split("+")]
    return any(t.startswith(VSX_ECLIPSING_PREFIXES) and not t.startswith(("ROT", "RR", "RS", "RV")) for t in parts)


def contamination(gaia: pd.DataFrame, depth: float) -> dict:
    """Which neighbours are bright and close enough to fake this depth if they were eclipsing?

    TESS pixels are 21 arcsec, so a faint eclipsing binary an arcminute away can
    leak a planet-sized dip into the target's aperture.
    """
    from scipy.special import erfc

    if gaia.empty:
        return {"gaia_found": False}
    target = gaia[gaia["sep_arcsec"] < 6.0].sort_values("phot_g_mean_mag").head(1)
    if target.empty:
        return {"gaia_found": False}
    tr = target.iloc[0]
    mag_col = "phot_rp_mean_mag" if pd.notna(tr["phot_rp_mean_mag"]) else "phot_g_mean_mag"
    nb = gaia[gaia["source_id"] != tr["source_id"]].copy()
    dmag = nb[mag_col].fillna(nb["phot_g_mean_mag"]) - tr[mag_col]
    # Fraction of a neighbour's light inside a ~45-arcsec aperture with a ~20-arcsec PSF.
    frac = 0.5 * erfc((nb["sep_arcsec"] - 45.0) / (np.sqrt(2) * 20.0))
    needed = depth * 10 ** (0.4 * dmag) / np.clip(frac, 1e-6, None)
    nb["needed_depth"] = needed
    threats = nb[needed < 1.0].sort_values("needed_depth")
    info = {
        "gaia_found": True, "gaia_id": str(int(tr["source_id"])),
        "ruwe": float(tr["ruwe"]) if pd.notna(tr["ruwe"]) else None,
        "non_single_star": int(tr["non_single_star"]) if pd.notna(tr["non_single_star"]) else 0,
        "gaia_variable": str(tr["phot_variable_flag"]),
        "rv_error_kms": float(tr["radial_velocity_error"]) if pd.notna(tr["radial_velocity_error"]) else None,
        "rv_amplitude_kms": float(tr["rv_amplitude_robust"]) if pd.notna(tr["rv_amplitude_robust"]) else None,
        "rv_epochs": int(tr["rv_nb_transits"]) if pd.notna(tr["rv_nb_transits"]) else 0,
        "gaia_eb_on_target": bool(pd.notna(tr["frequency"])),
        "n_neighbours": int(len(nb)), "n_threats": int(len(threats)),
        "threats": [{"sep_arcsec": round(float(r["sep_arcsec"]), 1), "dmag": round(float(d), 2),
                     "needed_depth_pct": round(float(r["needed_depth"]) * 100, 1),
                     "gaia_eb_period": round(1.0 / float(r["frequency"]), 5) if pd.notna(r["frequency"]) and r["frequency"] > 0 else None}
                    for (_, r), d in zip(threats.head(6).iterrows(), dmag[threats.index[:6]])],
    }
    return info


def novelty(known: Known, cand: dict) -> dict:
    """Run every check for one candidate. Returns what is known about the star and its surroundings."""
    tic, ra, dec, period, depth = cand["tic"], cand["ra"], cand["dec"], cand["period"], cand["depth_ppm"] / 1e6
    out: dict = {"errors": [], "notes": []}
    out["catalog_matches"] = known.match(tic, ra, dec, period)
    reasons = []
    for mt in out["catalog_matches"]:
        if mt["same_star"]:
            reasons.append(f"star already listed as {mt['label']} ({mt['source']}, {mt['disp']})")
        elif mt["period_match"]:
            reasons.append(f"same period as {mt['label']} ({mt['source']}) {mt['sep_arcmin']}' away")
    try:
        out["vsx"] = vsx_cone(ra, dec)
        for v in out["vsx"]:
            on_target = v["sep_arcsec"] < 12.0
            same_period = period_related(period, v["period"]) or (v["period"] and period_related(period, 2 * v["period"]))
            if same_period:
                where = "on the target" if on_target else f"{v['sep_arcsec']:.0f}\" away"
                reasons.append(f"same period as catalogued variable {v['name']} (type {v['type'] or '?'}) {where}")
            elif on_target and _vsx_is_eclipsing(v["type"]):
                reasons.append(f"target is the catalogued eclipsing variable {v['name']} (type {v['type']})")
            elif on_target:
                # Spots, rotation or pulsation on the host say nothing about a transiting companion.
                out["notes"].append(f"target is a catalogued variable ({v['name']}, type {v['type'] or '?'}"
                                    + (f", period {v['period']:.3f} d)" if v["period"] else ")"))
    except Exception as exc:
        out["errors"].append(f"VSX: {exc}"[:120])
    try:
        out["simbad"] = simbad_cone(ra, dec)
        for s in out["simbad"]:
            if s["sep_arcsec"] < 8.0:
                out["simbad_target"] = s
                if s["otype"] in SIMBAD_KNOWN:
                    reasons.append(f"SIMBAD classifies the target as {s['otype']} ({s['name']})")
                elif s["otype"] in SIMBAD_CAUTION:
                    out["notes"].append(f"SIMBAD classifies the target as {s['otype']} ({s['name']})")
                break
    except Exception as exc:
        out["errors"].append(f"SIMBAD: {exc}"[:120])
    try:
        gaia = gaia_cone(ra, dec)
        out["gaia"] = contamination(gaia, depth)
        g = out["gaia"]
        if g.get("gaia_eb_on_target"):
            reasons.append("Gaia DR3 lists the target as an eclipsing binary")
        for th in g.get("threats", []):
            if th["gaia_eb_period"] and (period_related(period, th["gaia_eb_period"]) or period_related(period, 2 * th["gaia_eb_period"])):
                reasons.append(f"Gaia eclipsing binary with matching period {th['sep_arcsec']}\" away")
    except Exception as exc:
        out["errors"].append(f"Gaia: {exc}"[:120])
    out["known_reasons"] = reasons
    out["is_new"] = len(reasons) == 0 and not out["errors"]
    return json.loads(json.dumps(out, default=str))


def neighbour_check(cand: dict, radius_arcmin: float = 3.0, tmag_limit: float = 13.5) -> list[dict]:
    """Do neighbouring stars show the same dip, and which star loses the most light?

    TESS blends stars within about an arcminute, so one eclipsing source leaves a dip in
    several light curves. Each light curve is normalised to its own star, so depths are
    not comparable directly; the absolute flux drop (depth x catalogue brightness) is, and
    it is largest for the star closest to the true source.
    """
    from .pipeline import load_star
    from .vetting import box_depth

    req = {"service": "Mast.Catalogs.Tic.Cone", "format": "json", "pagesize": 5000, "page": 1,
           "params": {"ra": cand["ra"], "dec": cand["dec"], "radius": radius_arcmin / 60.0}}
    rows = _http("https://mast.stsci.edu/api/v0/invoke", data={"request": json.dumps(req)}).json().get("data", [])
    target_drop = cand["depth_ppm"] * 10 ** (-0.4 * float(cand["tmag"]))
    out = []
    for row in rows:
        if int(row["ID"]) == int(cand["tic"]) or row.get("Tmag") is None or row["Tmag"] > tmag_limit:
            continue
        if row.get("disposition") in ("ARTIFACT", "DUPLICATE"):
            continue
        lc, _, _ = load_star(int(row["ID"]), cand["sectors"], window_days=cand.get("detrend_window_days") or 1.0)
        if lc is None or len(lc) < 300:
            continue
        depth, err = box_depth(lc.t, lc.f, 1.0 / lc.e**2, cand["period"], cand["t0"], cand["duration"])
        if not np.isfinite(depth):
            continue
        sep = float(np.hypot((row["ra"] - cand["ra"]) * np.cos(np.radians(cand["dec"])), row["dec"] - cand["dec"]) * 3600.0)
        out.append({"tic": int(row["ID"]), "sep_arcsec": round(sep, 1), "tmag": round(float(row["Tmag"]), 2),
                    "depth_ppm": round(depth * 1e6, 0), "sigma": round(depth / err, 1),
                    "flux_drop_ratio": round(depth * 1e6 * 10 ** (-0.4 * float(row["Tmag"])) / target_drop, 2)})
    return sorted(out, key=lambda d: d["sep_arcsec"])
