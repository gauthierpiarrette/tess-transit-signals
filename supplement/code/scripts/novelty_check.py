"""Has anybody listed these candidates before? The checks made "by hand" in the paper, written down.

    .venv/bin/python scripts/novelty_check.py results/sgc results/sgc_north results/sgc_south

For every candidate that passes the second stage:

1. the TOI, confirmed-planet and K2 tables of the NASA Exoplanet Archive and the community
   candidates (CTOIs) of ExoFOP, downloaded whole and matched here by TIC number and within 15";
2. the star's own page at ExoFOP-TESS: TOIs, CTOIs, follow-up observations and files uploaded;
3. SIMBAD: every object within 15", its type, its number of references and their titles;
4. the candidate lists of DIAmante (Montalto et al. 2020) and DTARPS-S (Melton et al. 2024),
   downloaded whole from VizieR and matched here by TIC number;
5. the tables of the RAVEN search of TESS-SPOC FFI light curves (Lafarga et al. 2026, MNRAS, Zenodo record
   19661443): validated planets, vetted candidates and the larger list of signals that its first classifier
   keeps, downloaded whole and matched here by TIC number, with the period found there.

Steps 1, 4 and 5 send nothing about the candidates. Step 2 sends the TIC number of each candidate
to ExoFOP and step 3 its position to SIMBAD, as the cross-match of the pipeline already does. Writes results/validation/novelty_check.json. It cannot see threshold-crossing events
that the TESS teams have not published.
"""
from __future__ import annotations

import io
import json
import os
import sys
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import requests

warnings.filterwarnings("ignore")

from newstars.catalogs import load_bulk  # noqa: E402

TAG = os.environ.get("NEWSTARS_TAG", "")
UA = {"User-Agent": "newstars-transit-search/0.1"}
NEAR = 15.0                                   # arcsec
SIMBAD = "https://simbad.cfa.harvard.edu/simbad/sim-tap/sync"
VIZIER = ("https://vizier.cfa.harvard.edu/viz-bin/asu-tsv", "https://vizier.cds.unistra.fr/viz-bin/asu-tsv")
LISTS = {"DIAmante (Montalto et al. 2020)": "J/MNRAS/498/1726", "DTARPS-S (Melton et al. 2024)": "J/AJ/167/203"}


def get(urls, **kw) -> requests.Response:
    last, method = None, kw.pop("method", "GET")
    for attempt in range(3):
        for url in ([urls] if isinstance(urls, str) else urls):
            try:
                r = requests.request(method, url, headers=UA, timeout=180, **kw)
                if r.status_code == 200:
                    return r
                last = RuntimeError(f"{url}: HTTP {r.status_code}")
            except Exception as exc:  # noqa: BLE001
                last = exc
        time.sleep(5 * (attempt + 1))
    raise RuntimeError(f"no answer: {last!r}")


def sep_arcsec(ra, dec, ra0: float, dec0: float):
    return np.hypot((np.asarray(ra, float) - ra0) * np.cos(np.radians(dec0)), np.asarray(dec, float) - dec0) * 3600.0


def tic_numbers(series) -> np.ndarray:
    return pd.to_numeric(series.astype(str).str.replace("TIC", "", regex=False).str.strip(), errors="coerce").to_numpy()


def bulk_tables() -> dict[str, pd.DataFrame]:
    out = {}
    for name in ("toi", "planets", "k2", "ctoi"):
        out[name] = load_bulk(name, refresh=True)
    return out


def in_bulk(tables: dict[str, pd.DataFrame], tic: int, ra: float, dec: float) -> dict:
    res = {}
    for name, df in tables.items():
        cols = {c.lower(): c for c in df.columns}
        tcol = next((cols[k] for k in ("tid", "tic_id", "tic id", "tic") if k in cols), None)
        rcol, dcol = next((cols[k] for k in ("ra",) if k in cols), None), next((cols[k] for k in ("dec",) if k in cols), None)
        hit = pd.Series(False, index=df.index)
        if tcol is not None:
            hit |= tic_numbers(df[tcol]) == tic
        if rcol is not None and dcol is not None:
            ra_d, dec_d = pd.to_numeric(df[rcol], errors="coerce"), pd.to_numeric(df[dcol], errors="coerce")
            if ra_d.notna().mean() > 0.5:                 # the CTOI table gives sexagesimal positions; there the TIC number is used alone
                hit |= pd.Series(sep_arcsec(ra_d, dec_d, ra, dec) <= NEAR, index=df.index).fillna(False)
        res[name] = df[hit].iloc[:, :6].astype(str).to_dict("records")
    return res


def exofop(tic: int) -> dict:
    d = get("https://exofop.ipac.caltech.edu/tess/target.php", params={"id": str(tic), "json": ""}).json()
    names = (d.get("basic_info") or {}).get("star_names")
    return dict(tois=[t.get("toi") for t in d.get("tois") or []], ctois=[t.get("ctoi") or t.get("toi") for t in d.get("ctois") or []],
                confirmed_planets=(d.get("basic_info") or {}).get("confirmed_planets"),
                n_planet_parameters=len(d.get("planet_parameters") or []), n_imaging=len(d.get("imaging") or []),
                n_spectroscopy=len(d.get("spectroscopy") or []), n_time_series=len(d.get("time_series") or []),
                n_stellar_companions=len(d.get("stellar_companions") or []), n_files=len(d.get("files") or []),
                files=[f"{f.get('ftype')}: {f.get('fdesc')} ({f.get('fuser')}, {f.get('fdate')})" for f in (d.get("files") or [])[:10]],
                star_names=names)


def simbad(ra: float, dec: float) -> list[dict]:
    def ask(query: str) -> pd.DataFrame:
        r = get(SIMBAD, method="POST", data={"request": "doQuery", "lang": "ADQL", "format": "csv", "query": query})
        return pd.read_csv(io.StringIO(r.text))

    objs = ask("SELECT oid, main_id, otype, ra, dec, nbref FROM basic WHERE CONTAINS(POINT('ICRS',ra,dec),"
               f"CIRCLE('ICRS',{ra:.6f},{dec:.6f},{NEAR / 3600:.6f}))=1")
    out = []
    for _, o in objs.iterrows():
        refs = ask(f"SELECT TOP 40 bibcode, title FROM ref JOIN has_ref ON oidbibref = oidbib WHERE oidref = {int(o['oid'])} ORDER BY bibcode DESC")
        out.append(dict(name=str(o["main_id"]), otype=str(o["otype"]), sep_arcsec=round(float(sep_arcsec(o["ra"], o["dec"], ra, dec)), 1), n_refs=int(o["nbref"]) if np.isfinite(o["nbref"]) else 0,
                        refs=[f"{b}: {t}" for b, t in zip(refs["bibcode"], refs["title"])]))
    return sorted(out, key=lambda d: d["sep_arcsec"])


RAVEN = "https://zenodo.org/api/records/19661443"
RAVEN_TABLES = {"val_table.csv": "validated planet", "vet_table.csv": "vetted candidate", "val_rp8_table.csv": "validated, larger than 8 Earth radii",
                "nsfp09_table.csv": "signal kept by the first classifier"}


def raven_tables() -> dict[int, list[dict]]:
    """Star -> its entries in the tables of the RAVEN search (which table, period in days)."""
    out: dict[int, list[dict]] = {}
    files = {f["key"]: f for f in get(RAVEN).json().get("files", [])}
    for name, label in RAVEN_TABLES.items():
        f = files[name]
        t = pd.read_csv(io.BytesIO(get(f.get("links", {}).get("self") or f"{RAVEN}/files/{name}/content").content), low_memory=False)
        for tic, per in zip(pd.to_numeric(t["ticid"], errors="coerce"), t["bls_per"]):
            if np.isfinite(tic):
                out.setdefault(int(tic), []).append(dict(table=label, period=float(per)))
        print(f"RAVEN {name}: {len(t)} rows", flush=True)
    return out


def published_lists() -> dict[str, set[int]]:
    """Every TIC number that appears in any table of the two published candidate lists."""
    out = {}
    for label, source in LISTS.items():
        text = get(VIZIER, params={"-source": source, "-out.max": "unlimited", "-out.all": ""}).text
        tics, header, n_rows = set(), None, 0
        for line in text.splitlines():
            if line.startswith("#") or not line.strip():
                header = None if line.startswith("#Name") or not line.strip() else header
                continue
            cells = line.split("\t")
            if header is None:
                header = cells
                continue
            if set(line.strip()) <= set("-\t ") or len(cells) != len(header):
                continue
            n_rows += 1
            for name, cell in zip(header, cells):
                if "TIC" in name.upper() and cell.strip().isdigit():
                    tics.add(int(cell))
        out[label] = tics
        print(f"{label}: {n_rows} rows, {len(tics)} TIC numbers", flush=True)
    return out


if __name__ == "__main__":
    runs = sys.argv[1:] or ["results/sgc", "results/sgc_north"]
    tables = bulk_tables()
    print({k: len(v) for k, v in tables.items()}, flush=True)
    lists = published_lists()
    raven = raven_tables()
    results = []
    for run in runs:
        for c in json.loads((Path(run) / "candidates.json").read_text()):
            if not (c.get("status") == "new" and (c.get("stress") or {}).get("verdict") == "SURVIVES"):
                continue
            tic, ra, dec = int(c["tic"]), float(c["ra"]), float(c["dec"])
            res = dict(tic=tic, run=run, checked=time.strftime("%Y-%m-%d"), bulk=in_bulk(tables, tic, ra, dec), lists=[k for k, v in lists.items() if tic in v],
                       raven=[{**x, "same_period": bool(abs(x["period"] / float(c["period"]) - 1.0) < 0.01)} for x in raven.get(tic, [])])
            for key, fn in (("exofop", lambda: exofop(tic)), ("simbad", lambda: simbad(ra, dec))):
                try:
                    res[key] = fn()
                except Exception as exc:  # noqa: BLE001
                    res[key] = dict(error=repr(exc)[:200])
            results.append(res)
            Path(f"results/validation/novelty_check{TAG}.json").write_text(json.dumps(results, indent=1))
            e, s = res["exofop"], res["simbad"]
            print(f"TIC {tic}: tables {dict((k, len(v)) for k, v in res['bulk'].items())} | lists {res['lists'] or 'none'} | RAVEN "
                  + ("; ".join(f"{x['table']} at {x['period']:.4f} d" + (" (our period)" if x["same_period"] else "") for x in res["raven"]) or "none") + " | "
                  + (f"ExoFOP TOIs {e['tois']}, CTOIs {e['ctois']}, imaging {e['n_imaging']}, spectra {e['n_spectroscopy']}, time series {e['n_time_series']}, files {e['n_files']}"
                     if "error" not in e else f"ExoFOP FAILED {e['error']}"), flush=True)
            if isinstance(s, list):
                for o in s:
                    print(f"   SIMBAD {o['name']} ({o['otype']}) at {o['sep_arcsec']}\", {o['n_refs']} references" + "".join(f"\n      {x[:150]}" for x in o["refs"][:12]), flush=True)
                if not s:
                    print("   SIMBAD: no object within 15\"", flush=True)
            else:
                print(f"   SIMBAD FAILED {s['error']}", flush=True)
