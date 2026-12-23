"""Single-pass public archive & primary-literature fetch for Paper 1 (V470 Cas).

Fetches strictly public scientific data & open-access primary literature into
`discovery_results/oc_survey/paper1_v470_cas_submission/raw_data/`:
  1. Primary paper PDFs/text:
     - Khruslov & Kusakin (2016, arXiv:1605.01313)
     - Martin, Kovtyukh, Andrievsky & Korotin (2024, A&A 683, L6, open-access)
     - Moschner, Agerer & Splittgerber (1996, IBVS 4332)
  2. Full MAST observations for V470 Cas (TIC 470788176):
     - Lists all matched TESS HLSP/SPOC/QLP products
     - Downloads QLP (preserving SAP_FLUX, KSPSAP_FLUX, DET_FLUX) & TESS-SPOC FITS
     - Downloads TESScut 11x11 raw FFI pixel cutouts for every available sector
  3. Full ZTF IRSA light curves (zg, zr, zi, 2018-2026)
  4. Full ESA Gaia DR3 TAP metadata + vari_cepheid + 63" neighbor catalog +
     Gaia DR3 DataLink epoch photometry (G, BP, RP, 2014-2017)
  5. Official A&A LaTeX class package (`aa.cls`, `aa.bst`) if reachable
"""
from __future__ import annotations

import io
import json
from pathlib import Path
import time
import zipfile
from typing import Any

import requests
from astropy.io import fits
import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[1]
SUB_DIR = REPO_ROOT / "discovery_results" / "oc_survey" / "paper1_v470_cas_submission"
RAW_DIR = SUB_DIR / "raw_data"
LIT_DIR = RAW_DIR / "literature"
TESS_DIR = RAW_DIR / "tess"
CLS_DIR = SUB_DIR / "aa_latex_class"
for d in (RAW_DIR, LIT_DIR, TESS_DIR, CLS_DIR):
    d.mkdir(parents=True, exist_ok=True)

RA_DEG = 23.075710
DEC_DEG = 56.499415
GAIA_SOURCE_ID = 412675610446139520
TIC_ID = 470788176

HEADERS = {"User-Agent": "CAst-OC-Survey/2.7 (Michigan Technological University; astrophysics research)"}


def _download_file(url: str, dst: Path, timeout: int = 90) -> dict[str, Any]:
    if dst.exists() and dst.stat().st_size > 200:
        return {"ok": True, "cached": True, "bytes": dst.stat().st_size, "path": str(dst)}
    try:
        r = requests.get(url, headers=HEADERS, timeout=timeout, allow_redirects=True)
        if r.status_code == 200 and len(r.content) > 200:
            dst.write_bytes(r.content)
            return {"ok": True, "status": 200, "bytes": len(r.content), "path": str(dst)}
        return {"ok": False, "status": r.status_code, "bytes": len(r.content), "url": url}
    except Exception as exc:
        return {"ok": False, "error": f"{type(exc).__name__}: {exc}", "url": url}


def fetch_literature() -> dict[str, Any]:
    out: dict[str, Any] = {}
    targets = {
        "khruslov_kusakin_2016_1605_01313.pdf": "https://arxiv.org/pdf/1605.01313.pdf",
        "martin_2024_aa683_L6.pdf": "https://www.aanda.org/articles/aa/pdf/2024/03/aa49022-23.pdf",
        "moschner_1996_ibvs4332.txt": "https://konkoly.hu/pub/ibvs/4301/4332.txt",
        "moschner_1996_ibvs4332.pdf": "https://konkoly.hu/pub/ibvs/4301/4332.pdf",
    }
    for fname, url in targets.items():
        res = _download_file(url, LIT_DIR / fname, timeout=90)
        out[fname] = res
        print(f"  [LIT] {fname}: {res}")
    return out


def fetch_ztf_all_bands() -> dict[str, Any]:
    out: dict[str, Any] = {}
    for band in ("zg", "zr", "zi"):
        url = (
            "https://irsa.ipac.caltech.edu/cgi-bin/ZTF/nph_light_curves"
            f"?POS=CIRCLE+{RA_DEG:.6f}+{DEC_DEG:.6f}+0.0014&BANDNAME={band}&FORMAT=csv"
        )
        dst = RAW_DIR / f"ztf_{band}.csv"
        res = _download_file(url, dst, timeout=90)
        if res.get("ok"):
            try:
                df = pd.read_csv(dst)
                res["rows"] = int(len(df))
                if "catflags" in df.columns:
                    res["clean_rows"] = int((df["catflags"] == 0).sum())
            except Exception as exc:
                res["parse_err"] = str(exc)
        out[band] = res
        print(f"  [ZTF] {band}: {res}")
    return out


def fetch_gaia_full() -> dict[str, Any]:
    out: dict[str, Any] = {}
    tap_url = "https://gea.esac.esa.int/tap-server/tap/sync"

    # 1. Full source row + vari_cepheid join
    adql_src = f"""
    SELECT s.source_id, s.ra, s.dec, s.parallax, s.parallax_error, s.parallax_over_error,
           s.pmra, s.pmdec, s.ruwe, s.astrometric_excess_noise, s.astrometric_excess_noise_sig,
           s.astrometric_params_solved, s.ipd_gof_harmonic_amplitude, s.ipd_frac_multi_peak,
           s.ipd_frac_odd_win, s.phot_g_mean_mag, s.phot_bp_mean_mag, s.phot_rp_mean_mag,
           s.bp_rp, s.phot_bp_rp_excess_factor, s.radial_velocity, s.radial_velocity_error,
           s.rv_nb_transits, s.rv_amplitude_robust, s.rv_chisq_pvalue,
           s.non_single_star, s.has_epoch_photometry, s.has_epoch_rv,
           s.teff_gspphot, s.logg_gspphot, s.mh_gspphot, s.ag_gspphot, s.ebpminrp_gspphot,
           s.distance_gspphot,
           vc.pf, vc.p1_o, vc.p2_o, vc.type_best_classification, vc.mode_best_classification,
           vc.multi_mode_best_classification, vc.int_average_g, vc.int_average_bp, vc.int_average_rp,
           vc.peak_to_peak_g, vc.r21_g, vc.phi21_g, vc.r31_g, vc.phi31_g,
           vc.num_clean_epochs_g, vc.metallicity, vc.metallicity_error
    FROM gaiadr3.gaia_source AS s
    LEFT JOIN gaiadr3.vari_cepheid AS vc ON s.source_id = vc.source_id
    WHERE s.source_id = {GAIA_SOURCE_ID}
    """
    r = requests.post(
        tap_url,
        data={"REQUEST": "doQuery", "LANG": "ADQL", "FORMAT": "json", "QUERY": adql_src},
        headers=HEADERS,
        timeout=90,
    )
    if r.status_code == 200:
        js = r.json()
        cols = [m["name"] for m in js["metadata"]]
        rows = [dict(zip(cols, row)) for row in js["data"]]
        (RAW_DIR / "gaia_dr3_source_full.json").write_text(json.dumps(rows, indent=2), encoding="utf-8")
        out["source_rows"] = len(rows)
        out["source_preview"] = rows[0] if rows else {}
        print(f"  [GAIA] source_full: {len(rows)} row(s), ruwe={out['source_preview'].get('ruwe')}, has_epoch_phot={out['source_preview'].get('has_epoch_photometry')}, vc_mode={out['source_preview'].get('mode_best_classification')}")
    else:
        out["source_err"] = r.status_code

    # 2. All Gaia DR3 neighbors within 84" (4 TESS pixels!) for exact TESS aperture contamination
    adql_nbr = f"""
    SELECT source_id, ra, dec, phot_g_mean_mag, phot_rp_mean_mag, bp_rp, parallax, ruwe,
           DISTANCE(POINT({RA_DEG:.6f}, {DEC_DEG:.6f}), POINT(ra, dec)) * 3600.0 AS sep_arcsec
    FROM gaiadr3.gaia_source
    WHERE 1 = CONTAINS(POINT(ra, dec), CIRCLE({RA_DEG:.6f}, {DEC_DEG:.6f}, 0.0234))
    ORDER BY sep_arcsec ASC
    """
    r2 = requests.post(
        tap_url,
        data={"REQUEST": "doQuery", "LANG": "ADQL", "FORMAT": "csv", "QUERY": adql_nbr},
        headers=HEADERS,
        timeout=90,
    )
    if r2.status_code == 200:
        (RAW_DIR / "gaia_dr3_neighbors_84arcsec.csv").write_text(r2.text, encoding="utf-8")
        df_n = pd.read_csv(io.StringIO(r2.text))
        out["neighbors_count"] = int(len(df_n))
        print(f"  [GAIA] neighbors within 84\": {len(df_n)} stars (brightest neighbor G={df_n.iloc[1]['phot_g_mean_mag'] if len(df_n) > 1 else 'none'})")
    else:
        out["neighbors_err"] = r2.status_code

    # 3. Gaia DR3 DataLink Epoch Photometry (G, BP, RP, 2014-2017!)
    dl_url = f"https://gea.esac.esa.int/data-server/data?ID=Gaia+DR3+{GAIA_SOURCE_ID}&RETRIEVAL_TYPE=EPOCH_PHOTOMETRY&FORMAT=CSV"
    res_ep = _download_file(dl_url, RAW_DIR / "gaia_dr3_epoch_photometry.csv", timeout=90)
    if res_ep.get("ok"):
        try:
            df_ep = pd.read_csv(RAW_DIR / "gaia_dr3_epoch_photometry.csv")
            res_ep["rows"] = int(len(df_ep))
            if "band" in df_ep.columns:
                res_ep["bands"] = df_ep["band"].value_counts().to_dict()
        except Exception as exc:
            res_ep["parse_err"] = str(exc)
    out["epoch_photometry"] = res_ep
    print(f"  [GAIA] epoch_photometry: {res_ep}")
    return out


def fetch_tess_all_and_tesscut() -> dict[str, Any]:
    from astroquery.mast import Observations, Tesscut
    from astropy.coordinates import SkyCoord
    import astropy.units as u

    out: dict[str, Any] = {}
    coord = SkyCoord(RA_DEG * u.deg, DEC_DEG * u.deg, frame="icrs")

    # 1. Query all TESS observations & products from MAST
    obs = Observations.query_region(coord, radius=10 * u.arcsec)
    tess_obs = obs[obs["obs_collection"] == "TESS"]
    obs_list = []
    for row in tess_obs:
        obs_list.append(
            {
                "obs_id": str(row["obs_id"]),
                "provenance_name": str(row["provenance_name"]),
                "t_min": float(row["t_min"]) if row["t_min"] is not None else None,
                "t_max": float(row["t_max"]) if row["t_max"] is not None else None,
                "exptime": float(row["t_exptime"]) if row["t_exptime"] is not None else None,
                "dataURL": str(row["dataURL"]),
            }
        )
    (TESS_DIR / "mast_tess_observations.json").write_text(json.dumps(obs_list, indent=2), encoding="utf-8")
    out["mast_obs_count"] = len(obs_list)
    print(f"  [MAST] Matched TESS observations: {len(obs_list)} -> {[o['provenance_name'] + ':' + o['obs_id'][:35] for o in obs_list]}")

    # Download ALL QLP, TESS-SPOC, and SPOC light-curve FITS (direct via MAST dataURL / products)
    downloaded_fits: list[str] = []
    for row in tess_obs:
        prov = str(row["provenance_name"]).upper()
        if prov not in ("QLP", "TESS-SPOC", "SPOC", "GSFC-ELEANOR-LITE", "CDIPS"):
            continue
        obs_id = str(row["obs_id"])
        data_url = str(row["dataURL"])
        if data_url.startswith("mast:"):
            http_url = "https://mast.stsci.edu/api/v0.1/Download/file?uri=" + data_url
            dst = TESS_DIR / f"{prov.lower()}_{obs_id}.fits"
            if data_url.lower().endswith(".fits") or data_url.lower().endswith(".fits.gz"):
                res = _download_file(http_url, dst, timeout=120)
                if res.get("ok"):
                    downloaded_fits.append(dst.name)
                    print(f"    [FITS] {dst.name} ({res['bytes']} B)")
    out["downloaded_fits"] = downloaded_fits

    # 2. TESScut: query ALL sectors and download 11x11 raw FFI pixel cutouts!
    sec_tbl = Tesscut.get_sectors(coordinates=coord)
    sec_info = []
    for row in sec_tbl:
        sec_num = int(row["sector"])
        sec_info.append(
            {
                "sector": sec_num,
                "sectorName": str(row["sectorName"]),
                "camera": int(row["camera"]),
                "ccd": int(row["ccd"]),
            }
        )
    out["tesscut_sectors"] = sec_info
    print(f"  [TESSCUT] Available sectors: {[s['sector'] for s in sec_info]}")

    cutout_files = []
    for s in sec_info:
        sec_num = s["sector"]
        dst = TESS_DIR / f"tesscut_s{sec_num:04d}_11x11.fits"
        if dst.exists() and dst.stat().st_size > 10000:
            cutout_files.append(dst.name)
            print(f"    [TESSCUT] cached {dst.name} ({dst.stat().st_size} B)")
            continue
        try:
            url = (
                f"https://mast.stsci.edu/tesscut/api/v0.1/astrocut"
                f"?ra={RA_DEG:.6f}&dec={DEC_DEG:.6f}&y=11&x=11&sector={sec_num}"
            )
            r = requests.get(url, headers=HEADERS, timeout=180)
            if r.status_code == 200 and len(r.content) > 5000:
                zf = zipfile.ZipFile(io.BytesIO(r.content))
                fits_names = [n for n in zf.namelist() if n.lower().endswith(".fits")]
                if fits_names:
                    dst.write_bytes(zf.read(fits_names[0]))
                    cutout_files.append(dst.name)
                    print(f"    [TESSCUT] downloaded {dst.name} ({dst.stat().st_size} B)")
                else:
                    print(f"    [TESSCUT] S{sec_num}: zip had no FITS: {zf.namelist()}")
            else:
                print(f"    [TESSCUT] S{sec_num}: HTTP {r.status_code}, {len(r.content)} B")
        except Exception as exc:
            print(f"    [TESSCUT] S{sec_num}: ERROR {type(exc).__name__}: {exc}")
    out["tesscut_files"] = cutout_files
    return out


def fetch_aa_latex_class() -> dict[str, Any]:
    """Fetch official A&A LaTeX macro package (aa.cls, aa.bst) from aanda.org."""
    urls = [
        "https://ftp.edpsciences.org/pub/aa/aa-package.zip",
        "https://www.aanda.org/doc_journal/instructions/aa-package.zip",
    ]
    zip_dst = CLS_DIR / "aa-package.zip"
    for url in urls:
        res = _download_file(url, zip_dst, timeout=60)
        if res.get("ok"):
            try:
                with zipfile.ZipFile(zip_dst, "r") as zf:
                    zf.extractall(CLS_DIR)
                extracted = [p.name for p in CLS_DIR.rglob("*") if p.is_file()]
                print(f"  [AA-CLS] extracted {len(extracted)} files from {url}")
                return {"ok": True, "url": url, "files": extracted[:30]}
            except Exception as exc:
                print(f"  [AA-CLS] unzip failed: {exc}")
    return {"ok": False}


def main() -> None:
    t0 = time.time()
    summary: dict[str, Any] = {"timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}
    print("=== 1. Fetching Primary Literature ===")
    summary["literature"] = fetch_literature()
    print("=== 2. Fetching ZTF zg / zr / zi ===")
    summary["ztf"] = fetch_ztf_all_bands()
    print("=== 3. Fetching Full Gaia DR3 + Epoch Photometry + Neighbors ===")
    summary["gaia"] = fetch_gaia_full()
    print("=== 4. Fetching MAST TESS Products & Raw TESScut Cutouts ===")
    summary["tess"] = fetch_tess_all_and_tesscut()
    print("=== 5. Fetching Official A&A LaTeX Class ===")
    summary["aa_class"] = fetch_aa_latex_class()
    summary["elapsed_s"] = round(time.time() - t0, 2)
    (RAW_DIR / "fetch_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"=== DONE in {summary['elapsed_s']} s ===")


if __name__ == "__main__":
    main()
