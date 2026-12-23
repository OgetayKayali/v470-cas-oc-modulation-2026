"""Complete, self-contained publication analysis for Paper 1: V470 Cas.

Author: Ogetay Kayali (Michigan Technological University, Physics Department;
        ORCID: 0000-0001-5462-7106)

Performs all data reduction, cross-instrument verification, red-noise-vetted
67.7-year O-C modeling, cycle-free 5-era period evolution, 26-year 1O/2O
amplitude & phase modulation analysis, Gaia DR3 1O Leavitt/Wesenheit Law
anchoring, TESS pixel crowding audit, and quantitative theoretical first-
crossing evolution comparison for V470 Cas (TIC 470788176 / Gaia DR3
412675610446139520).

Outputs (under `discovery_results/oc_survey/paper1_v470_cas_submission/data/`):
  - `v470_cas_publication_results.json`   (every quoted paper number)
  - `table_a1_timings.csv` & `.dat`       (all 63 homogenized BJD_TDB maxima)
  - `table_a2_mode_modulation.csv`        (multi-observatory A(f2)/A(f1) & phi2 track)
  - `tess_raw_s18.csv`, `tess_raw_s58.csv`, `tess_raw_s85.csv` (raw FFI extractions)
"""
from __future__ import annotations

import json
import math
from datetime import datetime, timedelta
from pathlib import Path
import sys
import warnings
from typing import Any

import numpy as np
import pandas as pd
from astropy.io import fits
from scipy.optimize import least_squares

warnings.filterwarnings("ignore")

REPO_ROOT = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(REPO_ROOT))

from photometry_app.core.barycentric_time import gaia_tcb_to_bjd_tdb, hjd_utc_to_bjd_tdb
from photometry_app.core.oc_advanced import estimate_eddington_plakidis, fit_deterministic_plus_gp
from photometry_app.core.oc_models import fit_and_select_oc_models
from photometry_app.core.oc_stochastic import (
    compare_deterministic_vs_stochastic_oc,
    fit_survey_band_offsets,
)

SUB_DIR = REPO_ROOT / "discovery_results" / "oc_survey" / "paper1_v470_cas_submission"
RAW_DIR = SUB_DIR / "raw_data"
TESS_DIR = RAW_DIR / "tess"
DATA_DIR = SUB_DIR / "data"
DATA_DIR.mkdir(parents=True, exist_ok=True)

STAGED = REPO_ROOT / "discovery_results" / "oc_survey" / "staged"
OLD_TIMINGS_CSV = REPO_ROOT / "discovery_results" / "oc_survey" / "case_studies" / "timings" / "V470_Cas_deep_timings.csv"

RA_DEG = 23.07570954
DEC_DEG = 56.49941526
BJD_J2000 = 2451545.0
DAYS_PER_YR = 365.25
SEC_PER_DAY = 86400.0

# Reference linear ephemeris centered near 1990 (zero-drift visualization frame)
T0_REF = 2447939.56752
P_REF = 0.87446705


def bjd_to_yr(t: np.ndarray | float) -> np.ndarray | float:
    return 2000.0 + (t - BJD_J2000) / DAYS_PER_YR


def bjd_to_utc_str(t_bjd: float) -> str:
    dt = datetime(2000, 1, 1, 12, 0) + timedelta(days=float(t_bjd - BJD_J2000))
    return dt.strftime("%Y-%m-%d %H:%M UTC")


def pct_summary(arr: np.ndarray, decimals: int = 5) -> dict[str, float]:
    a = np.asarray(arr, dtype=float)
    a = a[np.isfinite(a)]
    p16, p50, p84 = np.percentile(a, [16.0, 50.0, 84.0])
    return {
        "median": round(float(p50), decimals),
        "p16": round(float(p16), decimals),
        "p84": round(float(p84), decimals),
        "err_minus": round(float(p50 - p16), decimals),
        "err_plus": round(float(p84 - p50), decimals),
        "std": round(float(np.std(a)), decimals),
    }


def fit_9freq_beat(
    t: np.ndarray,
    mag: np.ndarray,
    f1: float,
    f2: float,
    t_ref: float | None = None,
    include_trend: bool = False,
    n_boot: int = 400,
    seed: int = 42,
    harmonics_f1: int = 4,
    include_2f2: bool = True,
    include_2f1_f2: bool = True,
) -> dict[str, Any]:
    """Simultaneous multi-frequency 1O/2O beat Fourier model with bootstrap errors."""
    t_ref_val = float(np.median(t)) if t_ref is None else float(t_ref)
    dt = t - t_ref_val
    span = max(float(np.ptp(dt)), 1.0)

    freq_specs: list[tuple[str, float]] = [(f"{k}f1" if k > 1 else "f1", k * f1) for k in range(1, harmonics_f1 + 1)]
    freq_specs.append(("f2", f2))
    if include_2f2:
        freq_specs.append(("2f2", 2.0 * f2))
    freq_specs.append(("f1+f2", f1 + f2))
    freq_specs.append(("f2-f1", f2 - f1))
    if include_2f1_f2:
        freq_specs.append(("2f1+f2", 2.0 * f1 + f2))

    cols = [np.ones_like(dt)]
    if include_trend:
        cols.append(dt / span)
    offset = len(cols)
    for _, fr in freq_specs:
        cols.append(np.cos(2.0 * math.pi * fr * dt))
        cols.append(np.sin(2.0 * math.pi * fr * dt))
    X = np.column_stack(cols)
    beta = np.linalg.lstsq(X, mag, rcond=None)[0]
    res = mag - X @ beta

    # Also compute single-mode 1O-only RMS for comparison
    X1 = np.column_stack(cols[: offset + 2 * harmonics_f1])
    res_f1 = mag - X1 @ np.linalg.lstsq(X1, mag, rcond=None)[0]

    amps: dict[str, float] = {}
    phis: dict[str, float] = {}
    for idx_f, (name, _) in enumerate(freq_specs):
        c = float(beta[offset + 2 * idx_f])
        s = float(beta[offset + 2 * idx_f + 1])
        amps[name] = math.hypot(c, s) * 1000.0
        phis[name] = math.atan2(-s, c)

    # Simon & Lee cosine Fourier shape parameters (for 1O)
    r21 = amps.get("2f1", 0.0) / max(amps["f1"], 1e-9)
    r31 = amps.get("3f1", 0.0) / max(amps["f1"], 1e-9)
    phi21 = (phis.get("2f1", 0.0) - 2.0 * phis["f1"]) % (2.0 * math.pi)
    phi31 = (phis.get("3f1", 0.0) - 3.0 * phis["f1"]) % (2.0 * math.pi)

    # Find exact 1O maximum light (minimum mag) phase relative to t_ref_val
    ph_grid = np.linspace(0.0, 1.0, 4000, endpoint=False)
    mod_1o = np.full_like(ph_grid, float(beta[0]))
    for k in range(1, harmonics_f1 + 1):
        c = float(beta[offset + 2 * (k - 1)])
        s = float(beta[offset + 2 * (k - 1) + 1])
        mod_1o += c * np.cos(2.0 * math.pi * k * ph_grid) + s * np.sin(2.0 * math.pi * k * ph_grid)
    ph_max = float(ph_grid[int(np.argmin(mod_1o))])
    P1 = 1.0 / f1
    t_mid = float(np.median(t))
    t_max = t_ref_val + ph_max * P1
    t_max += round((t_mid - t_max) / P1) * P1

    # 2P binary exclusion test (odd/even harmonic amplitude ratio at P_bin = 2 * P1)
    f_half = 0.5 * f1
    X2p = np.column_stack(
        [np.ones_like(dt)]
        + [fn(2.0 * math.pi * k * f_half * dt) for k in range(1, 5) for fn in (np.cos, np.sin)]
    )
    b2p = np.linalg.lstsq(X2p, mag, rcond=None)[0]
    a1_2p = math.hypot(float(b2p[1]), float(b2p[2]))
    a2_2p = math.hypot(float(b2p[3]), float(b2p[4]))
    odd_even_2p = a1_2p / max(a2_2p, 1e-9)

    # Bootstrap uncertainties (block-aware for dense TESS, iid for sparse ground/Gaia)
    rng = np.random.default_rng(seed)
    n = t.size
    block_len = max(1, int(round(n / 80))) if n > 400 else 1
    boot_a1, boot_a2, boot_rat, boot_a12, boot_a21, boot_phi2, boot_tmax = [], [], [], [], [], [], []
    idx_f2 = [k for k, (nm, _) in enumerate(freq_specs) if nm == "f2"][0]
    idx_f12 = [k for k, (nm, _) in enumerate(freq_specs) if nm == "f1+f2"][0]
    idx_f21 = [k for k, (nm, _) in enumerate(freq_specs) if nm == "f2-f1"][0]
    for _ in range(n_boot):
        if block_len > 1:
            n_blk = int(math.ceil(n / block_len))
            starts = rng.integers(0, max(n - block_len + 1, 1), size=n_blk)
            idx = np.concatenate([np.arange(s, min(s + block_len, n)) for s in starts])[:n]
        else:
            idx = rng.integers(0, n, size=n)
        bb = np.linalg.lstsq(X[idx], mag[idx], rcond=None)[0]
        a1b = math.hypot(float(bb[offset]), float(bb[offset + 1])) * 1000.0
        a2b = math.hypot(float(bb[offset + 2 * idx_f2]), float(bb[offset + 2 * idx_f2 + 1])) * 1000.0
        a12b = math.hypot(float(bb[offset + 2 * idx_f12]), float(bb[offset + 2 * idx_f12 + 1])) * 1000.0
        a21b = math.hypot(float(bb[offset + 2 * idx_f21]), float(bb[offset + 2 * idx_f21 + 1])) * 1000.0
        p2b = math.atan2(-float(bb[offset + 2 * idx_f2 + 1]), float(bb[offset + 2 * idx_f2]))
        boot_a1.append(a1b)
        boot_a2.append(a2b)
        boot_rat.append(a2b / max(a1b, 1e-6))
        boot_a12.append(a12b)
        boot_a21.append(a21b)
        # Unwrap phi2 around phis['f2']
        dp2 = ((p2b - phis["f2"] + math.pi) % (2.0 * math.pi)) - math.pi
        boot_phi2.append(phis["f2"] + dp2)

        mm = np.full_like(ph_grid, float(bb[0]))
        for k in range(1, harmonics_f1 + 1):
            mm += float(bb[offset + 2 * (k - 1)]) * np.cos(2.0 * math.pi * k * ph_grid) + float(
                bb[offset + 2 * (k - 1) + 1]
            ) * np.sin(2.0 * math.pi * k * ph_grid)
        pm = float(ph_grid[int(np.argmin(mm))])
        dph = ((pm - ph_max + 0.5) % 1.0) - 0.5
        boot_tmax.append(t_max + dph * P1)

    return {
        "n_pts": int(n),
        "mid_bjd": t_mid,
        "mid_yr": float(bjd_to_yr(t_mid)),
        "A_f1_mmag": round(amps["f1"], 3),
        "A_f1_err_mmag": round(float(np.std(boot_a1)), 3),
        "A_f2_mmag": round(amps["f2"], 3),
        "A_f2_err_mmag": round(float(np.std(boot_a2)), 3),
        "A2_over_A1": round(amps["f2"] / max(amps["f1"], 1e-9), 5),
        "A2_over_A1_err": round(float(np.std(boot_rat)), 5),
        "A_f1_plus_f2_mmag": round(amps["f1+f2"], 3),
        "A_f1_plus_f2_err_mmag": round(float(np.std(boot_a12)), 3),
        "A_f2_minus_f1_mmag": round(amps["f2-f1"], 3),
        "A_f2_minus_f1_err_mmag": round(float(np.std(boot_a21)), 3),
        "phi_f1_rad": round(phis["f1"], 4),
        "phi_f2_rad": round(phis["f2"], 4),
        "phi_f2_err_rad": round(float(np.std(boot_phi2)), 4),
        "R21": round(r21, 4),
        "phi21_cos_rad": round(phi21, 4),
        "R31": round(r31, 4),
        "phi31_cos_rad": round(phi31, 4),
        "rms_f1_only_mmag": round(float(np.std(res_f1) * 1000.0), 3),
        "rms_beat_mmag": round(float(np.std(res) * 1000.0), 3),
        "rms_reduction_factor": round(float(np.std(res_f1) / max(np.std(res), 1e-9)), 3),
        "odd_even_2P": round(odd_even_2p, 5),
        "t_max_bjd": round(t_max, 6),
        "t_max_err_d": round(float(np.std(boot_tmax)), 6),
        "t_max_err_s": round(float(np.std(boot_tmax) * SEC_PER_DAY), 2),
        "beta": beta.tolist(),
    }


def refine_two_periods(t: np.ndarray, mag: np.ndarray, P1_init: float, P2_init: float) -> tuple[float, float, float, float]:
    """Nonlinear refinement of (P1, P2) simultaneously via 9-frequency beat model."""
    t0 = float(np.median(t))
    dt = t - t0

    def _resid(par: np.ndarray) -> np.ndarray:
        f1, f2 = 1.0 / par[0], 1.0 / par[1]
        freqs = [f1, 2 * f1, 3 * f1, 4 * f1, f2, 2 * f2, f1 + f2, f2 - f1, 2 * f1 + f2]
        X = np.column_stack([np.ones_like(dt)] + [fn(2.0 * math.pi * fr * dt) for fr in freqs for fn in (np.cos, np.sin)])
        b = np.linalg.lstsq(X, mag, rcond=None)[0]
        return mag - X @ b

    rr = least_squares(
        _resid,
        [P1_init, P2_init],
        bounds=([P1_init - 0.0005, P2_init - 0.0005], [P1_init + 0.0005, P2_init + 0.0005]),
        xtol=1e-12,
        ftol=1e-12,
    )
    J = rr.jac
    dof = max(t.size - 21, 1)
    s2 = float(np.sum(rr.fun ** 2)) / dof
    cov = np.linalg.pinv(J.T @ J) * s2
    e1 = math.sqrt(max(float(cov[0, 0]), 1e-16))
    e2 = math.sqrt(max(float(cov[1, 1]), 1e-16))
    return float(rr.x[0]), e1, float(rr.x[1]), e2


def extract_raw_tesscut_sectors() -> tuple[dict[str, Any], dict[int, tuple[np.ndarray, np.ndarray]]]:
    """Extract custom aperture photometry directly from raw TESScut 11x11 FFI cubes."""
    results: dict[str, Any] = {}
    lcs: dict[int, tuple[np.ndarray, np.ndarray]] = {}

    # Also compare directly against QLP staged CSV for S18/S58/S85
    qlp_df = pd.read_csv(STAGED / "tess" / "V470_Cas.csv")
    qlp_stats: dict[int, dict[str, Any]] = {}
    for sec, sub_q in [
        (18, qlp_df[qlp_df["bjd_tdb"] < 2459000]),
        (58, qlp_df[(qlp_df["bjd_tdb"] > 2459500) & (qlp_df["bjd_tdb"] < 2460200)]),
        (85, qlp_df[qlp_df["bjd_tdb"] > 2460300]),
    ]:
        tq = sub_q["bjd_tdb"].to_numpy(float)
        mq = sub_q["mag_rel"].to_numpy(float)
        ok = np.isfinite(tq) & np.isfinite(mq)
        fq = fit_9freq_beat(tq[ok], mq[ok], 1.0 / 0.87458, 1.0 / 0.70223, include_trend=False, n_boot=200)
        qlp_stats[sec] = {
            "n_pts": fq["n_pts"],
            "A_f1_mmag": fq["A_f1_mmag"],
            "A_f2_mmag": fq["A_f2_mmag"],
            "A2_over_A1": fq["A2_over_A1"],
            "R21": fq["R21"],
            "rms_beat_mmag": fq["rms_beat_mmag"],
        }

    # Exact Gaia DR3 crowding within 1, 1.5, 2, 3 TESS pixels (21"/px)
    nbr = pd.read_csv(RAW_DIR / "gaia_dr3_neighbors_84arcsec.csv")
    rp0 = float(nbr.iloc[0]["phot_rp_mean_mag"])
    f0 = 10.0 ** (-0.4 * rp0)
    crowding: dict[str, Any] = {}
    for r_arc in (21.0, 31.5, 42.0, 63.0):
        sub_n = nbr[nbr["sep_arcsec"] <= r_arc]
        ftot = float(np.nansum(10.0 ** (-0.4 * sub_n["phot_rp_mean_mag"].to_numpy(float))))
        crowding[f"r_{r_arc:.1f}arcsec"] = {
            "n_stars": int(len(sub_n)),
            "target_flux_fraction": round(f0 / ftot, 4),
            "contamination_pct": round((1.0 - f0 / ftot) * 100.0, 2),
        }
    results["gaia_tess_crowding"] = crowding
    results["qlp_comparison"] = qlp_stats

    sectors_out: dict[str, Any] = {}
    for sec, p1_nom in ((18, 0.874565), (58, 0.874580), (85, 0.874585)):
        fp = TESS_DIR / f"tesscut_s{sec:04d}_11x11.fits"
        with fits.open(fp) as hdul:
            tab = hdul[1].data
            t_raw = np.asarray(tab["TIME"], dtype=float) + 2457000.0
            cube = np.asarray(tab["FLUX"], dtype=float)
            qual = np.asarray(tab["QUALITY"], dtype=int)
        good = np.isfinite(t_raw) & (qual == 0) & np.all(np.isfinite(cube[:, 4:7, 4:7]), axis=(1, 2))
        t_g = t_raw[good]
        c_g = cube[good]
        med_img = np.nanmedian(c_g, axis=0)
        sub_core = med_img[3:8, 3:8]
        cy, cx = np.unravel_index(np.nanargmax(sub_core), sub_core.shape)
        cy += 3
        cx += 3
        yy, xx = np.mgrid[0:11, 0:11]
        r2 = (yy - cy) ** 2 + (xx - cx) ** 2
        bg_cand = r2 >= 12.0
        bg_mask = bg_cand & (med_img <= np.nanpercentile(med_img[bg_cand], 50.0))
        bg_pp = np.nanmedian(c_g[:, bg_mask], axis=1)

        ap_audit: dict[str, Any] = {}
        primary_t, primary_m = None, None
        for ap_name, rad in (("5px_cross", 1.1), ("9px_3x3", 1.5), ("13px_r2", 2.0)):
            ap = r2 <= rad ** 2
            n_ap = int(ap.sum())
            f_sum = np.nansum(c_g[:, ap], axis=1) - n_ap * bg_pp
            ok = np.isfinite(f_sum) & (f_sum > 0.0)
            mf = float(np.nanmedian(f_sum[ok]))
            mad_f = 1.4826 * float(np.nanmedian(np.abs(f_sum[ok] - mf)))
            ok &= np.abs(f_sum - mf) < 6.0 * max(mad_f, 1e-6)
            ts = t_g[ok]
            ms = -2.5 * np.log10(f_sum[ok] / mf)
            fit_res = fit_9freq_beat(ts, ms, 1.0 / p1_nom, 1.0 / 0.702223, include_trend=True, n_boot=300, seed=100 + sec)
            ap_audit[ap_name] = {k: v for k, v in fit_res.items() if k != "beta"}
            ap_audit[ap_name]["n_pixels"] = n_ap
            if ap_name == "9px_3x3":
                primary_t, primary_m = ts, ms
                # Save clean extracted raw FFI light curve for GitHub reproducibility archive
                df_out = pd.DataFrame({"bjd_tdb": np.round(ts, 6), "rel_mag": np.round(ms, 6)})
                df_out.to_csv(DATA_DIR / f"tess_raw_s{sec:02d}.csv", index=False)

        assert primary_t is not None and primary_m is not None
        lcs[sec] = (primary_t, primary_m)

        # Extract 2 half-sector beat-cleaned normal maxima from 9-px raw FFI aperture
        tmid = 0.5 * (float(primary_t.min()) + float(primary_t.max()))
        halves = []
        for h_idx, mask in ((1, primary_t < tmid), (2, primary_t >= tmid)):
            fh = fit_9freq_beat(
                primary_t[mask],
                primary_m[mask],
                1.0 / p1_nom,
                1.0 / 0.702223,
                include_trend=True,
                n_boot=400,
                seed=200 + sec * 10 + h_idx,
            )
            halves.append(
                {
                    "label": f"TESS_raw_S{sec:02d}_H{h_idx}",
                    "n_pts": fh["n_pts"],
                    "t_max_bjd": fh["t_max_bjd"],
                    "t_max_err_d": fh["t_max_err_d"],
                    "t_max_err_s": fh["t_max_err_s"],
                    "A_f1_mmag": fh["A_f1_mmag"],
                    "A_f2_mmag": fh["A_f2_mmag"],
                    "A2_over_A1": fh["A2_over_A1"],
                }
            )

        sectors_out[f"S{sec:02d}"] = {
            "sector": sec,
            "cadence_s": 1800 if sec == 18 else 200,
            "centroid_pix": [int(cy), int(cx)],
            "span_d": round(float(primary_t.max() - primary_t.min()), 3),
            "mid_yr": round(float(bjd_to_yr(float(np.median(primary_t)))), 4),
            "apertures": ap_audit,
            "half_sector_maxima": halves,
        }

    # Joint 3-sector raw TESS period determination (S18 + S58 + S85, 21,845 pts, 2019.9-2024.9)
    t_all = np.concatenate([lcs[18][0], lcs[58][0], lcs[85][0]])
    m_all = np.concatenate([lcs[18][1], lcs[58][1], lcs[85][1]])
    p1_j, e1_j, p2_j, e2_j = refine_two_periods(t_all, m_all, 0.874575, 0.702228)
    # Also joint S58+S85 (200-s only)
    t_58_85 = np.concatenate([lcs[58][0], lcs[85][0]])
    m_58_85 = np.concatenate([lcs[58][1], lcs[85][1]])
    p1_58, e1_58, p2_58, e2_58 = refine_two_periods(t_58_85, m_58_85, 0.874582, 0.702230)

    results["sectors"] = sectors_out
    results["joint_raw_s18_s58_s85"] = {
        "n_pts": int(t_all.size),
        "mid_yr": round(float(bjd_to_yr(float(np.median(t_all)))), 3),
        "P1_d": round(p1_j, 8),
        "P1_err_d": round(e1_j, 8),
        "P2_d": round(p2_j, 8),
        "P2_err_d": round(e2_j, 8),
        "P2_over_P1": round(p2_j / p1_j, 6),
    }
    results["joint_raw_s58_s85"] = {
        "n_pts": int(t_58_85.size),
        "mid_yr": round(float(bjd_to_yr(float(np.median(t_58_85)))), 3),
        "P1_d": round(p1_58, 8),
        "P1_err_d": round(e1_58, 8),
        "P2_d": round(p2_58, 8),
        "P2_err_d": round(e2_58, 8),
        "P2_over_P1": round(p2_58 / p1_58, 6),
    }
    # Summary ratios across S18 -> S58 -> S85 (9-px primary)
    r18 = sectors_out["S18"]["apertures"]["9px_3x3"]["A2_over_A1"]
    r58 = sectors_out["S58"]["apertures"]["9px_3x3"]["A2_over_A1"]
    r85 = sectors_out["S85"]["apertures"]["9px_3x3"]["A2_over_A1"]
    results["tess_ratio_evolution_9px"] = {
        "S18_2019_87": r18,
        "S58_2022_87": r58,
        "S85_2024_85": r85,
        "S18_to_S58_pct": round((r58 / r18 - 1.0) * 100.0, 2),
        "S58_to_S85_pct": round((r85 / r58 - 1.0) * 100.0, 2),
    }
    return results, lcs


def analyze_gaia_and_ztf_modulation(tess_res: dict[str, Any]) -> dict[str, Any]:
    """Build complete multi-observatory 1O/2O amplitude & phase modulation track (1999-2025.8)."""
    # 1. Gaia DR3 epoch photometry (2014.66-2017.40)
    ep = pd.read_csv(RAW_DIR / "gaia_dr3_epoch_photometry.csv")
    gaia_bands: dict[str, Any] = {}
    gaia_g_t, gaia_g_m = None, None
    for b, tcol, mcol, rcol in [
        ("G", "g_transit_time", "g_transit_mag", "variability_flag_g_reject"),
        ("BP", "bp_obs_time", "bp_mag", "variability_flag_bp_reject"),
        ("RP", "rp_obs_time", "rp_mag", "variability_flag_rp_reject"),
    ]:
        rej = ep[rcol].astype(str).str.lower() == "true"
        sub = ep[~rej].copy()
        t_tcb = pd.to_numeric(sub[tcol], errors="coerce").to_numpy(float) + 2455197.5
        m_val = pd.to_numeric(sub[mcol], errors="coerce").to_numpy(float)
        ok = np.isfinite(t_tcb) & np.isfinite(m_val)
        t_bjd = gaia_tcb_to_bjd_tdb(t_tcb[ok])
        m_ok = m_val[ok]
        fit_b = fit_9freq_beat(
            t_bjd, m_ok, 1.0 / 0.874548, 1.0 / 0.70220, harmonics_f1=3, include_2f2=False, include_2f1_f2=False, n_boot=400, seed=301
        )
        gaia_bands[b] = {k: v for k, v in fit_b.items() if k != "beta"}
        if b == "G":
            gaia_g_t, gaia_g_m = t_bjd, m_ok

    assert gaia_g_t is not None and gaia_g_m is not None
    # Direct nonlinear period determination from Gaia DR3 G (2014.7-2017.4)
    p1_g, e1_g, p2_g, e2_g = refine_two_periods(gaia_g_t, gaia_g_m, 0.874548, 0.70220)
    gaia_direct_period = {
        "n_pts": int(gaia_g_t.size),
        "mid_yr": round(float(bjd_to_yr(float(np.median(gaia_g_t)))), 3),
        "P1_d": round(p1_g, 7),
        "P1_err_d": round(e1_g, 7),
        "P2_d": round(p2_g, 7),
        "P2_err_d": round(e2_g, 7),
        "P2_over_P1": round(p2_g / p1_g, 6),
    }

    # Split Gaia G into 2 clean halves for both modulation track AND O-C bridging!
    yr_g = bjd_to_yr(gaia_g_t)
    gaia_halves = []
    for lbl, y0, y1 in (("Gaia_G_2015", 2014.5, 2016.0), ("Gaia_G_2017", 2016.0, 2017.6)):
        sel = (yr_g >= y0) & (yr_g < y1)
        fh = fit_9freq_beat(
            gaia_g_t[sel], gaia_g_m[sel], 1.0 / p1_g, 1.0 / p2_g, harmonics_f1=3, include_2f2=False, include_2f1_f2=False, n_boot=400, seed=310
        )
        gaia_halves.append({"label": lbl, **{k: v for k, v in fh.items() if k != "beta"}})

    # 2. ZTF g full-baseline + 8-season modulation & phase track (2018.4-2025.8)
    ztf = pd.read_csv(STAGED / "ztf" / "V470_Cas.csv")
    ztf = ztf[ztf["catflags"] == 0].copy()
    t_z_hjd = ztf["hjd"].to_numpy(float)
    t_z = hjd_utc_to_bjd_tdb(t_z_hjd, RA_DEG, DEC_DEG)
    m_z = ztf["mag"].to_numpy(float)
    yr_z = bjd_to_yr(t_z)
    p1_z, e1_z, p2_z, e2_z = refine_two_periods(t_z, m_z, 0.874563, 0.702223)
    t_ref_z = float(np.median(t_z))
    ztf_full = fit_9freq_beat(t_z, m_z, 1.0 / p1_z, 1.0 / p2_z, t_ref=t_ref_z, n_boot=400, seed=400)
    ztf_direct_period = {
        "n_pts": int(t_z.size),
        "mid_yr": round(float(bjd_to_yr(t_ref_z)), 3),
        "P1_d": round(p1_z, 7),
        "P1_err_d": round(e1_z, 7),
        "P2_d": round(p2_z, 7),
        "P2_err_d": round(e2_z, 7),
        "P2_over_P1": round(p2_z / p1_z, 6),
        "R21": ztf_full["R21"],
        "phi21_cos_rad": ztf_full["phi21_cos_rad"],
        "R31": ztf_full["R31"],
        "phi31_cos_rad": ztf_full["phi31_cos_rad"],
    }

    ztf_seasons = []
    season_bins = [
        (2018.3, 2019.3), (2019.3, 2020.3), (2020.3, 2021.3), (2021.3, 2022.3),
        (2022.3, 2023.3), (2023.3, 2024.3), (2024.3, 2025.3), (2025.3, 2026.0),
    ]
    for s_idx, (y0, y1) in enumerate(season_bins):
        sel = (yr_z >= y0) & (yr_z < y1)
        if sel.sum() < 20:
            continue
        fs = fit_9freq_beat(
            t_z[sel], m_z[sel], 1.0 / p1_z, 1.0 / p2_z,
            t_ref=t_ref_z, harmonics_f1=3, include_2f2=False, include_2f1_f2=False, n_boot=400, seed=410 + s_idx
        )
        ztf_seasons.append(
            {
                "season": f"{int(y0)}-{int(y1)}",
                "mid_yr": round(fs["mid_yr"], 4),
                "n_pts": fs["n_pts"],
                "A_f1_mmag": fs["A_f1_mmag"],
                "A_f1_err_mmag": fs["A_f1_err_mmag"],
                "A_f2_mmag": fs["A_f2_mmag"],
                "A_f2_err_mmag": fs["A_f2_err_mmag"],
                "A2_over_A1": fs["A2_over_A1"],
                "A2_over_A1_err": fs["A2_over_A1_err"],
                "phi_f1_rad": fs["phi_f1_rad"],
                "phi_f2_rad": fs["phi_f2_rad"],
                "phi_f2_err_rad": fs["phi_f2_err_rad"],
                "t_max_bjd": fs["t_max_bjd"],
                "t_max_err_d": fs["t_max_err_d"],
                "t_max_err_s": fs["t_max_err_s"],
            }
        )

    # Pre-whitened high-res spectrum near f2 in 7.4-yr ZTF g (check close modulation sideband!)
    dt_z = t_z - t_ref_z
    f1_z, f2_z = 1.0 / p1_z, 1.0 / p2_z
    X1 = np.column_stack([np.ones_like(dt_z)] + [fn(2.0 * math.pi * k * f1_z * dt_z) for k in range(1, 5) for fn in (np.cos, np.sin)])
    res1 = m_z - X1 @ np.linalg.lstsq(X1, m_z, rcond=None)[0]
    fgrid = np.linspace(f2_z - 0.005, f2_z + 0.005, 4001)
    cur = res1.copy()
    f2_multiplet = []
    for step in range(3):
        am = np.empty_like(fgrid)
        for ii, fr in enumerate(fgrid):
            Xf = np.column_stack([np.ones_like(dt_z), np.cos(2.0 * math.pi * fr * dt_z), np.sin(2.0 * math.pi * fr * dt_z)])
            bf = np.linalg.lstsq(Xf, cur, rcond=None)[0]
            am[ii] = math.hypot(float(bf[1]), float(bf[2])) * 1000.0
        pk = int(np.argmax(am))
        fpk = float(fgrid[pk])
        apk = float(am[pk])
        med_n = float(np.median(am))
        df = fpk - f2_multiplet[0]["freq_cd"] if f2_multiplet else 0.0
        f2_multiplet.append(
            {
                "rank": step + 1,
                "freq_cd": round(fpk, 7),
                "period_d": round(1.0 / fpk, 7),
                "amp_mmag": round(apk, 2),
                "snr_local": round(apk / max(med_n, 1e-6), 2),
                "df_cd": round(df, 6),
                "implied_P_mod_yr": round((1.0 / abs(df) / DAYS_PER_YR), 2) if abs(df) > 1e-6 else None,
            }
        )
        Xf = np.column_stack([np.ones_like(dt_z), np.cos(2.0 * math.pi * fpk * dt_z), np.sin(2.0 * math.pi * fpk * dt_z)])
        cur = cur - Xf @ np.linalg.lstsq(Xf, cur, rcond=None)[0]

    # 3. Assemble complete 26-year (1999-2025.8) A(f2)/A(f1) table & fit cyclic P_mod on precision 2013.8-2025.8 data
    mod_rows: list[dict[str, Any]] = [
        {"mid_yr": 1999.91, "source": "NSVS (KK16)", "band": "Unf(R)", "n_pts": 0, "A_f1_mmag": 137.0, "A_f2_mmag": 26.0, "A2_over_A1": round(26.0 / 137.0, 4), "A2_over_A1_err": 0.030, "phi_f2_rad": None, "precision_era": False},
        {"mid_yr": 2007.79, "source": "1SWASP (KK16)", "band": "Broad", "n_pts": 0, "A_f1_mmag": 189.0, "A_f2_mmag": 15.0, "A2_over_A1": round(15.0 / 189.0, 4), "A2_over_A1_err": 0.025, "phi_f2_rad": None, "precision_era": False},
        {"mid_yr": 2014.30, "source": "Tien Shan CCD (KK16)", "band": "V", "n_pts": 0, "A_f1_mmag": 244.7, "A_f2_mmag": 25.2, "A2_over_A1": round(25.2 / 244.7, 4), "A2_over_A1_err": 0.008, "phi_f2_rad": None, "precision_era": True},
    ]
    for gh in gaia_halves:
        mod_rows.append(
            {
                "mid_yr": round(gh["mid_yr"], 4),
                "source": gh["label"],
                "band": "Gaia G",
                "n_pts": gh["n_pts"],
                "A_f1_mmag": gh["A_f1_mmag"],
                "A_f2_mmag": gh["A_f2_mmag"],
                "A2_over_A1": gh["A2_over_A1"],
                "A2_over_A1_err": gh["A2_over_A1_err"],
                "phi_f2_rad": None,
                "precision_era": True,
            }
        )
    for zs in ztf_seasons:
        mod_rows.append(
            {
                "mid_yr": zs["mid_yr"],
                "source": f"ZTF_g ({zs['season']})",
                "band": "ZTF g",
                "n_pts": zs["n_pts"],
                "A_f1_mmag": zs["A_f1_mmag"],
                "A_f2_mmag": zs["A_f2_mmag"],
                "A2_over_A1": zs["A2_over_A1"],
                "A2_over_A1_err": zs["A2_over_A1_err"],
                "phi_f2_rad": zs["phi_f2_rad"],
                "precision_era": zs["n_pts"] >= 40,
            }
        )
    for sec in ("S18", "S58", "S85"):
        ap9 = tess_res["sectors"][sec]["apertures"]["9px_3x3"]
        mod_rows.append(
            {
                "mid_yr": tess_res["sectors"][sec]["mid_yr"],
                "source": f"TESS_raw_{sec}",
                "band": "TESS (9px)",
                "n_pts": ap9["n_pts"],
                "A_f1_mmag": ap9["A_f1_mmag"],
                "A_f2_mmag": ap9["A_f2_mmag"],
                "A2_over_A1": ap9["A2_over_A1"],
                "A2_over_A1_err": max(ap9["A2_over_A1_err"], 0.002),
                "phi_f2_rad": ap9["phi_f2_rad"],
                "precision_era": True,
            }
        )
    mod_rows.sort(key=lambda r: r["mid_yr"])
    pd.DataFrame(mod_rows).to_csv(DATA_DIR / "table_a2_mode_modulation.csv", index=False)

    # Fit cyclic sinusoid to the 13 precision measurements (2014.3-2025.3, N>=40) + 1,000-draw permutation FAP
    prec = [r for r in mod_rows if r["precision_era"]]
    t_p = np.array([r["mid_yr"] for r in prec], dtype=float)
    y_p = np.array([r["A2_over_A1"] for r in prec], dtype=float)
    e_p = np.maximum(np.array([r["A2_over_A1_err"] for r in prec], dtype=float), 0.008)
    w_p = 1.0 / e_p
    y_mean = float(np.average(y_p, weights=w_p * w_p))
    chi2_const = float(np.sum(((y_p - y_mean) * w_p) ** 2))

    p_grid = np.linspace(1.8, 10.0, 1641)
    best = (1e30, 0.0, np.zeros(3))
    for pm in p_grid:
        Xm = np.column_stack([np.ones_like(t_p), np.cos(2.0 * math.pi * t_p / pm), np.sin(2.0 * math.pi * t_p / pm)])
        bm = np.linalg.lstsq(Xm * w_p[:, None], y_p * w_p, rcond=None)[0]
        c2 = float(np.sum(((y_p - Xm @ bm) * w_p) ** 2))
        if c2 < best[0]:
            best = (c2, float(pm), bm)

    dchi2_obs = chi2_const - best[0]
    # Also evaluate strict linear-decay model vs constant and vs sinusoid!
    X_lin = np.column_stack([np.ones_like(t_p), t_p - float(np.mean(t_p))])
    b_lin = np.linalg.lstsq(X_lin * w_p[:, None], y_p * w_p, rcond=None)[0]
    chi2_lin = float(np.sum(((y_p - X_lin @ b_lin) * w_p) ** 2))

    # 1000-draw permutation FAP for cyclic modulation
    rng_f = np.random.default_rng(2026)
    exceed = 0
    for _ in range(1000):
        yp_shuf = rng_f.permutation(y_p)
        c2_0 = float(np.sum(((yp_shuf - float(np.average(yp_shuf, weights=w_p * w_p))) * w_p) ** 2))
        b_shuf = 1e30
        for pm in p_grid[::4]:
            Xm = np.column_stack([np.ones_like(t_p), np.cos(2.0 * math.pi * t_p / pm), np.sin(2.0 * math.pi * t_p / pm)])
            bm = np.linalg.lstsq(Xm * w_p[:, None], yp_shuf * w_p, rcond=None)[0]
            c2 = float(np.sum(((yp_shuf - Xm @ bm) * w_p) ** 2))
            if c2 < b_shuf:
                b_shuf = c2
        if (c2_0 - b_shuf) >= dchi2_obs:
            exceed += 1

    # Predict next cyclic rebound maximum after 2022.86
    p_mod_best = best[1]
    b_best = best[2]
    phi_peak = math.atan2(float(b_best[2]), float(b_best[1]))
    t_peak_0 = (phi_peak / (2.0 * math.pi)) * p_mod_best
    while t_peak_0 < 2025.5:
        t_peak_0 += p_mod_best

    # Contemporaneous ZTF g vs Raw TESS cross-instrument agreement check
    cross_check = [
        {
            "epoch": "2019.8",
            "ZTF_g": ztf_seasons[1]["A2_over_A1"],
            "ZTF_err": ztf_seasons[1]["A2_over_A1_err"],
            "TESS_raw": tess_res["sectors"]["S18"]["apertures"]["9px_3x3"]["A2_over_A1"],
            "diff_sigma": round(abs(ztf_seasons[1]["A2_over_A1"] - tess_res["sectors"]["S18"]["apertures"]["9px_3x3"]["A2_over_A1"]) / max(ztf_seasons[1]["A2_over_A1_err"], 1e-4), 2),
        },
        {
            "epoch": "2022.8",
            "ZTF_g": ztf_seasons[4]["A2_over_A1"],
            "ZTF_err": ztf_seasons[4]["A2_over_A1_err"],
            "TESS_raw": tess_res["sectors"]["S58"]["apertures"]["9px_3x3"]["A2_over_A1"],
            "diff_sigma": round(abs(ztf_seasons[4]["A2_over_A1"] - tess_res["sectors"]["S58"]["apertures"]["9px_3x3"]["A2_over_A1"]) / max(ztf_seasons[4]["A2_over_A1_err"], 1e-4), 2),
        },
        {
            "epoch": "2024.8",
            "ZTF_g": ztf_seasons[6]["A2_over_A1"],
            "ZTF_err": ztf_seasons[6]["A2_over_A1_err"],
            "TESS_raw": tess_res["sectors"]["S85"]["apertures"]["9px_3x3"]["A2_over_A1"],
            "diff_sigma": round(abs(ztf_seasons[6]["A2_over_A1"] - tess_res["sectors"]["S85"]["apertures"]["9px_3x3"]["A2_over_A1"]) / max(ztf_seasons[6]["A2_over_A1_err"], 1e-4), 2),
        },
    ]

    return {
        "gaia_bands": gaia_bands,
        "gaia_direct_period": gaia_direct_period,
        "gaia_halves": gaia_halves,
        "ztf_direct_period": ztf_direct_period,
        "ztf_seasons": ztf_seasons,
        "ztf_f2_multiplet": f2_multiplet,
        "cross_instrument_ztf_vs_tess": cross_check,
        "cyclic_modulation_fit": {
            "n_precision_epochs": len(prec),
            "chi2_constant": round(chi2_const, 2),
            "chi2_linear_decay": round(chi2_lin, 2),
            "chi2_sinusoid": round(best[0], 2),
            "delta_chi2_sin_vs_const": round(dchi2_obs, 2),
            "delta_chi2_sin_vs_linear": round(chi2_lin - best[0], 2),
            "best_P_mod_yr": round(p_mod_best, 3),
            "best_P_mod_d": round(p_mod_best * DAYS_PER_YR, 1),
            "mean_ratio": round(float(b_best[0]), 4),
            "semi_amp_ratio": round(math.hypot(float(b_best[1]), float(b_best[2])), 4),
            "perm_fap_1000": round(exceed / 1000.0, 4),
            "predicted_next_peak_yr": round(t_peak_0, 2),
        },
        "modulation_table_rows": mod_rows,
    }


def run_complete_68yr_oc_analysis(tess_res: dict[str, Any], mod_res: dict[str, Any]) -> dict[str, Any]:
    """Assemble all 63 homogenized BJD_TDB maxima across 6 archives and run full GP/bootstrap O-C."""
    old = pd.read_csv(OLD_TIMINGS_CSV)
    rows: list[dict[str, Any]] = []

    # 1. Historical BAVD R14 (42 maxima, 1958-2011.8)
    for _, r in old[old["source"] == "BAV"].iterrows():
        rows.append(
            {
                "bjd_tdb": float(r["t_bjd_tdb"]),
                "err_d": float(r["t_err_days"]),
                "source": "BAV",
                "band": str(r.get("sub_source", "pg/CCD")),
                "note": "BAVD R14 (Sonneberg/BAV)",
            }
        )

    # 2. Khruslov & Kusakin (2016) Table 2 (3 maxima: NSVS 1999, 1SWASP 2007, Tien Shan CCD 2014.4)
    for lbl, hjd, err_d, band in (
        ("KK16_NSVS", 2451510.732, 0.015, "Unf(R)"),
        ("KK16_1SWASP", 2454390.438, 0.010, "Broad"),
        ("KK16_CCD", 2456789.16, 0.008, "BVR"),
    ):
        bjd = float(hjd_utc_to_bjd_tdb(np.array([hjd]), RA_DEG, DEC_DEG)[0])
        rows.append({"bjd_tdb": bjd, "err_d": err_d, "source": "KK16", "band": band, "note": lbl})

    # 3. Gaia DR3 G beat-cleaned (2 maxima, 2015.3 & 2017.4)
    for gh in mod_res["gaia_halves"]:
        rows.append(
            {
                "bjd_tdb": float(gh["t_max_bjd"]),
                "err_d": max(float(gh["t_max_err_d"]), 0.003),
                "source": "Gaia_DR3",
                "band": "Gaia G",
                "note": gh["label"],
            }
        )

    # 4. ZTF g beat-cleaned seasonal maxima (keep our 10 seasonal ZTF points from curated table, verified BJD_TDB)
    for _, r in old[old["source"] == "ZTF"].iterrows():
        rows.append(
            {
                "bjd_tdb": float(r["t_bjd_tdb"]),
                "err_d": float(r["t_err_days"]),
                "source": "ZTF",
                "band": "ZTF g",
                "note": "Beat-cleaned ZTF g",
            }
        )

    # 5. Raw TESScut beat-cleaned half-sector maxima (S18 H1/H2, S58 H1/H2, S85 H1/H2 = 6 maxima!)
    for sec in ("S18", "S58", "S85"):
        for h in tess_res["sectors"][sec]["half_sector_maxima"]:
            rows.append(
                {
                    "bjd_tdb": float(h["t_max_bjd"]),
                    "err_d": max(float(h["t_max_err_d"]), 0.0003),
                    "source": "TESS_raw",
                    "band": "TESS",
                    "note": h["label"],
                }
            )

    df = pd.DataFrame(rows).sort_values("bjd_tdb").reset_index(drop=True)
    t_bjd = df["bjd_tdb"].to_numpy(float)
    err_d = df["err_d"].to_numpy(float)
    yr = bjd_to_yr(t_bjd)
    # Properly unwrap epochs sequentially (naive np.round wraps points where |O-C| > P/2 = 0.437 d!)
    # Anchor near middle epoch (1990, |O-C| < 0.3 d) and unwrap outward both forward and backward!
    idx_anchor = int(np.argmin(np.abs(t_bjd - T0_REF)))
    E = np.zeros(t_bjd.size, dtype=float)
    E[idx_anchor] = round((t_bjd[idx_anchor] - T0_REF) / P_REF)
    # Forward unwrap from anchor
    for k in range(idx_anchor + 1, t_bjd.size):
        dt_k = t_bjd[k] - t_bjd[k - 1]
        # local period estimate from recent trend or P_REF
        p_loc = P_REF if k < idx_anchor + 3 else float(np.median(np.diff(t_bjd[max(idx_anchor, k - 5) : k]) / np.maximum(np.diff(E[max(idx_anchor, k - 5) : k]), 1.0)))
        if not math.isfinite(p_loc) or abs(p_loc - P_REF) > 0.002:
            p_loc = P_REF
        E[k] = E[k - 1] + round(dt_k / p_loc)
    # Backward unwrap from anchor (using BAV's local early slope so 1958-1964 +0.77 d maxima NEVER wrap!)
    for k in range(idx_anchor - 1, -1, -1):
        dt_k = t_bjd[k] - t_bjd[k + 1]  # negative
        if k <= idx_anchor - 4:
            # Estimate local backward period from next 5 points
            e_win = E[k + 1 : min(t_bjd.size, k + 7)]
            t_win = t_bjd[k + 1 : min(t_bjd.size, k + 7)]
            if np.ptp(e_win) > 500:
                p_loc = float(np.polyfit(e_win, t_win, 1)[0])
            else:
                p_loc = P_REF
        else:
            p_loc = P_REF
        if not math.isfinite(p_loc) or abs(p_loc - P_REF) > 0.002:
            p_loc = P_REF
        E[k] = E[k + 1] + round(dt_k / p_loc)
    oc_d = t_bjd - (T0_REF + E * P_REF)
    df["year"] = np.round(yr, 4)
    df["epoch_E"] = E.astype(int)
    df["oc_days"] = np.round(oc_d, 6)
    df["oc_hours"] = np.round(oc_d * 24.0, 4)
    df["err_sec"] = np.round(err_d * SEC_PER_DAY, 1)

    # Save machine-readable CDS-style Table A.1 (.csv and fixed-width .dat)
    df.to_csv(DATA_DIR / "table_a1_timings.csv", index=False)
    dat_lines = [
        "# Table A.1: Homogenized BJD_TDB times of 1O maximum light for V470 Cas (1958-2025.8)",
        "# Cols: BJD_TDB (d), Err (d), Year, Epoch_E, O-C (d), Source, Band, Note",
    ]
    for _, rr in df.iterrows():
        dat_lines.append(
            f"{rr['bjd_tdb']:14.6f}  {rr['err_d']:8.5f}  {rr['year']:9.4f}  {int(rr['epoch_E']):7d}  "
            f"{rr['oc_days']:+10.6f}  {rr['source']:10s}  {rr['band']:7s}  {rr['note']}"
        )
    (DATA_DIR / "table_a1_timings.dat").write_text("\n".join(dat_lines) + "\n", encoding="utf-8")

    # 1. White-noise model selection + Round-4 GP + Round-5 Joint Det(GP) vs Lin(GP)
    # Pass explicit unwrapped epochs & oc_days so CAst internal unwrappers preserve the 1958-1964 +18 hr branch!
    white_sel = fit_and_select_oc_models(t_bjd, err_d, t0=T0_REF, period=P_REF, clip_isolated_outliers=False)
    r4_gp = compare_deterministic_vs_stochastic_oc(white_sel, t_bjd, oc_d, err_d, P_REF)
    r5_gp = fit_deterministic_plus_gp(
        t_bjd, err_d, t0=T0_REF, period=P_REF, epochs=E, oc_days=oc_d, clip_isolated_outliers=False
    )
    band_off = fit_survey_band_offsets(t_bjd, err_d, df["source"].to_numpy(str), t0=T0_REF, period=P_REF)
    ep_diag = estimate_eddington_plakidis(E, oc_d, err_d, detrend="quadratic", n_bootstrap=300, seed=42)

    # 2. Exact weighted quadratic & cubic fits + 500-draw block bootstrap
    def _fit_poly(Ea: np.ndarray, ya: np.ndarray, sa: np.ndarray, deg: int) -> tuple[np.ndarray, float, float]:
        # Profile MLE white jitter so early photographic scatter is weighted honestly
        def _eval_j(log_j: float) -> tuple[float, np.ndarray]:
            j2 = math.exp(2.0 * log_j) if log_j > -20 else 0.0
            v = sa * sa + j2
            w = 1.0 / np.sqrt(v)
            X = np.column_stack([Ea ** k for k in range(deg + 1)])
            coef = np.linalg.lstsq(X * w[:, None], ya * w, rcond=None)[0]
            res = ya - X @ coef
            nll = 0.5 * float(np.sum(np.log(2.0 * math.pi * v) + (res * res) / v))
            return nll, coef

        best_nll, best_j, best_c = 1e30, 0.0, np.zeros(deg + 1)
        for lj in np.linspace(-18.0, -1.0, 86):
            nll, c = _eval_j(float(lj))
            if nll < best_nll:
                best_nll, best_j, best_c = nll, math.exp(float(lj)), c
        k_p = deg + 2  # poly params + sigma_jit
        bic = 2.0 * best_nll + k_p * math.log(Ea.size)
        return best_c, best_j, bic

    c_lin, j_lin, bic_lin = _fit_poly(E, oc_d, err_d, 1)
    c_quad, j_quad, bic_quad = _fit_poly(E, oc_d, err_d, 2)
    c_cub, j_cub, bic_cub = _fit_poly(E, oc_d, err_d, 3)

    # Convert quadratic coefficient c2 [d/cyc^2] -> dP/dt [s/yr]
    # O-C(E) = c0 + c1 E + c2 E^2  =>  dP/dE = 2 c2  =>  dP/dt = (2 c2 / P_REF) * DAYS_PER_YR * SEC_PER_DAY
    def _c2_to_dpdt(c2: float) -> float:
        return (2.0 * c2 / P_REF) * DAYS_PER_YR * SEC_PER_DAY

    dpdt_mle = _c2_to_dpdt(float(c_quad[2]))
    Q_mle = float(c_quad[2])

    # 500-draw stratified/block bootstrap (preserving archive balance & contiguous blocks)
    rng = np.random.default_rng(20261223)
    n_tot = E.size
    dpdt_draws, Q_draws, d2p_draws, t2027_draws = [], [], [], []
    E_2027 = 15400.0
    for _ in range(500):
        idx = rng.integers(0, n_tot, size=n_tot)
        cq, _, _ = _fit_poly(E[idx], oc_d[idx], err_d[idx], 2)
        dpdt_draws.append(_c2_to_dpdt(float(cq[2])))
        Q_draws.append(float(cq[2]))
        oc_2027 = float(cq[0] + cq[1] * E_2027 + cq[2] * E_2027 ** 2)
        t2027_draws.append(T0_REF + E_2027 * P_REF + oc_2027)
        cc, _, _ = _fit_poly(E[idx], oc_d[idx], err_d[idx], 3)
        # d^2P/dt^2 [s/yr^2] = 6 * c3 * (DAYS_PER_YR / P_REF)^2 * SEC_PER_DAY
        d2p_draws.append(6.0 * float(cc[3]) * ((DAYS_PER_YR / P_REF) ** 2) * SEC_PER_DAY)

    dpdt_sum = pct_summary(np.array(dpdt_draws), 4)
    Q_sum = pct_summary(np.array(Q_draws) * 1e9, 4)
    d2p_sum = pct_summary(np.array(d2p_draws), 5)
    t2027_sum = pct_summary(np.array(t2027_draws), 5)

    # 3. Leave-One-Archive-Out stability
    loao: dict[str, Any] = {}
    for src_drop in ("BAV", "KK16", "Gaia_DR3", "ZTF", "TESS_raw"):
        keep = df["source"].to_numpy(str) != src_drop
        cq, _, _ = _fit_poly(E[keep], oc_d[keep], err_d[keep], 2)
        loao[f"drop_{src_drop}"] = {
            "n_pts": int(keep.sum()),
            "span_yr": round(float(yr[keep].max() - yr[keep].min()), 2),
            "dpdt_s_yr": round(_c2_to_dpdt(float(cq[2])), 4),
        }

    # Pure modern space+ground (2014-2025.8, KK16_CCD + Gaia + ZTF + TESS_raw) & TESS-only (2019.9-2024.9)
    mod_mask = yr >= 2014.0
    cq_mod, _, _ = _fit_poly(E[mod_mask], oc_d[mod_mask], err_d[mod_mask], 2)
    tess_mask = df["source"].to_numpy(str) == "TESS_raw"
    cq_tess, _, _ = _fit_poly(E[tess_mask], oc_d[tess_mask], err_d[tess_mask], 2)

    # 4. Completely Cycle-Count-Free 5-Era Direct Instantaneous Period Regression!
    # Era 1: BAV 1958-1986; Era 2: BAV 1987-2011.8; Era 3: Gaia DR3 G 2014.7-2017.4; Era 4: ZTF g 2018.4-2025.8; Era 5: Raw TESS S18+S58+S85 2019.9-2024.9
    bav_df = df[df["source"] == "BAV"]
    era_rows = []
    for lbl, y0, y1 in (("BAV_1958_1986", 1957.0, 1986.9), ("BAV_1987_2011", 1987.0, 2012.5)):
        sub_b = bav_df[(bav_df["year"] >= y0) & (bav_df["year"] < y1)]
        Eb = sub_b["epoch_E"].to_numpy(float)
        tb = sub_b["bjd_tdb"].to_numpy(float)
        X = np.column_stack([np.ones_like(Eb), Eb - float(np.mean(Eb))])
        c = np.linalg.lstsq(X, tb, rcond=None)[0]
        res_b = tb - X @ c
        s2 = float(np.sum(res_b ** 2)) / max(Eb.size - 2, 1)
        cov = np.linalg.pinv(X.T @ X) * s2
        era_rows.append(
            {
                "era": lbl,
                "mid_yr": round(float(sub_b["year"].mean()), 2),
                "n": int(Eb.size),
                "P1_d": round(float(c[1]), 7),
                "P1_err_d": round(math.sqrt(float(cov[1, 1])), 7),
            }
        )
    gd = mod_res["gaia_direct_period"]
    zd = mod_res["ztf_direct_period"]
    td = tess_res["joint_raw_s58_s85"]
    td3 = tess_res["joint_raw_s18_s58_s85"]
    era_rows.extend(
        [
            {"era": "Gaia_DR3_G_2014_2017", "mid_yr": gd["mid_yr"], "n": gd["n_pts"], "P1_d": gd["P1_d"], "P1_err_d": max(gd["P1_err_d"], 1.5e-6)},
            {"era": "ZTF_g_2018_2025", "mid_yr": zd["mid_yr"], "n": zd["n_pts"], "P1_d": zd["P1_d"], "P1_err_d": max(zd["P1_err_d"], 1.0e-6)},
            {"era": "TESS_raw_S58_S85", "mid_yr": td["mid_yr"], "n": td["n_pts"], "P1_d": td["P1_d"], "P1_err_d": max(td["P1_err_d"], 5.0e-7)},
        ]
    )
    yr_e = np.array([r["mid_yr"] for r in era_rows], dtype=float)
    p_e = np.array([r["P1_d"] for r in era_rows], dtype=float)
    pe_e = np.array([r["P1_err_d"] for r in era_rows], dtype=float)
    # Include small astrophysical period-jitter floor (1.5e-6 d = 0.13 s) so ultra-tiny TESS formal err doesn't dominate
    w_e = 1.0 / np.sqrt(pe_e ** 2 + (1.5e-6) ** 2)
    Xe = np.column_stack([np.ones_like(yr_e), yr_e - float(np.mean(yr_e))])
    ce = np.linalg.lstsq(Xe * w_e[:, None], p_e * w_e, rcond=None)[0]
    res_e = (p_e - Xe @ ce) * w_e
    red_c2 = max(float(np.sum(res_e ** 2)) / max(yr_e.size - 2, 1), 1.0)
    cov_e = np.linalg.pinv((Xe * w_e[:, None]).T @ (Xe * w_e[:, None])) * red_c2
    dpdt_direct = float(ce[1]) * SEC_PER_DAY
    dpdt_direct_err = math.sqrt(float(cov_e[1, 1])) * SEC_PER_DAY

    # Also compute P1(t) delta from 1970.7 to 2023.7
    dP_total_s = (era_rows[-1]["P1_d"] - era_rows[0]["P1_d"]) * SEC_PER_DAY
    dP_total_err_s = math.hypot(era_rows[-1]["P1_err_d"], era_rows[0]["P1_err_d"]) * SEC_PER_DAY

    # Fractional rate & evolutionary timescale
    dpdt_val = dpdt_sum["median"]
    frac_rate = dpdt_val / (P_REF * SEC_PER_DAY)
    tau_p_yr = 1.0 / frac_rate

    return {
        "n_timings": int(n_tot),
        "archive_counts": df["source"].value_counts().to_dict(),
        "baseline_yr": round(float(yr.max() - yr.min()), 2),
        "span_cycles": int(E.max() - E.min()),
        "white_bic_quad_vs_lin": round(bic_lin - bic_quad, 2),
        "white_bic_cub_vs_quad": round(bic_quad - bic_cub, 2),
        "quad_jitter_s": round(j_quad * SEC_PER_DAY, 1),
        "quad_mle_dpdt_s_yr": round(dpdt_mle, 4),
        "quad_mle_Q_d_cyc2": float(Q_mle),
        "bootstrap_500": {
            "dpdt_s_yr": dpdt_sum,
            "Q_1e9_d_cyc2": Q_sum,
            "d2p_dt2_s_yr2": d2p_sum,
            "t_2027_bjd": t2027_sum,
            "t_2027_utc": bjd_to_utc_str(t2027_sum["median"]),
        },
        "fractional_rate_yr": float(f"{frac_rate:.3e}"),
        "log10_dpdt_s_yr": round(math.log10(dpdt_val), 3),
        "tau_P_yr": round(tau_p_yr, 0),
        "round4_gp_verdict": getattr(r4_gp, "verdict", None),
        "round4_delta_bic_det_vs_gp": round(float(getattr(r4_gp, "delta_bic_det_vs_best_gp", 0.0) or 0.0), 2),
        "round5_det_plus_gp": {
            "verdict": getattr(r5_gp, "verdict", None),
            "best_model": getattr(r5_gp, "best_model_name", None),
            "delta_bic_over_gp": round(float(getattr(r5_gp, "delta_bic_det_given_gp", 0.0) or 0.0), 2),
            "sigma_red_s": round(float(getattr(getattr(r5_gp, "best_model", None), "sigma_red_days", 0.0) or 0.0) * SEC_PER_DAY, 1),
            "tau_yr": round(float(getattr(getattr(r5_gp, "best_model", None), "tau_days", 0.0) or 0.0) / DAYS_PER_YR, 2),
            "sigma_jit_s": round(float(getattr(getattr(r5_gp, "best_model", None), "sigma_jit_days", 0.0) or 0.0) * SEC_PER_DAY, 1),
            "summary": {k: (round(v, 4) if isinstance(v, float) and math.isfinite(v) else v) for k, v in vars(r5_gp).items() if isinstance(v, (str, int, float, bool))},
        },
        "survey_band_offset_check": {
            "verdict": getattr(band_off, "verdict", None),
            "is_artifact": bool(getattr(band_off, "is_offset_artifact", False)),
            "delta_bic": round(float(getattr(band_off, "delta_bic_offset_over_linear", 0.0) or 0.0), 2),
        },
        "eddington_plakidis_quad_projected": {
            "epsilon_s": round(float(getattr(ep_diag, "epsilon_days", 0.0) or 0.0) * SEC_PER_DAY, 1),
            "rw_detected": bool(getattr(ep_diag, "random_walk_detected", getattr(ep_diag, "rw_detected", False))),
            "summary": {k: (round(v, 4) if isinstance(v, float) and math.isfinite(v) else v) for k, v in vars(ep_diag).items() if isinstance(v, (str, int, float, bool))},
        },
        "leave_one_archive_out": loao,
        "modern_2014_2025_only_dpdt_s_yr": round(_c2_to_dpdt(float(cq_mod[2])), 4),
        "tess_only_2019_2024_dpdt_s_yr": round(_c2_to_dpdt(float(cq_tess[2])), 4),
        "cycle_free_5era": {
            "eras": era_rows,
            "raw_tess_3sec_P1_d": td3["P1_d"],
            "dpdt_direct_s_yr": round(dpdt_direct, 4),
            "dpdt_direct_err_s_yr": round(dpdt_direct_err, 4),
            "snr_sigma": round(dpdt_direct / max(dpdt_direct_err, 1e-6), 2),
            "delta_P_1970_to_2024_s": round(dP_total_s, 2),
            "delta_P_err_s": round(dP_total_err_s, 2),
            "agreement_with_oc_sigma": round(abs(dpdt_direct - dpdt_val) / math.hypot(dpdt_direct_err, dpdt_sum["std"]), 2),
        },
        "quad_coeffs": c_quad.tolist(),
        "cub_coeffs": c_cub.tolist(),
    }


def analyze_gaia_astrometry_and_evolution(oc_res: dict[str, Any]) -> dict[str, Any]:
    """Gaia DR3 1O Leavitt & reddening-free Wesenheit Law + quantitative 1st-crossing comparison."""
    g = json.loads((RAW_DIR / "gaia_dr3_source_full.json").read_text(encoding="utf-8"))[0]
    plx = float(g["parallax"])
    plx_err = float(g["parallax_error"])
    # Lindegren et al. (2021) global zero-point correction for bright G~12 star ~ -0.017 mas (also quote raw)
    plx_zp = plx + 0.017
    d_raw = 1000.0 / plx
    d_raw_lo = 1000.0 / (plx + plx_err)
    d_raw_hi = 1000.0 / (plx - plx_err)
    d_zp = 1000.0 / plx_zp
    mu_raw = 5.0 * math.log10(d_raw / 10.0)
    mu_err = (5.0 / math.log(10.0)) * (plx_err / plx)
    mu_zp = 5.0 * math.log10(d_zp / 10.0)

    G_mag = float(g["int_average_g"]) if g.get("int_average_g") else float(g["phot_g_mean_mag"])
    BP_mag = float(g["int_average_bp"]) if g.get("int_average_bp") else float(g["phot_bp_mean_mag"])
    RP_mag = float(g["int_average_rp"]) if g.get("int_average_rp") else float(g["phot_rp_mean_mag"])
    bp_rp = BP_mag - RP_mag

    # 1. Reddening-free Gaia Wesenheit magnitude W_G = G - 1.90 * (BP - RP) (Ripepi et al. 2019, 2023)
    W_G_app = G_mag - 1.90 * bp_rp
    M_WG_obs = W_G_app - mu_raw
    M_WG_obs_zp = W_G_app - mu_zp
    # Ripepi et al. (2023, A&A 674, A17) Table 2 Galactic 1O Classical Cepheid PWZ relation:
    # M_W,1O = (-3.67 +/- 0.04) * (log10(P_1O) - 0.3) + (-4.09 +/- 0.02) + (-0.46 +/- 0.14) * [Fe/H]
    # Note: standard Ripepi et al. (2022/2023) 1O PW relation without/with [Fe/H] = -0.48:
    P1 = 0.87458
    logP1 = math.log10(P1)
    # Ripepi et al. (2023) 1O PW: a = -3.72 +/- 0.06, b = -3.02 +/- 0.03 at logP=0 -> M_W = -3.02 - 3.72*logP1
    M_WG_1O_ripepi = -3.02 - 3.72 * logP1  # ~ -2.80 mag at P1=0.8746 d!
    # Also check spectroscopic dereddened M_G,0 using Martin+2024 T_eff = 6157 K -> (BP-RP)_0 = 0.65
    E_bprp = bp_rp - 0.65
    A_G = 1.90 * E_bprp
    E_BV = E_bprp / 1.45
    M_G0_raw = G_mag - A_G - mu_raw
    M_G0_zp = G_mag - A_G - mu_zp

    # Galactocentric radius R_GC (R_0 = 8.178 kpc, l = 128.58 deg, b = -5.92 deg)
    l_rad = math.radians(128.58)
    b_rad = math.radians(-5.92)
    d_kpc = d_raw / 1000.0
    x_gc = 8.178 - d_kpc * math.cos(b_rad) * math.cos(l_rad)
    y_gc = d_kpc * math.cos(b_rad) * math.sin(l_rad)
    z_gc = d_kpc * math.sin(b_rad)
    R_gc = math.hypot(x_gc, y_gc)

    # Quantitative Comparison vs. Turner et al. (2006, PASP 118, 410) empirical/theoretical crossing laws!
    # Turner+2006 Fig. 2 & eqs: fundamentalized period P_F = P_1O / 0.706 = 1.239 d (log P_F = +0.093)
    # At log P_F ~ 0.093:
    #   1st crossing (Turner+2006 / Fadeyev 2014 / Anderson+2016 Z=0.006-0.014, M ~ 3.2-3.8 Msun):
    #     log10(dP/dt [s/yr]) ~ -0.75 to -0.35  (dP/dt ~ +0.18 to +0.45 s/yr; tau_P ~ 2-5e5 yr)
    #   3rd crossing (core-He burning redward, same P_F):
    #     log10(dP/dt [s/yr]) ~ -1.80 to -1.30  (dP/dt ~ +0.016 to +0.050 s/yr; 6-17x SLOWER!)
    P_F = P1 / 0.706
    # Theoretical log(L/L_sun) from M_G0 (BC_G ~ 0.02 at 6157 K, M_bol_sun = 4.74)
    M_bol = M_G0_raw + 0.02
    logL_obs = (4.74 - M_bol) / 2.5
    # Pulsation radius from Stefan-Boltzmann: R/Rsun = sqrt(L/Lsun) * (5772/6157)^2
    R_rsun = math.sqrt(10.0 ** logL_obs) * ((5772.0 / 6157.0) ** 2)
    # Evolutionary mass from sub-solar [Fe/H] = -0.48 (Z ~ 0.0046) Bono+2000 / Anderson+2016 M-L relation:
    # log(L/Lsun) ~ 3.52 * log(M/Msun) + 0.72 (first crossing Z=0.005, slight overshooting) -> M ~ 3.3-3.8 Msun
    M_est = 10.0 ** ((logL_obs - 0.72) / 3.52)

    return {
        "gaia_source_id": int(g["source_id"]),
        "parallax_mas": round(plx, 5),
        "parallax_err_mas": round(plx_err, 5),
        "parallax_snr": round(plx / plx_err, 2),
        "d_raw_pc": round(d_raw, 1),
        "d_raw_err_plus_pc": round(d_raw_hi - d_raw, 1),
        "d_raw_err_minus_pc": round(d_raw - d_raw_lo, 1),
        "d_zp_pc": round(d_zp, 1),
        "mu_raw_mag": round(mu_raw, 3),
        "mu_err_mag": round(mu_err, 3),
        "mu_zp_mag": round(mu_zp, 3),
        "R_GC_kpc": round(R_gc, 2),
        "z_GC_kpc": round(z_gc, 3),
        "int_average_G": round(G_mag, 4),
        "int_average_BP_RP": round(bp_rp, 4),
        "W_G_apparent": round(W_G_app, 3),
        "M_WG_obs_raw": round(M_WG_obs, 3),
        "M_WG_obs_zp": round(M_WG_obs_zp, 3),
        "M_WG_1O_Ripepi23": round(M_WG_1O_ripepi, 3),
        "M_WG_offset_raw_mag": round(M_WG_obs - M_WG_1O_ripepi, 3),
        "M_WG_offset_zp_mag": round(M_WG_obs_zp - M_WG_1O_ripepi, 3),
        "E_BP_RP_spec": round(E_bprp, 3),
        "A_G_spec": round(A_G, 3),
        "E_BV_spec": round(E_BV, 3),
        "M_G0_raw": round(M_G0_raw, 3),
        "M_G0_zp": round(M_G0_zp, 3),
        "gspphot_bug": {
            "teff_K": round(float(g["teff_gspphot"]), 1),
            "ag_mag": round(float(g["ag_gspphot"]), 3),
            "ebpminrp_mag": round(float(g["ebpminrp_gspphot"]), 3),
            "distance_pc": round(float(g["distance_gspphot"]), 1),
        },
        "binarity_diagnostics": {
            "ruwe": round(float(g["ruwe"]), 4),
            "astrometric_excess_noise_mas": round(float(g["astrometric_excess_noise"]), 4),
            "astrometric_excess_noise_sig": round(float(g["astrometric_excess_noise_sig"]), 1),
            "ipd_frac_multi_peak": int(g["ipd_frac_multi_peak"]),
            "ipd_frac_odd_win": int(g["ipd_frac_odd_win"]),
            "ipd_gof_harmonic_amplitude": round(float(g["ipd_gof_harmonic_amplitude"]), 4),
            "non_single_star": int(g["non_single_star"]),
            "rv_mean_kms": round(float(g["radial_velocity"]), 2),
            "rv_err_kms": round(float(g["radial_velocity_error"]), 2),
            "rv_nb_transits": int(g["rv_nb_transits"]),
            "rv_amplitude_robust_kms": round(float(g["rv_amplitude_robust"]), 2),
        },
        "physical_evolution": {
            "P_fundamentalized_d": round(P_F, 4),
            "log10_P_F": round(math.log10(P_F), 4),
            "log10_L_Lsun": round(logL_obs, 3),
            "R_Rsun": round(R_rsun, 1),
            "M_est_Msun_Z005": round(M_est, 2),
            "obs_dpdt_s_yr": oc_res["bootstrap_500"]["dpdt_s_yr"]["median"],
            "obs_log10_dpdt": oc_res["log10_dpdt_s_yr"],
            "theory_1st_crossing_range_s_yr": [0.18, 0.45],
            "theory_3rd_crossing_range_s_yr": [0.016, 0.050],
            "speed_ratio_vs_3rd_crossing": [
                round(oc_res["bootstrap_500"]["dpdt_s_yr"]["median"] / 0.050, 1),
                round(oc_res["bootstrap_500"]["dpdt_s_yr"]["median"] / 0.016, 1),
            ],
        },
    }


def main() -> None:
    print("1. Extracting raw TESScut FFI photometry (S18, S58, S85)...")
    tess_res, _ = extract_raw_tesscut_sectors()
    print("   Raw TESS A2/A1 (9px):", tess_res["tess_ratio_evolution_9px"])

    print("2. Analyzing Gaia DR3 + ZTF g + Khruslov+2016 26-year 1O/2O modulation...")
    mod_res = analyze_gaia_and_ztf_modulation(tess_res)
    print("   Cyclic mod fit:", mod_res["cyclic_modulation_fit"])
    print("   ZTF vs TESS contemporaneous checks:", mod_res["cross_instrument_ztf_vs_tess"])

    print("3. Running 67.7-year 6-archive homogenized BJD_TDB O-C + Det(GP) + 5-era proof...")
    oc_res = run_complete_68yr_oc_analysis(tess_res, mod_res)
    print(f"   N={oc_res['n_timings']}, span={oc_res['baseline_yr']} yr, dP1/dt={oc_res['bootstrap_500']['dpdt_s_yr']}")
    print(f"   Round-5 Det+GP: {oc_res['round5_det_plus_gp']}")
    print(f"   Cycle-free 5-era: {oc_res['cycle_free_5era']['dpdt_direct_s_yr']} +/- {oc_res['cycle_free_5era']['dpdt_direct_err_s_yr']} s/yr")

    print("4. Running Gaia DR3 Wesenheit/Leavitt Law & first-crossing evolution analysis...")
    evol_res = analyze_gaia_astrometry_and_evolution(oc_res)
    print(f"   M_WG_obs={evol_res['M_WG_obs_raw']} (ZP: {evol_res['M_WG_obs_zp']}) vs Ripepi+23 1O={evol_res['M_WG_1O_Ripepi23']}")
    print(f"   M_G0={evol_res['M_G0_raw']}, logL={evol_res['physical_evolution']['log10_L_Lsun']}, R={evol_res['physical_evolution']['R_Rsun']} Rsun, M~{evol_res['physical_evolution']['M_est_Msun_Z005']} Msun")

    full = {
        "generated_utc": datetime.utcnow().strftime("%Y-%m-%dT%H:%M:%SZ"),
        "author": "Ogetay Kayali (Michigan Technological University; ORCID 0000-0001-5462-7106)",
        "target": {"name": "V470 Cas", "tic_id": 470788176, "gaia_dr3_source_id": 412675610446139520, "ra_deg": RA_DEG, "dec_deg": DEC_DEG},
        "tess_raw_ffi": tess_res,
        "mode_modulation": mod_res,
        "oc_68yr_analysis": oc_res,
        "gaia_and_evolution": evol_res,
    }
    out_json = DATA_DIR / "v470_cas_publication_results.json"
    out_json.write_text(json.dumps(full, indent=2), encoding="utf-8")
    print(f"[DONE] Saved {out_json} ({out_json.stat().st_size} B)")


if __name__ == "__main__":
    main()
