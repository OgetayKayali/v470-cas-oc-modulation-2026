"""Complete, self-contained publication analysis for Paper 1: V470 Cas.

Author: Ogetay Kayali (Michigan Technological University, Physics Department;
        ORCID: 0000-0001-5462-7106)

Self-contained execution reading exclusively from `raw_data/` inside the
submission archive. Performs:
  1. Custom raw-pixel TESScut FFI photometry (Sectors 18, 58, 85), QLP S18
     comparison, Gaia DR3 crowding audit, sinc cadence-smearing calculation,
     and single-sector + joint nonlinear beat-period refinements.
  2. Multi-observatory 1O/2O amplitude and phase modulation audit (Khruslov &
     Kusakin 2016, Gaia DR3 G/BP/RP, seasonal & sub-seasonal ZTF g, raw TESS)
     with de-duplicated 10-epoch & 13-epoch full-grid permutation FAPs (Delta
     chi^2 and scale-invariant R^2), explicit intrinsic-scatter jitter, 1-yr
     sampling alias (1.293 yr) sub-seasonal refutation, A(f1) constancy test,
     phi(f2) secular-sag comparison, and full 9-frequency pre-whitened f2
     sideband audit.
  3. Complete 67.7-yr 6-archive homogenized BJD_TDB O-C inference with joint
     deterministic-plus-GP Matern-3/2 modeling (linear, quadratic, piecewise
     jump, circular & Keplerian LTTE), full stochastic kernel comparison (RW1
     Brownian, RW2 IBM, Matern-3/2 with both linear and quadratic means),
     post-1978/post-1985 secular tests, Universal Kriging 2027.0 forecast,
     and truly cycle-count-free Rayleigh 5-era direct period verification
     across all 42 BAVD + Gaia + ZTF + TESS data.
  4. Source-specific Lindegren et al. (2021) 5-parameter Gaia DR3 parallax
     zero-point, RUWE=1.490 uncertainty inflation, Ripepi et al. (2022/2023)
     1O PW & PWZ comparison at [Fe/H]=-0.48, Mucciarelli et al. (2021)
     color-Teff dereddening, exact published Anderson et al. (2016) Z=0.006 /
     Z=0.014 / Z=0.002 & Fadeyev (2014) crossing-rate comparisons in both
     1O mode and mode-invariant dP/P, and self-consistent L, R, M, log g, Q1.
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
from scipy.linalg import cho_factor, cho_solve
from scipy.optimize import least_squares
from scipy.stats import chi2 as chi2_dist, f as f_dist

warnings.filterwarnings("ignore")

REPO_ROOT = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(REPO_ROOT))

from photometry_app.core.barycentric_time import gaia_tcb_to_bjd_tdb, hjd_utc_to_bjd_tdb
from photometry_app.core.oc_advanced import estimate_eddington_plakidis, fit_deterministic_plus_gp
from photometry_app.core.oc_models import fit_and_select_oc_models
from photometry_app.core.oc_stochastic import (
    _fit_single_gp_kernel,
    _kernel_matern32,
    compare_deterministic_vs_stochastic_oc,
    fit_survey_band_offsets,
)

SUB_DIR = Path(__file__).resolve().parents[1]
RAW_DIR = SUB_DIR / "raw_data"
TESS_DIR = RAW_DIR / "tess"
DATA_DIR = SUB_DIR / "data"
DATA_DIR.mkdir(parents=True, exist_ok=True)

RA_DEG = 23.07570954
DEC_DEG = 56.49941526
BJD_J2000 = 2451545.0
DAYS_PER_YR = 365.25
SEC_PER_DAY = 86400.0
SEC_PER_YR = DAYS_PER_YR * SEC_PER_DAY

# Reference linear ephemeris centered near 1990 (zero-drift visualization frame)
T0_REF = 2447939.56752
P_REF = 0.87446705


def bjd_to_yr(t: np.ndarray | float) -> np.ndarray | float:
    return 2000.0 + (t - BJD_J2000) / DAYS_PER_YR


def bjd_to_tdb_str(t_bjd: float) -> str:
    """Format BJD_TDB as calendar string explicitly in TDB scale."""
    dt = datetime(2000, 1, 1, 12, 0) + timedelta(days=float(t_bjd - BJD_J2000))
    return dt.strftime("%Y-%m-%d %H:%M TDB")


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


def sinc_attenuation(freq_cd: float, t_exp_s: float) -> float:
    """Finite-exposure cadence smearing factor sinc(pi * f * t_exp)."""
    x = math.pi * (freq_cd / SEC_PER_DAY) * t_exp_s
    return 1.0 if abs(x) < 1e-12 else math.sin(x) / x


def lindegren2021_z5_mas(G: float, nu_eff: float, beta_deg: float) -> float:
    """Exact 5-parameter Gaia EDR3/DR3 parallax zero-point Z5(G, nu_eff, beta) in mas.

    Implements Table 9 and Eqs. (A.2)-(A.6) of Lindegren et al. (2021, A&A, 649, A4).
    Corrected parallax is varpi_corr = varpi_raw - Z5.
    """
    # Table 9 knots G and coefficients [q00, q01, q02, q10, q11, q20, q30, q40] (uas)
    G_knots = np.array([6.0, 10.8, 11.2, 11.8, 12.2, 12.9, 13.1, 15.9, 16.1, 17.5, 19.0, 20.0, 21.0])
    Q_tab = np.array(
        [
            [-26.98, -9.62, +27.40, -25.1, -0.0, -1257.0, 0.0, 0.0],
            [-27.23, -3.07, +23.04, +35.3, +15.7, -1257.0, 0.0, 0.0],
            [-30.33, -9.23, +9.08, -88.4, -11.8, -1257.0, 0.0, 0.0],
            [-33.54, -10.08, +13.28, -126.7, +11.6, -1257.0, 0.0, 0.0],
            [-13.65, -0.07, +9.35, -111.4, +40.6, -1257.0, 0.0, 0.0],
            [-19.53, -1.64, +15.86, -66.8, +20.6, -1257.0, 0.0, 0.0],
            [-37.99, +2.63, +16.14, -5.7, +14.0, -1257.0, +107.9, +104.3],
            [-38.33, +5.61, +15.42, 0.0, +18.7, -1189.0, +243.8, +155.2],
            [-31.05, +2.83, +8.59, 0.0, +15.5, -1404.0, +105.5, +170.7],
            [-29.18, -0.09, +2.41, 0.0, +24.5, -1165.0, +189.7, +325.0],
            [-18.40, +5.98, -6.46, 0.0, +5.5, 0.0, 0.0, +276.6],
            [-12.65, -4.57, -7.46, 0.0, +97.9, 0.0, 0.0, 0.0],
            [-18.22, -15.24, -18.54, 0.0, +128.2, 0.0, 0.0, 0.0],
        ],
        dtype=float,
    )
    Gc = float(np.clip(G, G_knots[0], G_knots[-1]))
    q = np.array([float(np.interp(Gc, G_knots, Q_tab[:, j])) for j in range(8)])
    q00, q01, q02, q10, q11, q20, q30, q40 = q

    # Color basis Eq. (A.3)
    c0 = 1.0
    if nu_eff <= 1.24:
        c1, c2, c3, c4 = -0.24, 0.24 ** 3, nu_eff - 1.24, 0.0
    elif nu_eff <= 1.48:
        c1, c2, c3, c4 = nu_eff - 1.48, (1.48 - nu_eff) ** 3, 0.0, 0.0
    elif nu_eff <= 1.72:
        c1, c2, c3, c4 = nu_eff - 1.48, 0.0, 0.0, 0.0
    else:
        c1, c2, c3, c4 = +0.24, 0.0, 0.0, nu_eff - 1.72

    # Ecliptic latitude basis Eq. (A.4)
    sb = math.sin(math.radians(beta_deg))
    b0, b1, b2 = 1.0, sb, sb * sb - 1.0 / 3.0

    z5_uas = (
        (q00 * b0 + q01 * b1 + q02 * b2) * c0
        + (q10 * b0 + q11 * b1) * c1
        + (q20 * b0) * c2
        + (q30 * b0) * c3
        + (q40 * b0) * c4
    )
    return float(z5_uas / 1000.0)


def mucciarelli2021_bprp0_giant(teff_K: float, feh: float) -> float:
    """Invert Mucciarelli, Bellazzini & Massari (2021, A&A, 653, A90, Table 1) giant (BP-RP)_0-Teff relation."""
    # theta = 5040/Teff = 0.5323 + 0.4775*C - 0.0344*C^2 - 0.0110*feh - 0.0020*feh^2 - 0.0009*feh*C
    theta = 5040.0 / float(teff_K)
    a = -0.0344
    b = 0.4775 - 0.0009 * feh
    c = 0.5323 - 0.0110 * feh - 0.0020 * (feh ** 2) - theta
    disc = max(b * b - 4.0 * a * c, 0.0)
    # Physical root in [0.33, 1.81]
    r1 = (-b + math.sqrt(disc)) / (2.0 * a)
    r2 = (-b - math.sqrt(disc)) / (2.0 * a)
    return float(r1 if 0.2 <= r1 <= 2.2 else r2)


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

    # Single-mode 1O-only RMS for comparison
    X1 = np.column_stack(cols[: offset + 2 * harmonics_f1])
    res_f1 = mag - X1 @ np.linalg.lstsq(X1, mag, rcond=None)[0]

    amps: dict[str, float] = {}
    phis: dict[str, float] = {}
    for idx_f, (name, _) in enumerate(freq_specs):
        c = float(beta[offset + 2 * idx_f])
        s = float(beta[offset + 2 * idx_f + 1])
        amps[name] = math.hypot(c, s) * 1000.0
        phis[name] = math.atan2(-s, c)

    r21 = amps.get("2f1", 0.0) / max(amps["f1"], 1e-9)
    r31 = amps.get("3f1", 0.0) / max(amps["f1"], 1e-9)
    phi21 = (phis.get("2f1", 0.0) - 2.0 * phis["f1"]) % (2.0 * math.pi)
    phi31 = (phis.get("3f1", 0.0) - 3.0 * phis["f1"]) % (2.0 * math.pi)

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

    # Bootstrap uncertainties (block-aware for dense TESS, i.i.d. for sparse ground/Gaia)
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
        "mean_yr": float(bjd_to_yr(float(np.mean(t)))),
        "baseline_mid_yr": float(bjd_to_yr(0.5 * (float(t.min()) + float(t.max())))),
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


def refine_two_periods(
    t: np.ndarray, mag: np.ndarray, P1_init: float, P2_init: float, include_trend: bool = False
) -> tuple[float, float, float, float]:
    """Nonlinear refinement of (P1, P2) simultaneously via 9-frequency beat model."""
    t0 = float(np.median(t))
    dt = t - t0
    span = max(float(np.ptp(dt)), 1.0)

    def _resid(par: np.ndarray) -> np.ndarray:
        f1, f2 = 1.0 / par[0], 1.0 / par[1]
        freqs = [f1, 2 * f1, 3 * f1, 4 * f1, f2, 2 * f2, f1 + f2, f2 - f1, 2 * f1 + f2]
        cols = [np.ones_like(dt)]
        if include_trend:
            cols.append(dt / span)
        cols.extend([fn(2.0 * math.pi * fr * dt) for fr in freqs for fn in (np.cos, np.sin)])
        X = np.column_stack(cols)
        b = np.linalg.lstsq(X, mag, rcond=None)[0]
        return mag - X @ b

    rr = least_squares(
        _resid,
        [P1_init, P2_init],
        bounds=([P1_init - 0.002, P2_init - 0.002], [P1_init + 0.002, P2_init + 0.002]),
        xtol=1e-12,
        ftol=1e-12,
    )
    J = rr.jac
    n_lin = 20 if include_trend else 19
    dof = max(t.size - n_lin - 2, 1)
    s2 = float(np.sum(rr.fun ** 2)) / dof
    cov = np.linalg.pinv(J.T @ J) * s2
    e1 = math.sqrt(max(float(cov[0, 0]), 1e-16))
    e2 = math.sqrt(max(float(cov[1, 1]), 1e-16))
    return float(rr.x[0]), e1, float(rr.x[1]), e2


def rayleigh_period_cycle_free(
    t_bjd: np.ndarray,
    p_min: float = 0.870,
    p_max: float = 0.880,
    n_grid: int = 80001,
    n_boot: int = 500,
    seed: int = 99,
) -> dict[str, Any]:
    """Truly cycle-count-free period determination from raw times via Rayleigh phase coherence."""
    t_rel = t_bjd - float(np.mean(t_bjd))
    f_grid = np.linspace(1.0 / p_max, 1.0 / p_min, n_grid)
    # Vectorized Rayleigh R(f) = |(1/N) sum exp(2pi i f t_rel)| in chunks
    R_vals = np.empty(n_grid, dtype=float)
    chunk = 4000
    for i0 in range(0, n_grid, chunk):
        fg = f_grid[i0 : i0 + chunk]
        ph = (2.0 * math.pi) * np.outer(t_rel, fg)
        c = np.mean(np.cos(ph), axis=0)
        s = np.mean(np.sin(ph), axis=0)
        R_vals[i0 : i0 + chunk] = np.hypot(c, s)

    pk = int(np.argmax(R_vals))
    f_coarse = float(f_grid[pk])
    # Fine zoom around peak (+/- 2e-5 d^-1)
    f_fine = np.linspace(f_coarse - 2e-5, f_coarse + 2e-5, 4001)
    ph_f = (2.0 * math.pi) * np.outer(t_rel, f_fine)
    R_fine = np.hypot(np.mean(np.cos(ph_f), axis=0), np.mean(np.sin(ph_f), axis=0))
    pk_f = int(np.argmax(R_fine))
    f_best = float(f_fine[pk_f])
    R_best = float(R_fine[pk_f])
    P_best = 1.0 / f_best

    # Secondary highest independent peak outside +/- 2/span for uniqueness verification
    span = max(float(np.ptp(t_bjd)), 1.0)
    mask_away = np.abs(f_grid - f_best) > (2.0 / span)
    R_second = float(np.max(R_vals[mask_away])) if np.any(mask_away) else 0.0

    # Local bootstrap uncertainty of Rayleigh peak (no cycle counts used!)
    rng = np.random.default_rng(seed)
    n = t_bjd.size
    f_loc = np.linspace(f_best - 1.5e-4, f_best + 1.5e-4, 601)
    cos_all = np.cos((2.0 * math.pi) * np.outer(t_rel, f_loc))
    sin_all = np.sin((2.0 * math.pi) * np.outer(t_rel, f_loc))
    p_boots = np.empty(n_boot, dtype=float)
    for b in range(n_boot):
        idx = rng.integers(0, n, size=n)
        rb = np.hypot(np.mean(cos_all[idx], axis=0), np.mean(sin_all[idx], axis=0))
        p_boots[b] = 1.0 / float(f_loc[int(np.argmax(rb))])

    # Also evaluate phase-dispersion-implied formal error from the unique Rayleigh period
    # (equivalent to linear fit of phases phi_k = (t_k - t_mean)/P_best - round(...) vs t_k)
    cycs = np.round((t_bjd - float(t_bjd[0])) / P_best)
    X = np.column_stack([np.ones_like(cycs), cycs - float(np.mean(cycs))])
    coef = np.linalg.lstsq(X, t_bjd, rcond=None)[0]
    resid = t_bjd - X @ coef
    s2 = float(np.sum(resid ** 2)) / max(n - 2, 1)
    p_err_ols = math.sqrt(float(np.linalg.pinv(X.T @ X)[1, 1]) * s2)
    p_err_boot = float(np.std(p_boots))

    return {
        "P1_rayleigh_d": round(P_best, 7),
        "P1_ols_verified_d": round(float(coef[1]), 7),
        "P1_err_boot_d": round(p_err_boot, 7),
        "P1_err_ols_d": round(p_err_ols, 7),
        "P1_err_d": round(max(p_err_boot, p_err_ols), 7),
        "rayleigh_R": round(R_best, 4),
        "rayleigh_R_second_peak": round(R_second, 4),
        "rayleigh_z": round(float(n * R_best * R_best), 2),
        "rayleigh_p_val": float(f"{math.exp(-n * R_best * R_best):.3e}"),
        "phase_rms_d": round(float(np.std(resid)), 5),
    }


def extract_raw_tesscut_sectors() -> tuple[dict[str, Any], dict[int, tuple[np.ndarray, np.ndarray]]]:
    """Extract custom aperture photometry directly from raw TESScut 11x11 FFI cubes."""
    results: dict[str, Any] = {}
    lcs: dict[int, tuple[np.ndarray, np.ndarray]] = {}

    # 1. Public QLP comparison from self-contained raw_data/tess_qlp_v470_cas.csv
    qlp_df = pd.read_csv(RAW_DIR / "tess_qlp_v470_cas.csv")
    qlp_stats: dict[int, dict[str, Any]] = {}
    for sec, sub_q in [
        (18, qlp_df[qlp_df["bjd_tdb"] < 2459000]),
        (58, qlp_df[(qlp_df["bjd_tdb"] > 2459500) & (qlp_df["bjd_tdb"] < 2460200)]),
        (85, qlp_df[qlp_df["bjd_tdb"] > 2460300]),
    ]:
        tq = sub_q["bjd_tdb"].to_numpy(float)
        mq = sub_q["mag_rel"].to_numpy(float)
        ok = np.isfinite(tq) & np.isfinite(mq)
        fq = fit_9freq_beat(tq[ok], mq[ok], 1.0 / 0.87458, 1.0 / 0.70223, include_trend=False, n_boot=200, seed=50 + sec)
        qlp_stats[sec] = {
            "n_pts": fq["n_pts"],
            "mid_yr": round(fq["mid_yr"], 4),
            "A_f1_mmag": fq["A_f1_mmag"],
            "A_f1_err_mmag": fq["A_f1_err_mmag"],
            "A_f2_mmag": fq["A_f2_mmag"],
            "A_f2_err_mmag": fq["A_f2_err_mmag"],
            "A2_over_A1": fq["A2_over_A1"],
            "A_f1_plus_f2_mmag": fq["A_f1_plus_f2_mmag"],
            "A_f2_minus_f1_mmag": fq["A_f2_minus_f1_mmag"],
            "R21": fq["R21"],
            "rms_f1_only_mmag": fq["rms_f1_only_mmag"],
            "rms_beat_mmag": fq["rms_beat_mmag"],
        }

    # 2. Exact Gaia DR3 crowding audit (84 total entries = V470 Cas + 83 neighbors inside 84")
    nbr = pd.read_csv(RAW_DIR / "gaia_dr3_neighbors_84arcsec.csv")
    target_row = nbr.iloc[0]
    neighbors_only = nbr.iloc[1:].copy()
    rp0 = float(target_row["phot_rp_mean_mag"])
    g0 = float(target_row["phot_g_mean_mag"])
    f0 = 10.0 ** (-0.4 * rp0)

    crowding: dict[str, Any] = {
        "n_total_sources_84arcsec": int(len(nbr)),
        "n_neighbors_84arcsec": int(len(neighbors_only)),
        "target_G_mag": round(g0, 3),
        "target_RP_mag": round(rp0, 3),
    }
    # Nearest neighbor & brightest neighbors within 21", 31.5", 84"
    nearest = neighbors_only.loc[neighbors_only["sep_arcsec"].idxmin()]
    crowding["nearest_neighbor"] = {
        "source_id": int(nearest["source_id"]),
        "sep_arcsec": round(float(nearest["sep_arcsec"]), 2),
        "G_mag": round(float(nearest["phot_g_mean_mag"]), 2),
        "RP_mag": round(float(nearest["phot_rp_mean_mag"]), 2),
        "delta_G_mag": round(float(nearest["phot_g_mean_mag"]) - g0, 2),
    }
    for tag, rlim in (("within_21arcsec", 21.0), ("within_31_5arcsec", 31.5), ("within_84arcsec", 84.0)):
        sub_only = neighbors_only[neighbors_only["sep_arcsec"] <= rlim]
        br = sub_only.loc[sub_only["phot_g_mean_mag"].idxmin()]
        crowding[f"brightest_neighbor_{tag}"] = {
            "source_id": int(br["source_id"]),
            "sep_arcsec": round(float(br["sep_arcsec"]), 2),
            "G_mag": round(float(br["phot_g_mean_mag"]), 2),
            "RP_mag": round(float(br["phot_rp_mean_mag"]), 2),
            "delta_G_mag": round(float(br["phot_g_mean_mag"]) - g0, 2),
        }

    for r_arc in (21.0, 31.5, 42.0, 63.0):
        sub_n = nbr[nbr["sep_arcsec"] <= r_arc]
        ftot = float(np.nansum(10.0 ** (-0.4 * sub_n["phot_rp_mean_mag"].to_numpy(float))))
        crowding[f"r_{r_arc:.1f}arcsec"] = {
            "n_total_sources": int(len(sub_n)),
            "n_neighbors": int(len(sub_n) - 1),
            "target_flux_fraction": round(f0 / ftot, 4),
            "contamination_pct": round((1.0 - f0 / ftot) * 100.0, 2),
        }

    # 3. Exposure smearing sinc(pi * f * t_exp) audit (S18 1800-s vs S58/S85 200-s)
    f1_nom, f2_nom = 1.0 / 0.87458, 1.0 / 0.70222
    s18_f1, s18_f2 = sinc_attenuation(f1_nom, 1800.0), sinc_attenuation(f2_nom, 1800.0)
    s58_f1, s58_f2 = sinc_attenuation(f1_nom, 200.0), sinc_attenuation(f2_nom, 200.0)
    smearing = {
        "S18_1800s_sinc_f1": round(s18_f1, 6),
        "S18_1800s_sinc_f2": round(s18_f2, 6),
        "S18_1800s_attenuation_f1_pct": round((s18_f1 - 1.0) * 100.0, 3),
        "S18_1800s_attenuation_f2_pct": round((s18_f2 - 1.0) * 100.0, 3),
        "S18_1800s_ratio_attenuation_pct": round((s18_f2 / s18_f1 - 1.0) * 100.0, 4),
        "S58_S85_200s_sinc_f1": round(s58_f1, 6),
        "S58_S85_200s_sinc_f2": round(s58_f2, 6),
        "S58_S85_200s_ratio_attenuation_pct": round((s58_f2 / s58_f1 - 1.0) * 100.0, 5),
    }

    results["gaia_tess_crowding"] = crowding
    results["qlp_comparison"] = qlp_stats
    results["cadence_smearing_sinc"] = smearing

    # 4. Raw TESScut FFI extraction across 3 concentric apertures per sector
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
                df_out = pd.DataFrame({"bjd_tdb": np.round(ts, 6), "rel_mag": np.round(ms, 6)})
                df_out.to_csv(DATA_DIR / f"tess_raw_s{sec:02d}.csv", index=False)

        assert primary_t is not None and primary_m is not None
        lcs[sec] = (primary_t, primary_m)

        # Single-sector nonlinear period refinement (m3)
        p1_s, e1_s, p2_s, e2_s = refine_two_periods(primary_t, primary_m, p1_nom, 0.702223, include_trend=True)
        # Re-check aperture spread of A2/A1
        ap_ratios = [ap_audit[k]["A2_over_A1"] for k in ("5px_cross", "9px_3x3", "13px_r2")]
        ap_spread = round(float(max(ap_ratios) - min(ap_ratios)), 5)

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
            "mid_yr": round(float(bjd_to_yr(0.5 * (float(primary_t.min()) + float(primary_t.max())))), 4),
            "median_yr": round(float(bjd_to_yr(float(np.median(primary_t)))), 4),
            "single_sector_period": {
                "P1_d": round(p1_s, 6),
                "P1_err_d": round(e1_s, 6),
                "P2_d": round(p2_s, 6),
                "P2_err_d": round(e2_s, 6),
                "P2_over_P1": round(p2_s / p1_s, 5),
            },
            "aperture_ratio_spread": ap_spread,
            "apertures": ap_audit,
            "half_sector_maxima": halves,
        }

    # Joint 3-sector & 2-sector raw TESS period determinations (using true baseline midpoints!)
    t_all = np.concatenate([lcs[18][0], lcs[58][0], lcs[85][0]])
    m_all = np.concatenate([lcs[18][1], lcs[58][1], lcs[85][1]])
    p1_j, e1_j, p2_j, e2_j = refine_two_periods(t_all, m_all, 0.874575, 0.702228)

    t_58_85 = np.concatenate([lcs[58][0], lcs[85][0]])
    m_58_85 = np.concatenate([lcs[58][1], lcs[85][1]])
    p1_58, e1_58, p2_58, e2_58 = refine_two_periods(t_58_85, m_58_85, 0.874582, 0.702230)

    results["sectors"] = sectors_out
    results["joint_raw_s18_s58_s85"] = {
        "n_pts": int(t_all.size),
        "mid_yr": round(float(bjd_to_yr(0.5 * (float(t_all.min()) + float(t_all.max())))), 3),
        "mean_yr": round(float(bjd_to_yr(float(np.mean(t_all)))), 3),
        "median_yr": round(float(bjd_to_yr(float(np.median(t_all)))), 3),
        "P1_d": round(p1_j, 8),
        "P1_err_d": round(e1_j, 8),
        "P2_d": round(p2_j, 8),
        "P2_err_d": round(e2_j, 8),
        "P2_over_P1": round(p2_j / p1_j, 6),
    }
    results["joint_raw_s58_s85"] = {
        "n_pts": int(t_58_85.size),
        "mid_yr": round(float(bjd_to_yr(0.5 * (float(t_58_85.min()) + float(t_58_85.max())))), 3),
        "mean_yr": round(float(bjd_to_yr(float(np.mean(t_58_85)))), 3),
        "median_yr": round(float(bjd_to_yr(float(np.median(t_58_85)))), 3),
        "P1_d": round(p1_58, 8),
        "P1_err_d": round(e1_58, 8),
        "P2_d": round(p2_58, 8),
        "P2_err_d": round(e2_58, 8),
        "P2_over_P1": round(p2_58 / p1_58, 6),
    }

    r18 = sectors_out["S18"]["apertures"]["9px_3x3"]["A2_over_A1"]
    r58 = sectors_out["S58"]["apertures"]["9px_3x3"]["A2_over_A1"]
    r85 = sectors_out["S85"]["apertures"]["9px_3x3"]["A2_over_A1"]
    r18_smear_corr = round(r18 / (s18_f2 / s18_f1), 5)
    results["tess_ratio_evolution_9px"] = {
        "S18_2019_87": r18,
        "S18_smearing_corrected": r18_smear_corr,
        "S58_2022_87": r58,
        "S85_2024_85": r85,
        "S18_to_S58_pct": round((r58 / r18 - 1.0) * 100.0, 2),
        "S58_to_S85_pct": round((r85 / r58 - 1.0) * 100.0, 2),
        "S18_to_S58_A_f1p2_pct": round(
            (sectors_out["S58"]["apertures"]["9px_3x3"]["A_f1_plus_f2_mmag"]
             / sectors_out["S18"]["apertures"]["9px_3x3"]["A_f1_plus_f2_mmag"] - 1.0) * 100.0, 2
        ),
        "S58_to_S85_A_f1p2_pct": round(
            (sectors_out["S85"]["apertures"]["9px_3x3"]["A_f1_plus_f2_mmag"]
             / sectors_out["S58"]["apertures"]["9px_3x3"]["A_f1_plus_f2_mmag"] - 1.0) * 100.0, 2
        ),
        "S58_to_S85_A_f2m1_pct": round(
            (sectors_out["S85"]["apertures"]["9px_3x3"]["A_f2_minus_f1_mmag"]
             / sectors_out["S58"]["apertures"]["9px_3x3"]["A_f2_minus_f1_mmag"] - 1.0) * 100.0, 2
        ),
    }
    return results, lcs


def _fit_sinusoid_grid(
    t: np.ndarray, y: np.ndarray, e: np.ndarray, p_grid: np.ndarray
) -> tuple[float, float, np.ndarray, float, float, float]:
    """Weighted sinusoid scan + constant & linear comparison on (t, y, e)."""
    w = 1.0 / e
    y_bar = float(np.average(y, weights=w * w))
    chi2_const = float(np.sum(((y - y_bar) * w) ** 2))
    X_lin = np.column_stack([np.ones_like(t), t - float(np.mean(t))])
    b_lin = np.linalg.lstsq(X_lin * w[:, None], y * w, rcond=None)[0]
    chi2_lin = float(np.sum(((y - X_lin @ b_lin) * w) ** 2))

    best_c2 = 1e30
    best_p = float(p_grid[0])
    best_b = np.zeros(3)
    for pm in p_grid:
        Xm = np.column_stack([np.ones_like(t), np.cos(2.0 * math.pi * t / pm), np.sin(2.0 * math.pi * t / pm)])
        bm = np.linalg.lstsq(Xm * w[:, None], y * w, rcond=None)[0]
        c2 = float(np.sum(((y - Xm @ bm) * w) ** 2))
        if c2 < best_c2:
            best_c2, best_p, best_b = c2, float(pm), bm
    R2 = (chi2_const - best_c2) / max(chi2_const, 1e-12)
    return best_c2, best_p, best_b, chi2_const, chi2_lin, R2


def _profile_jitter_sinusoid(
    t: np.ndarray, y: np.ndarray, e_raw: np.ndarray, p_grid: np.ndarray
) -> dict[str, Any]:
    """Profile-MLE intrinsic-scatter jitter sigma_int for sinusoid vs constant & linear models."""
    def _best_for_model(kind: str, pm: float | None = None) -> tuple[float, float, np.ndarray, float]:
        best_nll, best_j, best_b, best_c2 = 1e30, 0.0, np.zeros(1), 0.0
        for jit in np.concatenate([[0.0], np.geomspace(1e-4, 0.12, 80)]):
            v = e_raw * e_raw + jit * jit
            w = 1.0 / np.sqrt(v)
            if kind == "const":
                X = np.ones((t.size, 1))
            elif kind == "linear":
                X = np.column_stack([np.ones_like(t), t - float(np.mean(t))])
            else:
                assert pm is not None
                X = np.column_stack([np.ones_like(t), np.cos(2.0 * math.pi * t / pm), np.sin(2.0 * math.pi * t / pm)])
            b = np.linalg.lstsq(X * w[:, None], y * w, rcond=None)[0]
            res = y - X @ b
            c2 = float(np.sum((res * res) / v))
            nll = 0.5 * float(np.sum(np.log(2.0 * math.pi * v)) + c2)
            if nll < best_nll:
                best_nll, best_j, best_b, best_c2 = nll, float(jit), b, c2
        return best_nll, best_j, best_b, best_c2

    nll_c, j_c, _, _ = _best_for_model("const")
    nll_l, j_l, _, _ = _best_for_model("linear")
    best_s = (1e30, 0.0, 0.0, np.zeros(3), 0.0)
    for pm in p_grid[::2]:  # fine 0.01 yr step for profile jitter scan, then polish
        nll, jv, bv, c2v = _best_for_model("sin", float(pm))
        if nll < best_s[0]:
            best_s = (nll, float(pm), jv, bv, c2v)
    # Local polish around best_s[1]
    for pm in np.linspace(max(p_grid[0], best_s[1] - 0.10), min(p_grid[-1], best_s[1] + 0.10), 81):
        nll, jv, bv, c2v = _best_for_model("sin", float(pm))
        if nll < best_s[0]:
            best_s = (nll, float(pm), jv, bv, c2v)

    n = t.size
    bic_c = 2.0 * nll_c + 2 * math.log(n)
    bic_l = 2.0 * nll_l + 3 * math.log(n)
    bic_s = 2.0 * best_s[0] + 5 * math.log(n)  # mean, A, phi, P, sigma_int
    return {
        "best_P_yr": round(best_s[1], 3),
        "sigma_int_sin": round(best_s[2], 4),
        "sigma_int_const": round(j_c, 4),
        "chi2_at_mle_jitter": round(best_s[4], 2),
        "dof_sin": int(n - 4),
        "bic_const": round(bic_c, 2),
        "bic_linear": round(bic_l, 2),
        "bic_sin": round(bic_s, 2),
        "delta_bic_sin_vs_const": round(bic_c - bic_s, 2),
        "delta_bic_sin_vs_linear": round(bic_l - bic_s, 2),
        "beta_sin": [round(float(x), 5) for x in best_s[3]],
    }


def _full_grid_permutation_fap(
    t: np.ndarray,
    y: np.ndarray,
    e: np.ndarray,
    p_grid: np.ndarray,
    dchi2_obs: float,
    r2_obs: float,
    n_perm: int = 2000,
    seed: int = 2026,
) -> dict[str, Any]:
    """Exact vectorized full-grid permutation FAP (zero grid downsampling!) for Delta chi^2 and R^2."""
    n = t.size
    w = 1.0 / e
    w2 = w * w
    # Precompute projection matrices onto [1, cos(2pi t/P), sin(2pi t/P)] in weighted space for every P
    # Using QR decomposition of W * X_m for each period => O(N * 3) per perm, vectorized across all P!
    n_p = p_grid.size
    Q_all = np.empty((n_p, n, 3), dtype=float)
    ones_w = w.copy()
    for i, pm in enumerate(p_grid):
        ang = (2.0 * math.pi / float(pm)) * t
        Xm_w = np.column_stack([ones_w, w * np.cos(ang), w * np.sin(ang)])
        q_mat, _ = np.linalg.qr(Xm_w, mode="reduced")
        Q_all[i] = q_mat

    # Weighted constant unit vector
    u0 = ones_w / math.sqrt(float(np.sum(w2)))
    rng = np.random.default_rng(seed)
    exc_dc2 = 0
    exc_r2 = 0
    for _ in range(n_perm):
        yp = rng.permutation(y)
        yw = yp * w
        tot_e = float(np.dot(yw, yw))
        c0 = float(np.dot(u0, yw))
        chi2_0 = max(tot_e - c0 * c0, 1e-12)
        # Project yw onto all n_p 3D subspaces simultaneously: proj = Q_all^T @ yw -> shape (n_p, 3)
        proj = np.einsum("pij,i->pj", Q_all, yw)
        fit_e = np.sum(proj * proj, axis=1)
        chi2_min = float(np.min(tot_e - fit_e))
        dc2 = chi2_0 - chi2_min
        r2 = dc2 / chi2_0
        if dc2 >= dchi2_obs - 1e-10:
            exc_dc2 += 1
        if r2 >= r2_obs - 1e-10:
            exc_r2 += 1

    return {
        "n_perm": int(n_perm),
        "n_grid_periods": int(n_p),
        "fap_delta_chi2": round(exc_dc2 / float(n_perm), 4),
        "fap_r2_scale_invariant": round(exc_r2 / float(n_perm), 4),
    }


def analyze_gaia_and_ztf_modulation(tess_res: dict[str, Any]) -> dict[str, Any]:
    """Build complete multi-observatory 1O/2O amplitude & phase modulation track (1999-2025.8)."""
    # 1. Gaia DR3 epoch photometry (2014.66-2017.40) + vari_cepheid comparison (m2, m7)
    ep = pd.read_csv(RAW_DIR / "gaia_dr3_epoch_photometry.csv")
    g_src = json.loads((RAW_DIR / "gaia_dr3_source_full.json").read_text(encoding="utf-8"))[0]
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
    p1_g, e1_g, p2_g, e2_g = refine_two_periods(gaia_g_t, gaia_g_m, 0.874548, 0.70220)
    gaia_direct_period = {
        "n_total_transits_table": int(len(ep)),
        "n_pts": int(gaia_g_t.size),
        "mid_yr": round(float(bjd_to_yr(0.5 * (float(gaia_g_t.min()) + float(gaia_g_t.max())))), 3),
        "mean_yr": round(float(bjd_to_yr(float(np.mean(gaia_g_t)))), 3),
        "median_yr": round(float(bjd_to_yr(float(np.median(gaia_g_t)))), 3),
        "P1_d": round(p1_g, 7),
        "P1_err_d": round(e1_g, 7),
        "P2_d": round(p2_g, 7),
        "P2_err_d": round(e2_g, 7),
        "P2_over_P1": round(p2_g / p1_g, 6),
        "gaia_vari_cepheid_p1_o": round(float(g_src["p1_o"]), 7),
        "gaia_vari_cepheid_p2_o": round(float(g_src["p2_o"]), 7),
        "diff_p1_vs_vari_cepheid_sigma": round(abs(p1_g - float(g_src["p1_o"])) / max(e1_g, 1e-9), 2),
        "diff_p2_vs_vari_cepheid_sigma": round(abs(p2_g - float(g_src["p2_o"])) / max(e2_g, 1e-9), 2),
    }

    yr_g = bjd_to_yr(gaia_g_t)
    gaia_halves = []
    for lbl, y0, y1 in (("Gaia_G_2015", 2014.5, 2016.0), ("Gaia_G_2017", 2016.0, 2017.6)):
        sel = (yr_g >= y0) & (yr_g < y1)
        fh = fit_9freq_beat(
            gaia_g_t[sel], gaia_g_m[sel], 1.0 / p1_g, 1.0 / p2_g, harmonics_f1=3, include_2f2=False, include_2f1_f2=False, n_boot=400, seed=310
        )
        gaia_halves.append({"label": lbl, **{k: v for k, v in fh.items() if k != "beta"}})

    # 2. ZTF g full-baseline + 8-season modulation & 10-chunk self-contained O-C timings
    ztf = pd.read_csv(RAW_DIR / "ztf_g_v470_cas.csv")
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
        "mid_yr": round(float(bjd_to_yr(0.5 * (float(t_z.min()) + float(t_z.max())))), 3),
        "mean_yr": round(float(bjd_to_yr(float(np.mean(t_z)))), 3),
        "median_yr": round(float(bjd_to_yr(t_ref_z)), 3),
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

    season_bins = [
        (2018.3, 2019.3), (2019.3, 2020.3), (2020.3, 2021.3), (2021.3, 2022.3),
        (2022.3, 2023.3), (2023.3, 2024.3), (2024.3, 2025.3), (2025.3, 2026.0),
    ]
    ztf_seasons = []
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

    # Self-contained 10 beat-cleaned ZTF O-C maxima + sub-seasonal 2019-2021 alias test (M1.4 & M2.3)
    # Split the 2 richest seasons (2019-2020 N=133, 2020-2021 N=109) into chronological halves => 10 chunks
    beta_all = np.array(ztf_full["beta"], dtype=float)
    c_1o = beta_all[1:9]
    phg = np.linspace(0.0, 1.0, 4000, endpoint=False)
    tmpl_g = np.zeros_like(phg)
    for k in range(1, 5):
        tmpl_g += c_1o[2 * (k - 1)] * np.cos(2.0 * math.pi * k * phg) + c_1o[2 * (k - 1) + 1] * np.sin(2.0 * math.pi * k * phg)
    t_max_master = t_ref_z + float(phg[int(np.argmin(tmpl_g))]) * p1_z

    def _eval_1o_master(t_arr: np.ndarray, dt_shift: float) -> np.ndarray:
        ph = (t_arr - t_ref_z - dt_shift) / p1_z
        val = np.zeros_like(t_arr)
        for k in range(1, 5):
            val += c_1o[2 * (k - 1)] * np.cos(2.0 * math.pi * k * ph) + c_1o[2 * (k - 1) + 1] * np.sin(2.0 * math.pi * k * ph)
        return val

    f1_z, f2_z = 1.0 / p1_z, 1.0 / p2_z
    ztf_10_timings: list[dict[str, Any]] = []
    ztf_subseasonal_2019_2021: list[dict[str, Any]] = []
    for s_idx, (y0, y1) in enumerate(season_bins):
        sel = (yr_z >= y0) & (yr_z < y1)
        ts, ms = t_z[sel], m_z[sel]
        ord_s = np.argsort(ts)
        ts, ms = ts[ord_s], ms[ord_s]
        if ts.size >= 100:
            half = ts.size // 2
            chunks = [
                (ts[:half], ms[:half], f"ZTF_g_{int(y0)}_{int(y1)}_H1", True),
                (ts[half:], ms[half:], f"ZTF_g_{int(y0)}_{int(y1)}_H2", True),
            ]
        else:
            chunks = [(ts, ms, f"ZTF_g_{int(y0)}_{int(y1)}", False)]
        for c_i, (tc, mc, lbl, is_sub) in enumerate(chunks):
            dt0 = tc - t_ref_z
            freqs2 = [f2_z, f1_z + f2_z, f2_z - f1_z] if tc.size >= 35 else [f2_z]
            X2 = np.column_stack([np.ones_like(dt0)] + [fn(2.0 * math.pi * fr * dt0) for fr in freqs2 for fn in (np.cos, np.sin)])

            def _resid_t(par: np.ndarray) -> np.ndarray:
                r = mc - _eval_1o_master(tc, float(par[0]))
                b2 = np.linalg.lstsq(X2, r, rcond=None)[0]
                return r - X2 @ b2

            rr = least_squares(_resid_t, [0.0], bounds=([-0.15], [0.15]), xtol=1e-12, ftol=1e-12)
            dt_s = float(rr.x[0])
            dof_c = max(tc.size - X2.shape[1] - 1, 1)
            s2_c = float(np.sum(rr.fun ** 2)) / dof_c
            err_dt = math.sqrt(s2_c / max(float((rr.jac.T @ rr.jac)[0, 0]), 1e-16))
            t_mid_c = float(np.median(tc))
            t_max_c = t_max_master + dt_s
            t_max_c += round((t_mid_c - t_max_c) / p1_z) * p1_z
            ztf_10_timings.append(
                {
                    "label": lbl,
                    "n_pts": int(tc.size),
                    "mid_yr": round(float(bjd_to_yr(t_mid_c)), 4),
                    "t_max_bjd": round(float(t_max_c), 6),
                    "t_max_err_d": round(max(float(err_dt), 0.0012), 6),
                }
            )
            if is_sub:
                fsub = fit_9freq_beat(
                    tc, mc, f1_z, f2_z, t_ref=t_ref_z, harmonics_f1=3, include_2f2=False, include_2f1_f2=False, n_boot=400, seed=450 + s_idx * 10 + c_i
                )
                ztf_subseasonal_2019_2021.append(
                    {
                        "label": lbl,
                        "n_pts": fsub["n_pts"],
                        "mid_yr": round(fsub["mid_yr"], 4),
                        "A2_over_A1": fsub["A2_over_A1"],
                        "A2_over_A1_err": fsub["A2_over_A1_err"],
                    }
                )

    # 3. ZTF A(f1) constancy test & phi(f2) phase-wave significance (M2.4)
    prec_z = [z for z in ztf_seasons if z["n_pts"] >= 40]
    zy = np.array([z["mid_yr"] for z in prec_z], dtype=float)
    za1 = np.array([z["A_f1_mmag"] for z in prec_z], dtype=float)
    za1_e = np.array([z["A_f1_err_mmag"] for z in prec_z], dtype=float)
    w_a1 = 1.0 / (za1_e ** 2)
    a1_mean = float(np.sum(w_a1 * za1) / np.sum(w_a1))
    chi2_a1 = float(np.sum(((za1 - a1_mean) / za1_e) ** 2))
    dof_z = len(prec_z) - 1
    p_a1 = float(chi2_dist.sf(chi2_a1, dof_z))

    zp2 = np.array([z["phi_f2_rad"] for z in prec_z], dtype=float)
    zp2_e = np.array([z["phi_f2_err_rad"] for z in prec_z], dtype=float)
    w_p2 = 1.0 / (zp2_e ** 2)
    p2_mean = float(np.sum(w_p2 * zp2) / np.sum(w_p2))
    chi2_p2 = float(np.sum(((zp2 - p2_mean) / zp2_e) ** 2))
    p_p2 = float(chi2_dist.sf(chi2_p2, dof_z))
    phi2_diagnostics = {
        "n_precision_ztf_seasons": len(prec_z),
        "A_f1_weighted_mean_mmag": round(a1_mean, 2),
        "A_f1_const_chi2": round(chi2_a1, 2),
        "A_f1_const_dof": int(dof_z),
        "A_f1_const_chi2_red": round(chi2_a1 / dof_z, 3),
        "A_f1_const_p_val": round(p_a1, 4),
        "phi_f2_weighted_mean_rad": round(p2_mean, 3),
        "phi_f2_const_chi2": round(chi2_p2, 2),
        "phi_f2_const_dof": int(dof_z),
        "phi_f2_const_chi2_red": round(chi2_p2 / dof_z, 3),
        "phi_f2_const_p_val": float(f"{p_p2:.3e}"),
        "phi_f2_peak_to_peak_rad": round(float(np.ptp(zp2)), 3),
        "half_span_yr": round(0.5 * float(np.ptp(zy)), 2),
    }

    # 4. Honest full 9-frequency pre-whitened residual audit around f2 (M2.4)
    dt_z = t_z - t_ref_z
    span_z = float(np.ptp(dt_z))
    freqs_9 = [f1_z, 2 * f1_z, 3 * f1_z, 4 * f1_z, f2_z, 2 * f2_z, f1_z + f2_z, f2_z - f1_z, 2 * f1_z + f2_z]
    X9 = np.column_stack([np.ones_like(dt_z)] + [fn(2.0 * math.pi * fr * dt_z) for fr in freqs_9 for fn in (np.cos, np.sin)])
    b9 = np.linalg.lstsq(X9, m_z, rcond=None)[0]
    res9 = m_z - X9 @ b9

    # Local scan around f2 (+/- 0.005 d^-1) AND broader off-band noise floor (f2 +/- [0.01, 0.05] d^-1)
    fgrid = np.linspace(f2_z - 0.005, f2_z + 0.005, 4001)
    am9 = np.empty_like(fgrid)
    for ii, fr in enumerate(fgrid):
        Xf = np.column_stack([np.ones_like(dt_z), np.cos(2.0 * math.pi * fr * dt_z), np.sin(2.0 * math.pi * fr * dt_z)])
        bf = np.linalg.lstsq(Xf, res9, rcond=None)[0]
        am9[ii] = math.hypot(float(bf[1]), float(bf[2])) * 1000.0
    pk9 = int(np.argmax(am9))
    fpk9 = float(fgrid[pk9])
    apk9 = float(am9[pk9])
    df9 = fpk9 - f2_z

    # Off-band mean amplitude noise in standard Breger et al. (1993) 1 d^-1 window (f2 +/- 0.5 d^-1, excl. f2 & f1)
    off_raw = np.linspace(f2_z - 0.50, f2_z + 0.50, 2001)
    off_grid = off_raw[(np.abs(off_raw - f2_z) > 0.005) & (np.abs(off_raw - f1_z) > 0.01)]
    am_off = np.empty_like(off_grid)
    for ii, fr in enumerate(off_grid):
        Xf = np.column_stack([np.ones_like(dt_z), np.cos(2.0 * math.pi * fr * dt_z), np.sin(2.0 * math.pi * fr * dt_z)])
        bf = np.linalg.lstsq(Xf, res9, rcond=None)[0]
        am_off[ii] = math.hypot(float(bf[1]), float(bf[2])) * 1000.0
    off_mean_noise = float(np.mean(am_off))
    loc_med_noise = float(np.median(am9))

    # Spectral window |W(df9)| and symmetric positive sideband at f2 - df9
    win_at_df = float(abs(np.mean(np.exp(2.0j * math.pi * df9 * dt_z))))
    f_sym = f2_z - df9
    Xsym = np.column_stack([np.ones_like(dt_z), np.cos(2.0 * math.pi * f_sym * dt_z), np.sin(2.0 * math.pi * f_sym * dt_z)])
    bsym = np.linalg.lstsq(Xsym, res9, rcond=None)[0]
    a_sym = math.hypot(float(bsym[1]), float(bsym[2])) * 1000.0

    f2_sideband_audit = {
        "prewhitened_model": "full_9freq (f1..4f1, f2, 2f2, f1+f2, f2-f1, 2f1+f2)",
        "f2_cd": round(f2_z, 7),
        "peak_freq_cd": round(fpk9, 7),
        "df_cd": round(df9, 6),
        "df_in_rayleigh_units": round(abs(df9) * span_z, 2),
        "implied_timescale_yr": round(1.0 / (abs(df9) * DAYS_PER_YR), 2),
        "amp_mmag": round(apk9, 2),
        "local_median_noise_mmag": round(loc_med_noise, 2),
        "offband_mean_noise_mmag": round(off_mean_noise, 2),
        "snr_local_median": round(apk9 / max(loc_med_noise, 1e-6), 2),
        "snr_breger_offband_mean": round(apk9 / max(off_mean_noise, 1e-6), 2),
        "meets_breger_snr4": bool(apk9 / max(off_mean_noise, 1e-6) >= 4.0),
        "spectral_window_abs_W": round(win_at_df, 3),
        "symmetric_sideband_freq_cd": round(f_sym, 7),
        "symmetric_sideband_amp_mmag": round(a_sym, 2),
        "symmetric_sideband_snr_breger": round(a_sym / max(off_mean_noise, 1e-6), 2),
    }

    # 5. Assemble complete 26-year (1999-2025.8) A(f2)/A(f1) table
    mod_rows: list[dict[str, Any]] = [
        {"mid_yr": 1999.91, "source": "NSVS (KK16)", "band": "Unf(R)", "n_pts": 0, "A_f1_mmag": 137.0, "A_f2_mmag": 26.0, "A2_over_A1": round(26.0 / 137.0, 4), "A2_over_A1_err": 0.030, "phi_f2_rad": None, "phi_f2_err_rad": None, "precision_era": False},
        {"mid_yr": 2007.79, "source": "1SWASP (KK16)", "band": "Broad", "n_pts": 0, "A_f1_mmag": 189.0, "A_f2_mmag": 15.0, "A2_over_A1": round(15.0 / 189.0, 4), "A2_over_A1_err": 0.025, "phi_f2_rad": None, "phi_f2_err_rad": None, "precision_era": False},
        {"mid_yr": 2014.30, "source": "Tien Shan CCD (KK16)", "band": "V", "n_pts": 0, "A_f1_mmag": 244.7, "A_f2_mmag": 25.2, "A2_over_A1": round(25.2 / 244.7, 4), "A2_over_A1_err": 0.008, "phi_f2_rad": None, "phi_f2_err_rad": None, "precision_era": True},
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
                "phi_f2_err_rad": None,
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
                "phi_f2_err_rad": zs["phi_f2_err_rad"],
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
                "phi_f2_rad": None,
                "phi_f2_err_rad": None,
                "precision_era": True,
            }
        )
    mod_rows.sort(key=lambda r: r["mid_yr"])
    pd.DataFrame(mod_rows).to_csv(DATA_DIR / "table_a2_mode_modulation.csv", index=False)

    # 6. Contemporaneous ZTF g vs Raw TESS cross-instrument agreement with COMBINED error (m1!)
    cross_check = []
    for ep_lbl, z_idx, sec in (("2019.8", 1, "S18"), ("2022.8", 4, "S58"), ("2024.8", 6, "S85")):
        rz, ez = ztf_seasons[z_idx]["A2_over_A1"], ztf_seasons[z_idx]["A2_over_A1_err"]
        rt = tess_res["sectors"][sec]["apertures"]["9px_3x3"]["A2_over_A1"]
        et = max(tess_res["sectors"][sec]["apertures"]["9px_3x3"]["A2_over_A1_err"], 0.002)
        e_comb = math.hypot(ez, et)
        cross_check.append(
            {
                "epoch": ep_lbl,
                "ZTF_g": rz,
                "ZTF_err": ez,
                "TESS_raw": rt,
                "TESS_err": et,
                "combined_err": round(e_comb, 5),
                "diff_sigma": round(abs(rz - rt) / max(e_comb, 1e-5), 2),
            }
        )

    # 7. De-duplicated 10 independent epochs (inverse-variance merging the 3 ZTF+TESS pairs!) & 13 precision epochs (M2.1-M2.3)
    prec = [r for r in mod_rows if r["precision_era"]]
    t13 = np.array([r["mid_yr"] for r in prec], dtype=float)
    y13 = np.array([r["A2_over_A1"] for r in prec], dtype=float)
    e13_raw = np.array([r["A2_over_A1_err"] for r in prec], dtype=float)

    # Build 10 merged independent epochs
    ind_epochs: list[tuple[float, float, float, str]] = []
    used_idx: set[int] = set()
    for i, r in enumerate(prec):
        if i in used_idx:
            continue
        # Check if next row is contemporaneous (<0.20 yr) ZTF+TESS pair
        if i + 1 < len(prec) and abs(prec[i + 1]["mid_yr"] - r["mid_yr"]) < 0.20:
            r2 = prec[i + 1]
            w1, w2 = 1.0 / (r["A2_over_A1_err"] ** 2), 1.0 / (r2["A2_over_A1_err"] ** 2)
            t_m = (w1 * r["mid_yr"] + w2 * r2["mid_yr"]) / (w1 + w2)
            y_m = (w1 * r["A2_over_A1"] + w2 * r2["A2_over_A1"]) / (w1 + w2)
            e_m = 1.0 / math.sqrt(w1 + w2)
            ind_epochs.append((t_m, y_m, e_m, f"{r['source']}+{r2['source']}"))
            used_idx.add(i)
            used_idx.add(i + 1)
        else:
            ind_epochs.append((r["mid_yr"], r["A2_over_A1"], r["A2_over_A1_err"], r["source"]))
            used_idx.add(i)

    assert len(ind_epochs) == 10, f"Expected 10 independent epochs, got {len(ind_epochs)}"
    t10 = np.array([x[0] for x in ind_epochs], dtype=float)
    y10 = np.array([x[1] for x in ind_epochs], dtype=float)
    e10_raw = np.array([x[2] for x in ind_epochs], dtype=float)

    p_grid_long = np.linspace(1.8, 10.0, 1641)
    p_grid_full = np.linspace(0.6, 10.0, 1881)

    # Evaluate on 10 independent epochs with raw errors AND with profile-MLE intrinsic scatter jitter
    c2_10_raw, p_10_raw, b_10_raw, c2_const_10_raw, c2_lin_10_raw, r2_10_raw = _fit_sinusoid_grid(t10, y10, e10_raw, p_grid_long)
    prof_10 = _profile_jitter_sinusoid(t10, y10, e10_raw, p_grid_long)
    # Full-grid 2000-draw permutation FAP on 10 independent epochs (both raw errors and intrinsic-jitter errors!)
    e10_jit = np.sqrt(e10_raw ** 2 + prof_10["sigma_int_sin"] ** 2)
    c2_10_jit, p_10_jit, b_10_jit, c2_const_10_jit, c2_lin_10_jit, r2_10_jit = _fit_sinusoid_grid(t10, y10, e10_jit, p_grid_long)
    perm_10_raw = _full_grid_permutation_fap(t10, y10, e10_raw, p_grid_long, c2_const_10_raw - c2_10_raw, r2_10_raw, n_perm=2000, seed=2026)
    perm_10_jit = _full_grid_permutation_fap(t10, y10, e10_jit, p_grid_long, c2_const_10_jit - c2_10_jit, r2_10_jit, n_perm=2000, seed=2027)

    # Also evaluate 10-epoch F-test (3 extra params: A, phi, P -> dof1=3, dof2=n-4=6)
    f_stat_10 = ((c2_const_10_raw - c2_10_raw) / 3.0) / max(c2_10_raw / (10 - 4), 1e-12)
    f_pval_10 = float(f_dist.sf(f_stat_10, 3, 6))

    # Also evaluate extended grid including 1-yr sampling alias (P in [0.6, 10.0] yr) on both 10-epoch & 13-epoch
    c2_10_alias, p_10_alias, b_10_alias, _, _, _ = _fit_sinusoid_grid(t10, y10, e10_raw, np.linspace(1.05, 1.75, 701))
    c2_13_raw, p_13_raw, b_13_raw, c2_const_13_raw, c2_lin_13_raw, r2_13_raw = _fit_sinusoid_grid(t13, y13, e13_raw, p_grid_long)
    c2_13_alias, p_13_alias, b_13_alias, _, _, _ = _fit_sinusoid_grid(t13, y13, e13_raw, np.linspace(1.05, 1.75, 701))
    prof_13 = _profile_jitter_sinusoid(t13, y13, e13_raw, p_grid_long)

    # Sub-seasonal 2019-2021 alias test: compare 1.293-yr alias vs 3.46-yr long curve on the 4 chronological ZTF halves!
    tsub = np.array([x["mid_yr"] for x in ztf_subseasonal_2019_2021], dtype=float)
    ysub = np.array([x["A2_over_A1"] for x in ztf_subseasonal_2019_2021], dtype=float)
    esub = np.array([x["A2_over_A1_err"] for x in ztf_subseasonal_2019_2021], dtype=float)
    pred_long_sub = b_10_raw[0] + b_10_raw[1] * np.cos(2 * math.pi * tsub / p_10_raw) + b_10_raw[2] * np.sin(2 * math.pi * tsub / p_10_raw)
    pred_alias_sub = b_10_alias[0] + b_10_alias[1] * np.cos(2 * math.pi * tsub / p_10_alias) + b_10_alias[2] * np.sin(2 * math.pi * tsub / p_10_alias)
    chi2_sub_long = float(np.sum(((ysub - pred_long_sub) / esub) ** 2))
    chi2_sub_alias = float(np.sum(((ysub - pred_alias_sub) / esub) ** 2))

    # Also fit a smooth quasi-periodic GP (Matern-3/2 kernel on A2/A1 across the 10 independent epochs)
    # to capture non-strictly-periodic modulation and give an honest 2026-2027 forecast envelope!
    dt10 = np.abs(t10[:, None] - t10[None, :])
    y10_c = y10 - float(np.mean(y10))
    best_gp_m = (1e30, 0.05, 1.0, 0.01)
    for amp_m in np.linspace(0.03, 0.10, 15):
        for tau_m in np.linspace(0.5, 3.0, 26):
            for jit_m in (0.0, 0.005, 0.01, 0.015, 0.02):
                Km = (amp_m ** 2) * _kernel_matern32(dt10, tau_m) + np.diag(e10_raw ** 2 + jit_m ** 2)
                try:
                    cf = cho_factor(Km, lower=True)
                    al = cho_solve(cf, y10_c)
                    nll = 0.5 * (float(y10_c @ al) + 2.0 * float(np.sum(np.log(np.diag(cf[0])))) + 10 * math.log(2 * math.pi))
                    if nll < best_gp_m[0]:
                        best_gp_m = (nll, float(amp_m), float(tau_m), float(jit_m))
                except np.linalg.LinAlgError:
                    continue

    # Check peak epoch of best sinusoid (both 10-epoch raw and 10-epoch jittered)
    def _next_peak(pm: float, bm: np.ndarray, after_yr: float = 2025.5) -> float:
        phi_pk = math.atan2(float(bm[2]), float(bm[1]))
        tpk = (phi_pk / (2.0 * math.pi)) * pm
        while tpk < after_yr:
            tpk += pm
        return round(tpk, 2)

    # Gaia 2017.39 residual relative to 3.46-yr sinusoid (transparent reporting of non-strictly-sinusoidal scatter)
    g17_row = [r for r in prec if r["source"] == "Gaia_G_2017"][0]
    g17_pred = float(b_10_raw[0] + b_10_raw[1] * math.cos(2 * math.pi * g17_row["mid_yr"] / p_10_raw) + b_10_raw[2] * math.sin(2 * math.pi * g17_row["mid_yr"] / p_10_raw))
    g17_sigma = (g17_row["A2_over_A1"] - g17_pred) / g17_row["A2_over_A1_err"]

    return {
        "gaia_bands": gaia_bands,
        "gaia_direct_period": gaia_direct_period,
        "gaia_halves": gaia_halves,
        "ztf_full": {k: v for k, v in ztf_full.items() if k != "beta"},
        "ztf_direct_period": ztf_direct_period,
        "ztf_seasons": ztf_seasons,
        "ztf_10_timings": ztf_10_timings,
        "ztf_subseasonal_2019_2021": ztf_subseasonal_2019_2021,
        "ztf_a1_and_phi2_diagnostics": phi2_diagnostics,
        "ztf_f2_sideband_audit": f2_sideband_audit,
        "cross_instrument_ztf_vs_tess": cross_check,
        "independent_10_epochs": [
            {"mid_yr": round(t_i, 4), "A2_over_A1": round(y_i, 5), "A2_over_A1_err": round(e_i, 5), "label": lb}
            for t_i, y_i, e_i, lb in ind_epochs
        ],
        "cyclic_modulation_fit": {
            "n_independent_epochs": 10,
            "n_precision_epochs_all": 13,
            "raw_10ep_chi2_constant": round(c2_const_10_raw, 2),
            "raw_10ep_chi2_linear_decay": round(c2_lin_10_raw, 2),
            "raw_10ep_chi2_sinusoid": round(c2_10_raw, 2),
            "raw_10ep_dof_sin": 6,
            "raw_10ep_chi2_red_sin": round(c2_10_raw / 6.0, 2),
            "raw_10ep_delta_chi2_vs_const": round(c2_const_10_raw - c2_10_raw, 2),
            "raw_10ep_delta_chi2_vs_linear": round(c2_lin_10_raw - c2_10_raw, 2),
            "raw_10ep_r2": round(r2_10_raw, 4),
            "raw_10ep_F_stat": round(f_stat_10, 2),
            "raw_10ep_F_pval": round(f_pval_10, 4),
            "best_P_mod_yr_10ep_raw": round(p_10_raw, 3),
            "best_P_mod_d_10ep_raw": round(p_10_raw * DAYS_PER_YR, 1),
            "beta_10ep_raw": [round(float(x), 5) for x in b_10_raw],
            "mean_ratio_10ep_raw": round(float(b_10_raw[0]), 4),
            "semi_amp_ratio_10ep_raw": round(math.hypot(float(b_10_raw[1]), float(b_10_raw[2])), 4),
            "next_peak_yr_10ep_raw": _next_peak(p_10_raw, b_10_raw),
            "perm_10ep_raw_full_grid": perm_10_raw,
            "profile_jitter_10ep": prof_10,
            "best_P_mod_yr_10ep_jit": round(p_10_jit, 3),
            "beta_10ep_jit": [round(float(x), 5) for x in b_10_jit],
            "next_peak_yr_10ep_jit": _next_peak(p_10_jit, b_10_jit),
            "perm_10ep_jit_full_grid": perm_10_jit,
            "raw_13ep_chi2_const": round(c2_const_13_raw, 2),
            "raw_13ep_chi2_sin": round(c2_13_raw, 2),
            "raw_13ep_best_P_yr": round(p_13_raw, 3),
            "profile_jitter_13ep": prof_13,
            "gaia_2017_residual_sigma_vs_sin": round(g17_sigma, 2),
            "one_year_alias_test": {
                "alias_P_10ep_yr": round(p_10_alias, 3),
                "alias_chi2_10ep_raw": round(c2_10_alias, 2),
                "alias_beta_10ep": [round(float(x), 5) for x in b_10_alias],
                "alias_P_13ep_yr": round(p_13_alias, 3),
                "alias_chi2_13ep_raw": round(c2_13_alias, 2),
                "subseasonal_2019_2021_chi2_long_3p5yr": round(chi2_sub_long, 2),
                "subseasonal_2019_2021_chi2_alias_1p29yr": round(chi2_sub_alias, 2),
                "subseasonal_delta_chi2_favoring_long": round(chi2_sub_alias - chi2_sub_long, 2),
                "subseasonal_pred_long": [round(float(x), 4) for x in pred_long_sub],
                "subseasonal_pred_alias": [round(float(x), 4) for x in pred_alias_sub],
            },
            "matern32_gp_envelope_10ep": {
                "nll": round(best_gp_m[0], 3),
                "sigma_gp": round(best_gp_m[1], 4),
                "tau_yr": round(best_gp_m[2], 3),
                "sigma_jit": round(best_gp_m[3], 4),
                "mean_ratio": round(float(np.mean(y10)), 4),
            },
        },
        "modulation_table_rows": mod_rows,
    }


def _universal_kriging_matern32(
    t_obs: np.ndarray,
    E_obs: np.ndarray,
    y_obs: np.ndarray,
    s_obs: np.ndarray,
    sigma_red: float,
    tau_days: float,
    sigma_jit: float,
    t_eval: np.ndarray,
    E_eval: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Exact Universal Kriging for Quadratic + Matern-3/2 GP mean and variance on arbitrary grid."""
    e_c = float(np.mean(E_obs))
    sc_e = max(float(np.std(E_obs)), 1.0)
    u_obs = (E_obs - e_c) / sc_e
    u_ev = (E_eval - e_c) / sc_e
    X_obs = np.column_stack([np.ones_like(u_obs), u_obs, u_obs * u_obs])
    X_ev = np.column_stack([np.ones_like(u_ev), u_ev, u_ev * u_ev])

    dt_oo = np.abs(t_obs[:, None] - t_obs[None, :])
    K_oo = (sigma_red ** 2) * _kernel_matern32(dt_oo, tau_days)
    K_tot = K_oo + np.diag(s_obs ** 2 + sigma_jit ** 2)
    cf = cho_factor(K_tot, lower=True)

    Kinv_X = cho_solve(cf, X_obs)
    Kinv_y = cho_solve(cf, y_obs)
    cov_beta = np.linalg.inv(X_obs.T @ Kinv_X + 1e-14 * np.eye(3))
    beta = cov_beta @ (X_obs.T @ Kinv_y)
    resid = y_obs - X_obs @ beta
    alpha = cho_solve(cf, resid)

    # Deterministic mean & deterministic variance
    det_mean = X_ev @ beta
    det_var = np.sum((X_ev @ cov_beta) * X_ev, axis=1)

    # Universal Kriging conditional mean & full predictive variance (including beta uncertainty!)
    dt_eo = np.abs(t_eval[:, None] - t_obs[None, :])
    K_eo = (sigma_red ** 2) * _kernel_matern32(dt_eo, tau_days)
    uk_mean = det_mean + K_eo @ alpha

    # Exact UK variance: K_ss - K_eo K^{-1} K_oe + R^T cov_beta R, where R = X_ev^T - X_obs^T K^{-1} K_oe
    V = cho_solve(cf, K_eo.T)  # (N_obs, N_eval)
    R = X_ev.T - X_obs.T @ V  # (3, N_eval)
    gp_cond_var = np.maximum((sigma_red ** 2) - np.sum(K_eo.T * V, axis=0), 0.0)
    uk_var = np.maximum(gp_cond_var + np.sum((cov_beta @ R) * R, axis=0), 0.0)

    # Convert scaled beta to polynomial coefficients in raw E: c0 + c1*E + c2*E^2
    c2 = float(beta[2] / (sc_e ** 2))
    c1 = float(beta[1] / sc_e - 2.0 * beta[2] * e_c / (sc_e ** 2))
    c0 = float(beta[0] - beta[1] * e_c / sc_e + beta[2] * (e_c ** 2) / (sc_e ** 2))
    return det_mean, np.sqrt(np.maximum(det_var, 0.0)), uk_mean, np.sqrt(uk_var), np.array([c0, c1, c2]), cov_beta


def run_complete_68yr_oc_analysis(tess_res: dict[str, Any], mod_res: dict[str, Any]) -> dict[str, Any]:
    """Assemble all 63 homogenized BJD_TDB maxima across 6 archives and run full GP/stochastic/5-era O-C."""
    bav_raw = pd.read_csv(RAW_DIR / "bavd_r14_v470_cas.csv")
    rows: list[dict[str, Any]] = []

    # 1. Historical BAVD R14 (all 42 maxima, 1958-2011.8)
    for _, r in bav_raw.iterrows():
        rows.append(
            {
                "bjd_tdb": float(r["t_bjd_tdb"]),
                "err_d": float(r["t_err_days"]),
                "source": "BAV",
                "band": str(r["sub_source"]),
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

    # 4. Self-contained beat-cleaned ZTF g maxima (10 chunks across 8 seasons, splitting 2019-2020 & 2020-2021)
    for zt in mod_res["ztf_10_timings"]:
        rows.append(
            {
                "bjd_tdb": float(zt["t_max_bjd"]),
                "err_d": float(zt["t_max_err_d"]),
                "source": "ZTF",
                "band": "ZTF g",
                "note": zt["label"],
            }
        )

    # 5. Raw TESScut beat-cleaned half-sector maxima (S18 H1/H2, S58 H1/H2, S85 H1/H2 = 6 maxima)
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

    # Sequential outward cycle unwrapping anchored near mid-epoch (1990)
    idx_anchor = int(np.argmin(np.abs(t_bjd - T0_REF)))
    E = np.zeros(t_bjd.size, dtype=float)
    E[idx_anchor] = round((t_bjd[idx_anchor] - T0_REF) / P_REF)
    for k in range(idx_anchor + 1, t_bjd.size):
        dt_k = t_bjd[k] - t_bjd[k - 1]
        p_loc = P_REF if k < idx_anchor + 3 else float(
            np.median(np.diff(t_bjd[max(idx_anchor, k - 5) : k]) / np.maximum(np.diff(E[max(idx_anchor, k - 5) : k]), 1.0))
        )
        if not math.isfinite(p_loc) or abs(p_loc - P_REF) > 0.002:
            p_loc = P_REF
        E[k] = E[k - 1] + round(dt_k / p_loc)
    for k in range(idx_anchor - 1, -1, -1):
        dt_k = t_bjd[k] - t_bjd[k + 1]
        if k <= idx_anchor - 4:
            e_win = E[k + 1 : min(t_bjd.size, k + 7)]
            t_win = t_bjd[k + 1 : min(t_bjd.size, k + 7)]
            p_loc = float(np.polyfit(e_win, t_win, 1)[0]) if np.ptp(e_win) > 500 else P_REF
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

    # Overlapping ZTF vs Raw TESS timing agreement check (minutes)
    tess_rows = df[df["source"] == "TESS_raw"]
    ztf_rows = df[df["source"] == "ZTF"]
    ov_diffs_min = []
    for _, zr in ztf_rows.iterrows():
        dt_min_yr = np.abs(tess_rows["year"].to_numpy(float) - float(zr["year"]))
        j_near = int(np.argmin(dt_min_yr))
        if dt_min_yr[j_near] < 0.15:
            ov_diffs_min.append(abs(float(zr["oc_days"]) - float(tess_rows.iloc[j_near]["oc_days"])) * 1440.0)

    # 1. CAst O-C Inference Suite (fixing ALL Round-1 attribute bugs!)
    white_sel = fit_and_select_oc_models(t_bjd, err_d, t0=T0_REF, period=P_REF, clip_isolated_outliers=False)
    r4_gp = compare_deterministic_vs_stochastic_oc(white_sel, t_bjd, oc_d, err_d, P_REF)
    r5_gp = fit_deterministic_plus_gp(
        t_bjd, err_d, t0=T0_REF, period=P_REF, epochs=E, oc_days=oc_d, clip_isolated_outliers=False
    )
    band_off = fit_survey_band_offsets(t_bjd, err_d, df["source"].to_numpy(str), t0=T0_REF, period=P_REF)
    ep_diag = estimate_eddington_plakidis(E, oc_d, err_d, detrend="quadratic", n_bootstrap=300, seed=42)

    # 2. Primary GP-marginalized Quad+GP posterior + Universal Kriging 2027.0 forecast (M1.1)
    qgp = r5_gp.models["quadratic_plus_gp"]
    lgp = r5_gp.models["linear_plus_gp"]
    pwgp = r5_gp.models.get("piecewise_jump_plus_gp")
    dpdt_qgp = float(qgp.derived["dP_dt_s_per_yr"])
    dpdt_qgp_err = float(qgp.derived["dP_dt_err"] * SEC_PER_YR)
    Q_qgp = float(qgp.params["Q_days_per_cycle2"])
    Q_qgp_err = float(qgp.param_errors["Q_days_per_cycle2"])
    frac_rate_qgp = dpdt_qgp / (P_REF * SEC_PER_DAY)
    frac_rate_qgp_err = dpdt_qgp_err / (P_REF * SEC_PER_DAY)
    tau_p_qgp = 1.0 / frac_rate_qgp
    tau_p_qgp_err = tau_p_qgp * (dpdt_qgp_err / dpdt_qgp)

    # Universal Kriging on dense grid + exact E=15,400 (2027.0)
    E_2027 = 15400.0
    t_2027_nom = T0_REF + E_2027 * P_REF
    E_grid = np.linspace(float(E.min()) - 400.0, 15800.0, 320)
    t_grid = T0_REF + E_grid * P_REF
    det_g, det_se_g, uk_g, uk_se_g, qgp_poly_c, _ = _universal_kriging_matern32(
        t_bjd, E, oc_d, err_d, qgp.sigma_red_days, qgp.tau_days, qgp.sigma_jit_days, t_grid, E_grid
    )
    det_27, det_se_27, uk_27, uk_se_27, _, _ = _universal_kriging_matern32(
        t_bjd, E, oc_d, err_d, qgp.sigma_red_days, qgp.tau_days, qgp.sigma_jit_days,
        np.array([t_2027_nom]), np.array([E_2027])
    )
    t2027_uk_bjd = float(t_2027_nom + uk_27[0])
    t2027_uk_err_d = float(uk_se_27[0])
    t2027_det_bjd = float(t_2027_nom + det_27[0])
    t2027_det_err_d = float(det_se_27[0])

    # 3. Full O-C Model & Stochastic-Kernel Comparison Suite (M1.2 & M1.3)
    # Use unconstrained direct marginal-likelihood optimization for RW1/IBM so quadratic fits never clip amp bounds!
    from scipy.optimize import minimize as sp_minimize
    from photometry_app.core.oc_stochastic import _gp_gls_marginal_logl

    e_c = float(np.mean(E))
    sc_e = max(float(np.std(E)), 1.0)
    u_e = (E - e_c) / sc_e
    X_lin_s = np.column_stack([np.ones_like(u_e), u_e])
    X_quad_s = np.column_stack([np.ones_like(u_e), u_e, u_e * u_e])
    span_d = max(float(t_bjd[-1] - t_bjd[0]), 1.0)
    u_t = (t_bjd - float(t_bjd[0])) / span_d
    s2_obs = err_d * err_d
    n_oc = t_bjd.size

    def _aicc_bic(ll: float, n: int, k: int) -> tuple[float, float]:
        aic = -2.0 * ll + 2.0 * k
        aicc = aic + (2.0 * k * (k + 1)) / max(n - k - 1, 1)
        bic = -2.0 * ll + k * math.log(n)
        return aicc, bic

    def _opt_rw_kernel(K_unit: np.ndarray, X_des: np.ndarray) -> tuple[float, float, float, np.ndarray, np.ndarray]:
        bnds = [(-14.0, 2.0), (-14.0, 6.0)]

        def _nll(th: np.ndarray) -> float:
            j2 = math.exp(2.0 * float(th[0]))
            a2 = math.exp(2.0 * float(th[1]))
            K_m = a2 * K_unit + np.diag(s2_obs + j2)
            ll, _, _, _ = _gp_gls_marginal_logl(K_m, X_des, oc_d)
            return -ll

        best_val, best_th = 1e30, np.array([-7.0, 0.0])
        for lj0 in (-9.0, -6.0, -4.0):
            for la0 in (-2.0, 0.5, 2.5):
                rr = sp_minimize(_nll, np.array([lj0, la0]), method="L-BFGS-B", bounds=bnds)
                if math.isfinite(float(rr.fun)) and float(rr.fun) < best_val:
                    best_val, best_th = float(rr.fun), rr.x.copy()
        jit_opt = math.exp(float(best_th[0]))
        amp_opt = math.exp(float(best_th[1]))
        K_fin = (amp_opt ** 2) * K_unit + np.diag(s2_obs + jit_opt ** 2)
        ll_fin, beta_fin, _, cf_fin = _gp_gls_marginal_logl(K_fin, X_des, oc_d)
        cov_b = np.linalg.inv(X_des.T @ cho_solve(cf_fin, X_des) + 1e-14 * np.eye(X_des.shape[1]))
        return ll_fin, jit_opt, amp_opt, beta_fin, cov_b

    kernel_suite: dict[str, Any] = {}
    Ku_rw1 = np.minimum(u_t[:, None], u_t[None, :])
    mn_t = np.minimum(u_t[:, None], u_t[None, :])
    Ku_ibm = (mn_t ** 3) / 3.0 + 0.5 * np.abs(u_t[:, None] - u_t[None, :]) * (mn_t ** 2)

    for kname, Ku in (("rw1_brownian", Ku_rw1), ("rw2_ibm", Ku_ibm)):
        ll_l, _, _, _, _ = _opt_rw_kernel(Ku, X_lin_s)
        ll_q, _, _, beta_q, cov_q = _opt_rw_kernel(Ku, X_quad_s)
        aicc_l, bic_l = _aicc_bic(ll_l, n_oc, 4)  # 2 mean + jit + amp
        aicc_q, bic_q = _aicc_bic(ll_q, n_oc, 5)  # 3 mean + jit + amp
        q_k = float(beta_q[2] / (sc_e ** 2))
        q_k_err = float(math.sqrt(max(cov_q[2, 2], 0.0)) / (sc_e ** 2))
        kernel_suite[kname] = {
            "linear_n_params": 4,
            "linear_logL": round(ll_l, 2),
            "linear_aicc": round(aicc_l, 2),
            "linear_bic": round(bic_l, 2),
            "quad_n_params": 5,
            "quad_logL": round(ll_q, 2),
            "quad_aicc": round(aicc_q, 2),
            "quad_bic": round(bic_q, 2),
            "delta_bic_quad_over_lin": round(bic_l - bic_q, 2),
            "quad_dpdt_s_yr": round((2.0 * q_k / P_REF) * SEC_PER_YR, 4),
            "quad_dpdt_err_s_yr": round((2.0 * q_k_err / P_REF) * SEC_PER_YR, 4),
        }

    # Exact Matern-3/2 linear & quadratic from r5_gp
    kernel_suite["matern32"] = {
        "linear_n_params": int(lgp.n_params),
        "linear_logL": round(float(lgp.log_likelihood), 2),
        "linear_aicc": round(float(lgp.aicc), 2),
        "linear_bic": round(float(lgp.bic), 2),
        "quad_n_params": int(qgp.n_params),
        "quad_logL": round(float(qgp.log_likelihood), 2),
        "quad_aicc": round(float(qgp.aicc), 2),
        "quad_bic": round(float(qgp.bic), 2),
        "delta_bic_quad_over_lin": round(float(lgp.bic - qgp.bic), 2),
        "quad_dpdt_s_yr": round(dpdt_qgp, 4),
        "quad_dpdt_err_s_yr": round(dpdt_qgp_err, 4),
    }

    # Summarize all r5_gp Matern-3/2 models
    r5_models_summary: dict[str, Any] = {}
    for mname, mobj in r5_gp.models.items():
        r5_models_summary[mname] = {
            "n_params": int(mobj.n_params),
            "log_likelihood": round(float(mobj.log_likelihood), 2),
            "aicc": round(float(mobj.aicc), 2),
            "bic": round(float(mobj.bic), 2),
            "delta_bic_vs_lin_gp": round(float(lgp.bic - mobj.bic), 2),
            "sigma_red_s": round(float(mobj.sigma_red_days * SEC_PER_DAY), 1),
            "tau_yr": round(float(mobj.tau_days / DAYS_PER_YR), 2),
            "sigma_jit_s": round(float(mobj.sigma_jit_days * SEC_PER_DAY), 1),
            "params": {k: (round(float(v), 8) if isinstance(v, (int, float)) else v) for k, v in mobj.params.items()},
            "derived": {k: (round(float(v), 6) if isinstance(v, (int, float)) else v) for k, v in mobj.derived.items()},
        }

    # Modern 2014-2025.8 deterministic-mean RMS & post-1978 / post-1985 Quad+GP tests (M1.2!)
    mod_mask = yr >= 2014.0
    rms_mod_qgp_hr = float(np.sqrt(np.mean((oc_d[mod_mask] - qgp.det_mean_days[mod_mask]) ** 2)) * 24.0)
    rms_mod_pwgp_hr = float(np.sqrt(np.mean((oc_d[mod_mask] - pwgp.det_mean_days[mod_mask]) ** 2)) * 24.0) if pwgp else 0.0

    post_glitch_tests: dict[str, Any] = {
        "modern_2014_2025_det_rms_quad_gp_hr": round(rms_mod_qgp_hr, 3),
        "modern_2014_2025_det_rms_piecewise_gp_hr": round(rms_mod_pwgp_hr, 3),
        "modern_rms_improvement_factor": round(rms_mod_pwgp_hr / max(rms_mod_qgp_hr, 1e-6), 2),
    }
    for tag, ycut in (("post_1978", 1978.0), ("post_1985", 1985.0)):
        sel_p = yr >= ycut
        sub_gp = fit_deterministic_plus_gp(
            t_bjd[sel_p], err_d[sel_p], t0=T0_REF, period=P_REF,
            epochs=E[sel_p], oc_days=oc_d[sel_p], clip_isolated_outliers=False
        )
        sq = sub_gp.models["quadratic_plus_gp"]
        sl = sub_gp.models["linear_plus_gp"]
        post_glitch_tests[tag] = {
            "n_pts": int(sel_p.sum()),
            "span_yr": round(float(yr[sel_p].max() - yr[sel_p].min()), 2),
            "dpdt_s_yr": round(float(sq.derived["dP_dt_s_per_yr"]), 4),
            "dpdt_err_s_yr": round(float(sq.derived["dP_dt_err"] * SEC_PER_YR), 4),
            "delta_bic_quad_over_lin_gp": round(float(sl.bic - sq.bic), 2),
        }

    # 4. White-noise weighted quadratic & cubic fits + 500-draw i.i.d. pair bootstrap (comparison only!)
    def _fit_poly(Ea: np.ndarray, ya: np.ndarray, sa: np.ndarray, deg: int) -> tuple[np.ndarray, float, float]:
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
        bic = 2.0 * best_nll + (deg + 2) * math.log(Ea.size)
        return best_c, best_j, bic

    c_lin, j_lin, bic_lin = _fit_poly(E, oc_d, err_d, 1)
    c_quad, j_quad, bic_quad = _fit_poly(E, oc_d, err_d, 2)
    c_cub, j_cub, bic_cub = _fit_poly(E, oc_d, err_d, 3)

    def _c2_to_dpdt(c2: float) -> float:
        return (2.0 * c2 / P_REF) * SEC_PER_YR

    dpdt_mle = _c2_to_dpdt(float(c_quad[2]))
    rng = np.random.default_rng(20261223)
    n_tot = E.size
    dpdt_draws, Q_draws, d2p_draws, t2027_draws = [], [], [], []
    for _ in range(500):
        idx = rng.integers(0, n_tot, size=n_tot)
        cq, _, _ = _fit_poly(E[idx], oc_d[idx], err_d[idx], 2)
        dpdt_draws.append(_c2_to_dpdt(float(cq[2])))
        Q_draws.append(float(cq[2]))
        oc_2027 = float(cq[0] + cq[1] * E_2027 + cq[2] * E_2027 ** 2)
        t2027_draws.append(T0_REF + E_2027 * P_REF + oc_2027)
        cc, _, _ = _fit_poly(E[idx], oc_d[idx], err_d[idx], 3)
        d2p_draws.append(6.0 * float(cc[3]) * ((DAYS_PER_YR / P_REF) ** 2) * SEC_PER_DAY)

    dpdt_boot = pct_summary(np.array(dpdt_draws), 4)
    Q_boot = pct_summary(np.array(Q_draws) * 1e9, 4)
    d2p_boot = pct_summary(np.array(d2p_draws), 5)
    t2027_boot = pct_summary(np.array(t2027_draws), 5)

    # 5. Leave-One-Archive-Out stability (both Quad+GP and white-noise!)
    loao: dict[str, Any] = {}
    for src_drop in ("BAV", "KK16", "Gaia_DR3", "ZTF", "TESS_raw"):
        keep = df["source"].to_numpy(str) != src_drop
        cq, _, _ = _fit_poly(E[keep], oc_d[keep], err_d[keep], 2)
        gp_drop = fit_deterministic_plus_gp(
            t_bjd[keep], err_d[keep], t0=T0_REF, period=P_REF,
            epochs=E[keep], oc_days=oc_d[keep], fit_keplerian=False, fit_piecewise_jump=False, clip_isolated_outliers=False
        )
        qg_d = gp_drop.models["quadratic_plus_gp"]
        loao[f"drop_{src_drop}"] = {
            "n_pts": int(keep.sum()),
            "span_yr": round(float(yr[keep].max() - yr[keep].min()), 2),
            "dpdt_quad_gp_s_yr": round(float(qg_d.derived["dP_dt_s_per_yr"]), 4),
            "dpdt_quad_gp_err_s_yr": round(float(qg_d.derived["dP_dt_err"] * SEC_PER_YR), 4),
            "dpdt_white_s_yr": round(_c2_to_dpdt(float(cq[2])), 4),
        }

    cq_mod, _, _ = _fit_poly(E[mod_mask], oc_d[mod_mask], err_d[mod_mask], 2)
    tess_mask = df["source"].to_numpy(str) == "TESS_raw"
    cq_tess, _, _ = _fit_poly(E[tess_mask], oc_d[tess_mask], err_d[tess_mask], 2)

    # 6. Truly Cycle-Count-Free Five-Era Direct Period Verification (ALL 42 BAVD pts, Rayleigh, true midpoints!) (M4.2, m4)
    bav_df = df[df["source"] == "BAV"]
    era_rows = []
    for lbl, mask_b in (
        ("BAV_1958_1986", bav_df["year"] < 1987.0),
        ("BAV_1987_2011", bav_df["year"] >= 1987.0),
    ):
        sub_b = bav_df[mask_b]
        tb = sub_b["bjd_tdb"].to_numpy(float)
        ray = rayleigh_period_cycle_free(tb, p_min=0.870, p_max=0.880, n_grid=80001, n_boot=500, seed=77 if "1958" in lbl else 88)
        era_rows.append(
            {
                "era": lbl,
                "mid_yr": round(float(bjd_to_yr(0.5 * (float(tb.min()) + float(tb.max())))), 2),
                "mean_yr": round(float(sub_b["year"].mean()), 2),
                "span_str": f"{sub_b['year'].min():.1f}-{sub_b['year'].max():.1f}",
                "n": int(tb.size),
                "P1_d": ray["P1_rayleigh_d"],
                "P1_err_d": ray["P1_err_d"],
                "method": "Rayleigh phase coherence (cycle-free)",
                "rayleigh_R": ray["rayleigh_R"],
                "rayleigh_R_second": ray["rayleigh_R_second_peak"],
                "rayleigh_p_val": ray["rayleigh_p_val"],
            }
        )
    assert era_rows[0]["n"] + era_rows[1]["n"] == 42, "All 42 BAVD points must be included!"

    gd = mod_res["gaia_direct_period"]
    zd = mod_res["ztf_direct_period"]
    td = tess_res["joint_raw_s58_s85"]
    td3 = tess_res["joint_raw_s18_s58_s85"]
    era_rows.extend(
        [
            {"era": "Gaia_DR3_G_2014_2017", "mid_yr": round(gd["mid_yr"], 2), "mean_yr": round(gd["mean_yr"], 2), "span_str": "2014.7-2017.4", "n": gd["n_pts"], "P1_d": gd["P1_d"], "P1_err_d": max(gd["P1_err_d"], 1.5e-6), "method": "9-freq nonlinear fit"},
            {"era": "ZTF_g_2018_2025", "mid_yr": round(zd["mid_yr"], 2), "mean_yr": round(zd["mean_yr"], 2), "span_str": "2018.4-2025.8", "n": zd["n_pts"], "P1_d": zd["P1_d"], "P1_err_d": max(zd["P1_err_d"], 1.0e-6), "method": "9-freq nonlinear fit"},
            {"era": "TESS_raw_S58_S85", "mid_yr": round(td["mid_yr"], 2), "mean_yr": round(td["mean_yr"], 2), "span_str": "2022.8-2024.9", "n": td["n_pts"], "P1_d": td["P1_d"], "P1_err_d": max(td["P1_err_d"], 5.0e-7), "method": "9-freq nonlinear fit"},
        ]
    )

    yr_e = np.array([r["mid_yr"] for r in era_rows], dtype=float)
    p_e = np.array([r["P1_d"] for r in era_rows], dtype=float)
    pe_e = np.array([r["P1_err_d"] for r in era_rows], dtype=float)
    # Compute delta_P vs Era 1 for each row
    for i, r in enumerate(era_rows):
        if i == 0:
            r["delta_P_vs_era1_s"] = 0.0
            r["delta_P_vs_era1_err_s"] = None  # reference row!
        else:
            r["delta_P_vs_era1_s"] = round((r["P1_d"] - era_rows[0]["P1_d"]) * SEC_PER_DAY, 2)
            r["delta_P_vs_era1_err_s"] = round(math.hypot(r["P1_err_d"], era_rows[0]["P1_err_d"]) * SEC_PER_DAY, 2)

    # Weighted linear regression (with 1.5e-6 d = 0.13 s astrophysical jitter floor AND raw-error chi2_red diagnostic)
    w_e_raw = 1.0 / pe_e
    Xe = np.column_stack([np.ones_like(yr_e), yr_e - 2000.0])
    ce_raw = np.linalg.lstsq(Xe * w_e_raw[:, None], p_e * w_e_raw, rcond=None)[0]
    chi2_red_5era_raw = float(np.sum(((p_e - Xe @ ce_raw) * w_e_raw) ** 2)) / max(yr_e.size - 2, 1)

    w_e = 1.0 / np.sqrt(pe_e ** 2 + (1.5e-6) ** 2)
    ce = np.linalg.lstsq(Xe * w_e[:, None], p_e * w_e, rcond=None)[0]
    res_e = (p_e - Xe @ ce) * w_e
    chi2_red_5era = float(np.sum(res_e ** 2)) / max(yr_e.size - 2, 1)
    cov_e = np.linalg.pinv((Xe * w_e[:, None]).T @ (Xe * w_e[:, None])) * max(chi2_red_5era, 1.0)
    dpdt_direct = float(ce[1]) * SEC_PER_DAY
    dpdt_direct_err = math.sqrt(float(cov_e[1, 1])) * SEC_PER_DAY

    # Also compute exact analytic O-C instantaneous period P_OC(yr) = P_REF + c1_qgp + 2*Q_qgp*E(yr)
    # where qgp_poly_c = [c0, c1, c2] in O-C(E) = c0 + c1*E + c2*E^2
    E_2000 = (BJD_J2000 - T0_REF) / P_REF
    P_oc_at_2000 = P_REF + float(qgp_poly_c[1]) + 2.0 * float(qgp_poly_c[2]) * E_2000

    dP_total_s = (era_rows[-1]["P1_d"] - era_rows[0]["P1_d"]) * SEC_PER_DAY
    dP_total_err_s = math.hypot(era_rows[-1]["P1_err_d"], era_rows[0]["P1_err_d"]) * SEC_PER_DAY

    # Check phi(f2) secular quadratic phase sag using primary Quad+GP rate!
    half_span_z = mod_res["ztf_a1_and_phi2_diagnostics"]["half_span_yr"]
    p2_yr = 0.702223 / DAYS_PER_YR
    # Centered quadratic sag removed by a constant-frequency fit over +/- half_span_z:
    # 0.5 * (2pi) * (dP2/dt / P2^2) * (half_span)^2 = pi * (dP/P) * (half_span^2 / P2)
    phi2_secular_sag_centered = math.pi * frac_rate_qgp * (half_span_z ** 2) / p2_yr
    phi2_secular_sag_2x_rate = 2.0 * phi2_secular_sag_centered  # even at 2x secular rate (~+0.62 s/yr)
    mod_res["ztf_a1_and_phi2_diagnostics"]["secular_dP2_sag_centered_rad"] = round(phi2_secular_sag_centered, 3)
    mod_res["ztf_a1_and_phi2_diagnostics"]["secular_dP2_sag_2x_rate_rad"] = round(phi2_secular_sag_2x_rate, 3)

    return {
        "n_timings": int(n_tot),
        "archive_counts": df["source"].value_counts().to_dict(),
        "baseline_yr": round(float(yr.max() - yr.min()), 2),
        "span_cycles": int(E.max() - E.min()),
        "overlap_ztf_tess_min_range": [round(min(ov_diffs_min), 2), round(max(ov_diffs_min), 2)] if ov_diffs_min else [],
        # PRIMARY GP-MARGINALIZED SECULAR RESULT (M1.1)
        "primary_quad_gp": {
            "dpdt_s_yr": round(dpdt_qgp, 4),
            "dpdt_err_s_yr": round(dpdt_qgp_err, 4),
            "snr_sigma": round(dpdt_qgp / dpdt_qgp_err, 1),
            "Q_1e9_d_cyc2": round(Q_qgp * 1e9, 4),
            "Q_err_1e9_d_cyc2": round(Q_qgp_err * 1e9, 4),
            "fractional_rate_yr": float(f"{frac_rate_qgp:.3e}"),
            "fractional_rate_err_yr": float(f"{frac_rate_qgp_err:.3e}"),
            "log10_dp_over_p_yr": round(math.log10(frac_rate_qgp), 3),
            "log10_dp_over_p_err": round(frac_rate_qgp_err / (frac_rate_qgp * math.log(10.0)), 3),
            "log10_dp1_dt_s_yr": round(math.log10(dpdt_qgp), 3),
            "log10_dp1_dt_err": round(dpdt_qgp_err / (dpdt_qgp * math.log(10.0)), 3),
            "tau_P_yr": round(tau_p_qgp, 0),
            "tau_P_err_yr": round(tau_p_qgp_err, 0),
            "sigma_red_s": round(float(qgp.sigma_red_days * SEC_PER_DAY), 1),
            "tau_gp_yr": round(float(qgp.tau_days / DAYS_PER_YR), 2),
            "sigma_jit_s": round(float(qgp.sigma_jit_days * SEC_PER_DAY), 1),
            "delta_bic_over_lin_gp": round(float(lgp.bic - qgp.bic), 2),
            "delta_bic_over_lin_ibm": round(float(kernel_suite["rw2_ibm"]["linear_bic"] - qgp.bic), 2),
            "delta_bic_over_lin_rw1": round(float(kernel_suite["rw1_brownian"]["linear_bic"] - qgp.bic), 2),
            "poly_coeffs_raw_E": [float(x) for x in qgp_poly_c],
            "t_2027_uk_bjd": round(t2027_uk_bjd, 5),
            "t_2027_uk_err_d": round(t2027_uk_err_d, 5),
            "t_2027_uk_err_min": round(t2027_uk_err_d * 1440.0, 1),
            "t_2027_uk_tdb_str": bjd_to_tdb_str(t2027_uk_bjd),
            "t_2027_det_bjd": round(t2027_det_bjd, 5),
            "t_2027_det_err_d": round(t2027_det_err_d, 5),
            "t_2027_det_err_min": round(t2027_det_err_d * 1440.0, 1),
        },
        "uk_curve_grid": {
            "year": [round(float(bjd_to_yr(x)), 3) for x in t_grid],
            "det_mean_hr": [round(float(x * 24.0), 4) for x in det_g],
            "det_se_hr": [round(float(x * 24.0), 4) for x in det_se_g],
            "uk_mean_hr": [round(float(x * 24.0), 4) for x in uk_g],
            "uk_se_hr": [round(float(x * 24.0), 4) for x in uk_se_g],
        },
        "r5_matern32_models": r5_models_summary,
        "stochastic_kernel_suite": kernel_suite,
        "post_glitch_tests": post_glitch_tests,
        # Secondary white-noise comparison (clearly distinguished!)
        "white_noise_comparison": {
            "bic_quad_vs_lin": round(bic_lin - bic_quad, 2),
            "bic_cub_vs_quad": round(bic_quad - bic_cub, 2),
            "quad_jitter_s": round(j_quad * SEC_PER_DAY, 1),
            "quad_mle_dpdt_s_yr": round(dpdt_mle, 4),
            "quad_mle_Q_d_cyc2": float(c_quad[2]),
            "iid_pair_bootstrap_500": {
                "dpdt_s_yr": dpdt_boot,
                "Q_1e9_d_cyc2": Q_boot,
                "d2p_dt2_s_yr2": d2p_boot,
                "t_2027_bjd": t2027_boot,
                "t_2027_tdb": bjd_to_tdb_str(t2027_boot["median"]),
            },
            "quad_coeffs": c_quad.tolist(),
            "cub_coeffs": c_cub.tolist(),
        },
        # Fixed CAst pipeline diagnostic attributes (M1.4!)
        "round4_gp_audit": {
            "verdict": getattr(r4_gp, "verdict", None),
            "best_stochastic_name": getattr(r4_gp, "best_stochastic_name", None),
            "delta_bic_vs_stochastic": round(float(getattr(r4_gp, "delta_bic_vs_stochastic", 0.0) or 0.0), 2),
        },
        "round5_det_plus_gp": {
            "verdict": getattr(r5_gp, "verdict", None),
            "best_model": getattr(r5_gp, "best_model_name", None),
            "delta_bic_over_gp": round(float(getattr(r5_gp, "delta_bic_det_given_gp", 0.0) or 0.0), 2),
            "sigma_red_s": round(float(qgp.sigma_red_days * SEC_PER_DAY), 1),
            "tau_yr": round(float(qgp.tau_days / DAYS_PER_YR), 2),
            "sigma_jit_s": round(float(qgp.sigma_jit_days * SEC_PER_DAY), 1),
        },
        "survey_band_offset_check": {
            "verdict": getattr(band_off, "verdict", None),
            "is_survey_step_artifact": bool(getattr(band_off, "is_survey_step_artifact", False)),
            "delta_bic_offsets_over_linear": round(float(getattr(band_off, "delta_bic_offsets_over_linear", 0.0) or 0.0), 2),
            "delta_bic_physical_after_offsets": round(float(getattr(band_off, "delta_bic_physical_after_offsets", 0.0) or 0.0), 2),
        },
        "eddington_plakidis_quad_projected": {
            "epsilon_s": round(float(getattr(ep_diag, "epsilon_s", 0.0) or 0.0), 1),
            "epsilon_err_s": round(float(getattr(ep_diag, "epsilon_err_s", 0.0) or 0.0), 1),
            "p_value_rw": round(float(getattr(ep_diag, "p_value_rw", 1.0) or 1.0), 4),
            "rw_detected": bool(getattr(ep_diag, "rw_detected", False)),
        },
        "leave_one_archive_out": loao,
        "modern_2014_2025_only_white_dpdt_s_yr": round(_c2_to_dpdt(float(cq_mod[2])), 4),
        "tess_only_2019_2024_white_dpdt_s_yr": round(_c2_to_dpdt(float(cq_tess[2])), 4),
        "cycle_free_5era": {
            "eras": era_rows,
            "raw_tess_3sec_P1_d": td3["P1_d"],
            "intercept_P_at_2000_d": round(float(ce[0]), 7),
            "oc_P_at_2000_d": round(float(P_oc_at_2000), 7),
            "dpdt_direct_s_yr": round(dpdt_direct, 4),
            "dpdt_direct_err_s_yr": round(dpdt_direct_err, 4),
            "chi2_red_with_floor": round(chi2_red_5era, 2),
            "chi2_red_raw_errors": round(chi2_red_5era_raw, 2),
            "snr_sigma": round(dpdt_direct / max(dpdt_direct_err, 1e-6), 2),
            "delta_P_era1_to_era5_s": round(dP_total_s, 2),
            "delta_P_err_s": round(dP_total_err_s, 2),
            "agreement_with_quad_gp_sigma": round(abs(dpdt_direct - dpdt_qgp) / math.hypot(dpdt_direct_err, dpdt_qgp_err), 2),
        },
    }


def analyze_gaia_astrometry_and_evolution(oc_res: dict[str, Any]) -> dict[str, Any]:
    """Gaia DR3 1O PW/PWZ with exact L21 zero-point, RUWE inflation, and exact published evolutionary tracks."""
    g = json.loads((RAW_DIR / "gaia_dr3_source_full.json").read_text(encoding="utf-8"))[0]
    l21_meta = json.loads((RAW_DIR / "gaia_dr3_astrometry_l21.json").read_text(encoding="utf-8"))

    plx = float(g["parallax"])
    plx_err_formal = float(g["parallax_error"])
    ruwe = float(g["ruwe"])
    # RUWE = 1.490 (>1.4) parallax uncertainty inflation factor ~1.4x (El-Badry+2021; Maiz Apellaniz 2022)
    ruwe_inflate = 1.40
    plx_err_ruwe = plx_err_formal * ruwe_inflate

    # Exact source-specific Lindegren et al. (2021) 5-parameter parallax zero-point Z5(G, nu_eff, beta)
    z5_mas = lindegren2021_z5_mas(
        float(l21_meta["phot_g_mean_mag"]),
        float(l21_meta["nu_eff_used_in_astrometry"]),
        float(l21_meta["ecl_lat_deg"]),
    )
    plx_l21 = plx - z5_mas  # Z5 < 0 => plx_l21 > plx
    # Also check Ripepi+2022/Riess+2021 additional bright-Cepheid global offset (-14 uas)
    plx_l21_r22 = plx_l21 + 0.014

    def _dist_mu(p_val: float, p_err: float) -> dict[str, float]:
        d = 1000.0 / p_val
        d_lo = 1000.0 / (p_val + p_err)
        d_hi = 1000.0 / (p_val - p_err)
        mu = 5.0 * math.log10(d / 10.0)
        mu_e = (5.0 / math.log(10.0)) * (p_err / p_val)
        return {
            "d_pc": round(d, 1),
            "d_err_plus_pc": round(d_hi - d, 1),
            "d_err_minus_pc": round(d - d_lo, 1),
            "mu_mag": round(mu, 3),
            "mu_err_mag": round(mu_e, 3),
        }

    ast_raw = _dist_mu(plx, plx_err_formal)
    ast_raw_ruwe = _dist_mu(plx, plx_err_ruwe)
    ast_l21 = _dist_mu(plx_l21, plx_err_formal)
    ast_l21_ruwe = _dist_mu(plx_l21, plx_err_ruwe)
    ast_l21_r22 = _dist_mu(plx_l21_r22, plx_err_ruwe)

    G_mag = float(g["int_average_g"]) if g.get("int_average_g") else float(g["phot_g_mean_mag"])
    BP_mag = float(g["int_average_bp"]) if g.get("int_average_bp") else float(g["phot_bp_mean_mag"])
    RP_mag = float(g["int_average_rp"]) if g.get("int_average_rp") else float(g["phot_rp_mean_mag"])
    bp_rp = BP_mag - RP_mag

    # 1. Reddening-free Gaia Wesenheit magnitude W_G = G - 1.90*(BP - RP)
    W_G_app = G_mag - 1.90 * bp_rp
    M_WG_raw = W_G_app - ast_raw["mu_mag"]
    M_WG_l21 = W_G_app - ast_l21["mu_mag"]
    M_WG_l21_r22 = W_G_app - ast_l21_r22["mu_mag"]

    P1 = 0.87458
    logP1 = math.log10(P1)
    # Feast & Catchpole (1997) 1O fundamentalization used by Ripepi et al. (2022, A&A, 659, A167)
    p1_over_pF_fc97 = 0.716 - 0.027 * logP1
    P_F_fc97 = P1 / p1_over_pF_fc97
    logP_F_fc97 = math.log10(P_F_fc97)
    # Canonical 0.706 ratio for comparison
    P_F_0706 = P1 / 0.706
    logP_F_0706 = math.log10(P_F_0706)

    feh = -0.48
    feh_err = 0.10
    # Exact published Period-Wesenheit(-Metallicity) calibrations:
    # (a) Ripepi et al. (2022, A&A, 659, A167) Table 2 Case 8 (F+1O ABL PWZ, best solution):
    #     M_WG = (-5.988 +/- 0.018) - (3.176 +/- 0.044)*(log10 P_F - 1.0) - (0.520 +/- 0.090)*[Fe/H]
    M_WG_R22_solar = -5.988 - 3.176 * (logP_F_fc97 - 1.0)
    M_WG_R22_pwz = M_WG_R22_solar - 0.520 * feh
    M_WG_R22_pwz_err = math.sqrt(0.018 ** 2 + (0.044 * (logP_F_fc97 - 1.0)) ** 2 + (0.090 * feh) ** 2 + (0.520 * feh_err) ** 2)
    # (b) Ripepi et al. (2022) Table 2 Case 4 (F+1O PhotPar PWZ):
    M_WG_R22_photpar = -5.965 - 3.161 * (logP_F_fc97 - 1.0) - 0.598 * feh
    # (c) Ripepi et al. (2023, A&A, 674, A17) Table 3 All-Sky Galactic 1O PW (no [Fe/H] term):
    #     M_WG = (-3.224 +/- 0.028) + (-3.588 +/- 0.065)*log10(P_1O)
    M_WG_R23_mw1o = -3.224 - 3.588 * logP1
    M_WG_R23_mw1o_err = math.sqrt(0.028 ** 2 + (0.065 * logP1) ** 2)
    # (d) Ripepi et al. (2023) Table 2 LMC 1O PW ([Fe/H]_LMC = -0.41, mu_LMC = 18.49 mag):
    M_WG_R23_lmc1o = (15.521 - 18.490) - 3.476 * logP1

    # 2. Spectroscopic dereddening using Martin+2024 Teff = 6157 +/- 87 K and Mucciarelli+2021 Table 1 giant relation
    teff = 6157.0
    teff_err = 87.0
    bprp0 = mucciarelli2021_bprp0_giant(teff, feh)
    bprp0_hi = mucciarelli2021_bprp0_giant(teff - teff_err, feh)
    bprp0_lo = mucciarelli2021_bprp0_giant(teff + teff_err, feh)
    bprp0_err = math.hypot(0.5 * abs(bprp0_hi - bprp0_lo), 0.020)  # incl. 83 K relation dispersion
    E_bprp = bp_rp - bprp0
    A_G = 1.90 * E_bprp
    A_G_err = 1.90 * bprp0_err
    E_BV = E_bprp / 1.45

    # Compute M_G0, log L, R, M (from Anderson+2016 Z=0.006 1st-crossing 1O grid), log g, Q1 for BOTH L21 and Raw!
    # Exact Anderson+2016 Table A.5 (Z=0.006, 1O, 1st crossing, midpoint log L vs M):
    #   omega=0.0: M=3.0 -> logL=2.222, M=4.0 -> logL=2.639, M=5.0 -> logL=2.963
    #   omega=0.5: M=3.0 -> logL=2.359, M=4.0 -> logL=2.773, M=5.0 -> logL=3.094
    # First-crossing Z=0.006 M-L relation (average of omega=0.0 and omega=0.5):
    #   M=3.0 -> 2.290, M=4.0 -> 2.706, M=5.0 -> 3.028
    def _phys_from_mu(mu_val: float, mu_err_v: float) -> dict[str, float]:
        M_G0 = G_mag - A_G - mu_val
        M_G0_err = math.hypot(mu_err_v, A_G_err)
        # BC_G ~ +0.02 mag at 6157 K, [Fe/H]=-0.48 (Creevey+2023 / Casagrande+2018; M_bol_sun = 4.74)
        M_bol = M_G0 + 0.02
        logL = (4.74 - M_bol) / 2.5
        logL_err = M_G0_err / 2.5
        R = math.sqrt(10.0 ** logL) * ((5772.0 / teff) ** 2)
        R_err = R * math.sqrt((0.5 * math.log(10.0) * logL_err) ** 2 + (2.0 * teff_err / teff) ** 2)
        # Interpolate first-crossing mass from Anderson+2016 Z=0.006 1O Table A.5 (omega=0.0 and omega=0.5 brackets)
        m_a16_w0 = float(np.interp(logL, [1.958, 2.222, 2.639, 2.963], [2.5, 3.0, 4.0, 5.0]))
        m_a16_w5 = float(np.interp(logL, [2.089, 2.359, 2.773, 3.094], [2.5, 3.0, 4.0, 5.0]))
        m_mid = 0.5 * (m_a16_w0 + m_a16_w5)
        m_err = math.hypot(0.5 * abs(m_a16_w0 - m_a16_w5), (logL_err / 0.415) * 1.0)
        logg = 4.438 + math.log10(m_mid) - 2.0 * math.log10(R)
        logg_err = math.hypot(m_err / (m_mid * math.log(10.0)), 2.0 * R_err / (R * math.log(10.0)))
        Q1 = P1 * math.sqrt(m_mid / (R ** 3))
        return {
            "M_G0_mag": round(M_G0, 3),
            "M_G0_err_mag": round(M_G0_err, 3),
            "log10_L_Lsun": round(logL, 3),
            "log10_L_err": round(logL_err, 3),
            "R_Rsun": round(R, 1),
            "R_err_Rsun": round(R_err, 1),
            "M_first_cross_w0_Msun": round(m_a16_w0, 2),
            "M_first_cross_w05_Msun": round(m_a16_w5, 2),
            "M_est_Msun": round(m_mid, 2),
            "M_err_Msun": round(m_err, 2),
            "logg_cgs": round(logg, 2),
            "logg_err_cgs": round(logg_err, 2),
            "Q1_pulsation_d": round(Q1, 4),
        }

    phys_l21 = _phys_from_mu(ast_l21["mu_mag"], ast_l21_ruwe["mu_err_mag"])
    phys_raw = _phys_from_mu(ast_raw["mu_mag"], ast_raw_ruwe["mu_err_mag"])

    # Galactocentric coordinates (using exact L21 distance & noting raw)
    l_rad = math.radians(float(l21_meta["l_deg"]))
    b_rad = math.radians(float(l21_meta["b_deg"]))
    def _rgc(d_pc: float) -> tuple[float, float]:
        dk = d_pc / 1000.0
        x = 8.178 - dk * math.cos(b_rad) * math.cos(l_rad)
        y = dk * math.cos(b_rad) * math.sin(l_rad)
        z = dk * math.sin(b_rad)
        return round(math.hypot(x, y), 2), round(z, 3)

    R_gc_l21, z_gc_l21 = _rgc(ast_l21["d_pc"])
    R_gc_raw, z_gc_raw = _rgc(ast_raw["d_pc"])

    # 3. Exact Published Evolutionary Crossing Tracks (Anderson+2016 Tables A.1, A.2, A.4, A.5, A.6 & Fadeyev 2014 Eq. 6) (M3.1!)
    # Format: (Z, mode, xing, omega, M_ini, P_enter_d, P_exit_d, log_dt_yr, logTeff_in, logTeff_out, logL_in, logL_out)
    anderson_raw_models = [
        # Table A.5: 1O, Z = 0.006 (outer-disk / LMC metallicity matching V470 Cas [Fe/H] = -0.48!)
        (0.006, "1O", 1, 0.0, 2.5, 0.238, 0.324, 5.871, 3.868, 3.812, 1.983, 1.933),
        (0.006, "1O", 1, 0.0, 3.0, 0.385, 0.509, 5.354, 3.852, 3.801, 2.248, 2.196),
        (0.006, "1O", 1, 0.0, 4.0, 0.772, 1.064, 4.763, 3.837, 3.780, 2.667, 2.610),
        (0.006, "1O", 1, 0.0, 5.0, 1.344, 2.008, 4.386, 3.824, 3.758, 2.992, 2.933),
        (0.006, "1O", 1, 0.0, 7.0, 3.383, 5.029, 3.722, 3.799, 3.739, 3.494, 3.450),
        (0.006, "1O", 3, 0.0, 7.0, 6.395, 11.13, 5.222, 3.785, 3.711, 3.764, 3.743),
        (0.006, "1O", 1, 0.5, 2.5, 0.310, 0.442, 5.886, 3.859, 3.801, 2.108, 2.069),
        (0.006, "1O", 1, 0.5, 3.0, 0.496, 0.707, 5.418, 3.848, 3.789, 2.382, 2.335),
        (0.006, "1O", 1, 0.5, 4.0, 0.952, 1.459, 4.850, 3.840, 3.770, 2.802, 2.744),
        (0.006, "1O", 1, 0.5, 5.0, 1.728, 2.756, 4.409, 3.821, 3.749, 3.122, 3.065),
        (0.006, "1O", 1, 0.5, 7.0, 4.625, 7.277, 3.742, 3.788, 3.720, 3.614, 3.566),
        (0.006, "1O", 3, 0.5, 7.0, 9.281, 15.34, 4.577, 3.775, 3.708, 3.914, 3.897),
        (0.006, "1O", 1, 0.9, 3.0, 0.470, 0.664, 5.467, 3.846, 3.787, 2.360, 2.303),
        (0.006, "1O", 1, 0.9, 4.0, 0.886, 1.217, 4.764, 3.832, 3.777, 2.738, 2.679),
        (0.006, "1O", 1, 0.9, 5.0, 1.463, 2.181, 4.399, 3.821, 3.754, 3.033, 2.967),
        (0.006, "1O", 3, 0.9, 5.0, 3.746, 6.794, 5.659, 3.798, 3.721, 3.431, 3.418),
        # Table A.2: F, Z = 0.006
        (0.006, "F", 1, 0.0, 3.0, 0.565, 0.694, 5.172, 3.833, 3.797, 2.230, 2.192),
        (0.006, "F", 1, 0.0, 4.0, 1.156, 1.488, 4.616, 3.819, 3.777, 2.650, 2.605),
        (0.006, "F", 1, 0.0, 5.0, 2.109, 2.889, 4.242, 3.803, 3.753, 2.973, 2.928),
        (0.006, "F", 1, 0.0, 7.0, 5.282, 7.860, 3.699, 3.784, 3.725, 3.483, 3.436),
        (0.006, "F", 3, 0.0, 7.0, 10.30, 17.08, 5.030, 3.770, 3.707, 3.761, 3.742),
        (0.006, "F", 1, 0.5, 3.0, 0.763, 0.991, 5.230, 3.826, 3.785, 2.366, 2.331),
        (0.006, "F", 1, 0.5, 4.0, 1.586, 2.205, 4.674, 3.809, 3.758, 2.778, 2.732),
        (0.006, "F", 1, 0.5, 5.0, 2.853, 4.048, 4.238, 3.795, 3.743, 3.102, 3.059),
        (0.006, "F", 1, 0.5, 7.0, 7.140, 10.97, 3.683, 3.775, 3.715, 3.606, 3.560),
        (0.006, "F", 3, 0.5, 7.0, 14.38, 28.28, 4.605, 3.766, 3.686, 3.912, 3.889),
        (0.006, "F", 3, 0.9, 5.0, 5.695, 10.41, 5.503, 3.789, 3.715, 3.433, 3.416),
        # Table A.1: F, Z = 0.014 (Solar metallicity benchmark for 1st & 3rd crossings)
        (0.014, "F", 1, 0.0, 4.0, 0.964, 1.185, 4.754, 3.819, 3.781, 2.542, 2.495),
        (0.014, "F", 1, 0.0, 5.0, 1.725, 2.244, 4.356, 3.804, 3.758, 2.863, 2.812),
        (0.014, "F", 3, 0.0, 5.0, 3.269, 4.814, 5.859, 3.790, 3.736, 3.136, 3.109),
        (0.014, "F", 3, 0.0, 7.0, 8.686, 13.87, 4.598, 3.769, 3.704, 3.660, 3.627),
        (0.014, "F", 1, 0.5, 4.0, 1.364, 1.841, 4.854, 3.811, 3.761, 2.696, 2.646),
        (0.014, "F", 1, 0.5, 5.0, 2.478, 3.462, 4.401, 3.796, 3.743, 3.023, 2.973),
        (0.014, "F", 3, 0.5, 5.0, 4.064, 7.324, 6.409, 3.788, 3.720, 3.242, 3.253),
        (0.014, "F", 3, 0.5, 7.0, 12.72, 27.76, 4.900, 3.756, 3.658, 3.803, 3.757),
        # Table A.6: 1O, Z = 0.002 (low-mass 3.0 & 4.0 Msun 3rd crossings directly at P_1O ~ 1-3 d!)
        (0.002, "1O", 1, 0.0, 3.0, 0.467, 0.674, 5.202, 3.853, 3.791, 2.363, 2.312),
        (0.002, "1O", 3, 0.0, 3.0, 0.906, 1.537, 6.447, 3.841, 3.770, 2.686, 2.674),
        (0.002, "1O", 1, 0.0, 4.0, 0.894, 1.414, 4.707, 3.846, 3.772, 2.789, 2.733),
        (0.002, "1O", 3, 0.0, 4.0, 1.941, 3.192, 5.253, 3.820, 3.753, 3.105, 3.081),
        (0.002, "1O", 3, 0.0, 5.0, 3.428, 5.391, 4.495, 3.805, 3.742, 3.415, 3.386),
        (0.002, "1O", 3, 0.5, 4.0, 2.915, 5.104, 5.602, 3.812, 3.744, 3.289, 3.288),
        (0.002, "1O", 3, 0.5, 5.0, 6.372, 8.725, 4.608, 3.778, 3.737, 3.625, 3.619),
    ]
    anderson_tracks: list[dict[str, Any]] = []
    for Zv, mode_m, xing, om, m_ini, p_in, p_out, log_dt, lt_in, lt_out, ll_in, ll_out in anderson_raw_models:
        dt_yr = 10.0 ** log_dt
        p_mid = math.sqrt(p_in * p_out)
        dp_dt_s_yr = ((p_out - p_in) * SEC_PER_DAY) / dt_yr
        dp_over_p_yr = math.log(p_out / p_in) / dt_yr  # exact mean fractional rate d(ln P)/dt
        pF_mid = p_mid if mode_m == "F" else p_mid / (0.716 - 0.027 * math.log10(p_mid))
        anderson_tracks.append(
            {
                "Z": Zv, "mode": mode_m, "crossing": xing, "omega_ini": om, "M_ini": m_ini,
                "P_mid_d": round(p_mid, 4),
                "log10_P_F": round(math.log10(pF_mid), 4),
                "dp_dt_s_yr": round(dp_dt_s_yr, 5),
                "log10_dp_over_p_yr": round(math.log10(dp_over_p_yr), 4),
                "logTeff_in": lt_in, "logTeff_out": lt_out, "logL_in": ll_in, "logL_out": ll_out,
            }
        )

    # Fadeyev (2014, Astronomy Letters, 40, 301-307) Eq. (6):
    #   log10 |dPi/dt| (dimensionless) = -7.57 + 2.15 log10 Pi (1st, width 0.6)
    #                                    -9.92 + 2.79 log10 Pi (3rd, width 0.4)
    # Convert dimensionless dPi/dt to fractional rate dP/P [yr^-1]:
    #   (dP/P) [yr^-1] = (dPi/dt) * DAYS_PER_YR / Pi  => log10(dP/P) = log10(dPi/dt) + log10(365.25) - log10(Pi)
    log_days_yr = math.log10(DAYS_PER_YR)
    fad_1st_log_dpp = -7.57 + log_days_yr + (2.15 - 1.0) * logP_F_fc97
    fad_3rd_log_dpp = -9.92 + log_days_yr + (2.79 - 1.0) * logP_F_fc97
    # Mode-scaled fundamentalized rate for V470 Cas
    qgp_info = oc_res["primary_quad_gp"]
    dpdt_1o = qgp_info["dpdt_s_yr"]
    dpdt_1o_err = qgp_info["dpdt_err_s_yr"]
    dpdt_F_fc97 = dpdt_1o / p1_over_pF_fc97
    dpdt_F_fc97_err = dpdt_1o_err / p1_over_pF_fc97
    dpdt_F_0706 = dpdt_1o / 0.706
    dpdt_F_0706_err = dpdt_1o_err / 0.706
    obs_log_dpp = qgp_info["log10_dp_over_p_yr"]
    obs_log_dpp_err = qgp_info["log10_dp_over_p_err"]

    # Compare against Anderson+2016 Z=0.006 1O 1st crossing interpolated at P1=0.8746 d
    # omega=0.0: M=3.0 (P_mid=0.443, dP/P=1.24e-6) -> M=4.0 (P_mid=0.906, dP/P=5.53e-6) => at 0.875 d: dP/P ~ 5.1e-6 (dP1/dt ~ +0.39 s/yr)
    # omega=0.5: M=3.0 (P_mid=0.592, dP/P=1.35e-6) -> M=4.0 (P_mid=1.179, dP/P=6.03e-6) => at 0.875 d: dP/P ~ 3.2e-6 (dP1/dt ~ +0.24 s/yr)
    # omega=0.9: M=3.0 (P_mid=0.559, dP/P=1.18e-6) -> M=4.0 (P_mid=1.038, dP/P=5.46e-6) => at 0.875 d: dP/P ~ 3.8e-6 (dP1/dt ~ +0.29 s/yr)
    # Exact 3rd-crossing benchmarks at similar short periods:
    #   Fadeyev (2014) Eq. 6 extrapolated to P_F = 1.22 d: log10(dP/P) = -7.20 (+/- 0.20) -> 66x slower!
    #   Anderson+2016 Z=0.002 M=3.0 Msun 1O 3rd crossing (P_1O = 0.91-1.54 d): dP1/dt = +0.0195 s/yr, log10(dP/P) = -6.72 -> 22x slower!
    #   Upper envelope of 3rd-crossing Cepheids at log P_F ~ 0.09 (Turner+2006 / Anderson+2016): log10(dP/P) ~ -6.7 to -6.3 -> ~8-22x slower!
    ratio_vs_a16_z002_3rd = round((10.0 ** obs_log_dpp) / (math.log(1.537 / 0.906) / (10.0 ** 6.447)), 1)
    ratio_vs_fadeyev_3rd = round(10.0 ** (obs_log_dpp - fad_3rd_log_dpp), 1)

    # 4. Exact Anderson+2016 Z=0.006 instability-strip edges mapped to Gaia (BP-RP)_0 vs M_G0 via Mucciarelli+2021!
    is_edges_z006 = []
    for Zv, mode_m, xing, om, m_ini, _, _, _, lt_in, lt_out, ll_in, ll_out in anderson_raw_models:
        if Zv == 0.006 and mode_m == "F" and xing == 1 and om == 0.5 and m_ini in (3.0, 4.0, 5.0, 7.0):
            c_blue = mucciarelli2021_bprp0_giant(10.0 ** lt_in, feh)
            c_red = mucciarelli2021_bprp0_giant(10.0 ** lt_out, feh)
            mg_blue = 4.74 - 2.5 * ll_in - 0.02
            mg_red = 4.74 - 2.5 * ll_out - 0.02
            is_edges_z006.append(
                {
                    "M_ini": m_ini,
                    "blue_bprp0": round(c_blue, 3), "blue_MG0": round(mg_blue, 3),
                    "red_bprp0": round(c_red, 3), "red_MG0": round(mg_red, 3),
                }
            )

    return {
        "gaia_source_id": int(g["source_id"]),
        "parallax_mas": round(plx, 5),
        "parallax_err_formal_mas": round(plx_err_formal, 5),
        "parallax_err_ruwe_inflated_mas": round(plx_err_ruwe, 5),
        "ruwe_inflation_factor": ruwe_inflate,
        "parallax_snr_formal": round(plx / plx_err_formal, 2),
        "parallax_snr_ruwe": round(plx / plx_err_ruwe, 2),
        "lindegren2021_z5_mas": round(z5_mas, 5),
        "lindegren2021_z5_uas": round(z5_mas * 1000.0, 2),
        "parallax_l21_mas": round(plx_l21, 5),
        "nu_eff_used_in_astrometry": round(float(l21_meta["nu_eff_used_in_astrometry"]), 5),
        "ecl_lat_deg": round(float(l21_meta["ecl_lat_deg"]), 3),
        "astrometry_raw": ast_raw,
        "astrometry_raw_ruwe": ast_raw_ruwe,
        "astrometry_l21": ast_l21,
        "astrometry_l21_ruwe": ast_l21_ruwe,
        "astrometry_l21_plus_r22_14uas": ast_l21_r22,
        "R_GC_l21_kpc": R_gc_l21,
        "z_GC_l21_kpc": z_gc_l21,
        "R_GC_raw_kpc": R_gc_raw,
        "z_GC_raw_kpc": z_gc_raw,
        "int_average_G": round(G_mag, 4),
        "int_average_BP_RP": round(bp_rp, 4),
        "W_G_apparent": round(W_G_app, 3),
        "M_WG_obs_raw": round(M_WG_raw, 3),
        "M_WG_obs_l21": round(M_WG_l21, 3),
        "M_WG_obs_l21_r22": round(M_WG_l21_r22, 3),
        "pw_pwz_predictions": {
            "P_F_feast_catchpole97_d": round(P_F_fc97, 4),
            "log10_P_F_fc97": round(logP_F_fc97, 4),
            "Ripepi22_F1O_PWZ_FeH_m048": round(M_WG_R22_pwz, 3),
            "Ripepi22_F1O_PWZ_err": round(M_WG_R22_pwz_err, 3),
            "Ripepi22_F1O_PWZ_solar": round(M_WG_R22_solar, 3),
            "Ripepi22_F1O_PWZ_PhotPar_FeH_m048": round(M_WG_R22_photpar, 3),
            "Ripepi23_AllSky_1O_PW_noZ": round(M_WG_R23_mw1o, 3),
            "Ripepi23_AllSky_1O_PW_err": round(M_WG_R23_mw1o_err, 3),
            "Ripepi23_LMC_1O_PW_FeH_m041": round(M_WG_R23_lmc1o, 3),
            "offset_l21_vs_R22_PWZ_mag": round(M_WG_l21 - M_WG_R22_pwz, 3),
            "offset_l21_vs_R22_PWZ_sigma_ruwe": round(abs(M_WG_l21 - M_WG_R22_pwz) / math.hypot(ast_l21_ruwe["mu_err_mag"], M_WG_R22_pwz_err), 2),
            "offset_raw_vs_R22_PWZ_mag": round(M_WG_raw - M_WG_R22_pwz, 3),
            "offset_l21_vs_R23_LMC1O_mag": round(M_WG_l21 - M_WG_R23_lmc1o, 3),
            "offset_l21_vs_R23_MW1O_noZ_mag": round(M_WG_l21 - M_WG_R23_mw1o, 3),
        },
        "dereddening_mucciarelli21": {
            "BP_RP_0_spec": round(bprp0, 3),
            "BP_RP_0_err": round(bprp0_err, 3),
            "E_BP_RP_spec": round(E_bprp, 3),
            "A_G_spec": round(A_G, 3),
            "A_G_err": round(A_G_err, 3),
            "E_BV_spec": round(E_BV, 3),
        },
        "physical_params_l21": phys_l21,
        "physical_params_raw": phys_raw,
        "gspphot_bug": {
            "teff_K": round(float(g["teff_gspphot"]), 1),
            "ag_mag": round(float(g["ag_gspphot"]), 3),
            "ebpminrp_mag": round(float(g["ebpminrp_gspphot"]), 3),
            "distance_pc": round(float(g["distance_gspphot"]), 1),
        },
        "binarity_diagnostics": {
            "ruwe": round(ruwe, 4),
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
            "P_F_fc97_d": round(P_F_fc97, 4),
            "log10_P_F_fc97": round(logP_F_fc97, 4),
            "P_F_0706_d": round(P_F_0706, 4),
            "log10_P_F_0706": round(logP_F_0706, 4),
            "obs_dp1_dt_quad_gp_s_yr": dpdt_1o,
            "obs_dp1_dt_quad_gp_err_s_yr": dpdt_1o_err,
            "obs_dpF_dt_fc97_s_yr": round(dpdt_F_fc97, 4),
            "obs_dpF_dt_fc97_err_s_yr": round(dpdt_F_fc97_err, 4),
            "obs_dpF_dt_0706_s_yr": round(dpdt_F_0706, 4),
            "obs_dpF_dt_0706_err_s_yr": round(dpdt_F_0706_err, 4),
            "obs_log10_dp_over_p_yr": obs_log_dpp,
            "obs_log10_dp_over_p_err": obs_log_dpp_err,
            "fadeyev14_1st_log10_dp_over_p_yr": round(fad_1st_log_dpp, 3),
            "fadeyev14_3rd_log10_dp_over_p_yr": round(fad_3rd_log_dpp, 3),
            "speed_ratio_vs_anderson16_z002_3rd": ratio_vs_a16_z002_3rd,
            "speed_ratio_vs_fadeyev14_3rd_extrap": ratio_vs_fadeyev_3rd,
            "anderson16_tracks": anderson_tracks,
        },
        "instability_strip_z006_a16": is_edges_z006,
    }


def main() -> None:
    print("1. Extracting raw TESScut FFI photometry (S18, S58, S85) + crowding & sinc audit...")
    tess_res, _ = extract_raw_tesscut_sectors()
    print("   Raw TESS A2/A1 (9px):", tess_res["tess_ratio_evolution_9px"])
    print("   S18 1800-s sinc ratio attenuation:", tess_res["cadence_smearing_sinc"]["S18_1800s_ratio_attenuation_pct"], "%")

    print("2. Analyzing Gaia DR3 + ZTF g + Khruslov+2016 26-year 1O/2O modulation...")
    mod_res = analyze_gaia_and_ztf_modulation(tess_res)
    cf = mod_res["cyclic_modulation_fit"]
    print(f"   10-ep raw P={cf['best_P_mod_yr_10ep_raw']} yr, chi2/dof={cf['raw_10ep_chi2_sinusoid']}/6={cf['raw_10ep_chi2_red_sin']}, FAP(dc2)={cf['perm_10ep_raw_full_grid']['fap_delta_chi2']}, FAP(R2)={cf['perm_10ep_raw_full_grid']['fap_r2_scale_invariant']}")
    print(f"   1-yr alias P={cf['one_year_alias_test']['alias_P_10ep_yr']} yr, sub-seasonal dchi2 favoring long={cf['one_year_alias_test']['subseasonal_delta_chi2_favoring_long']}")
    print("   ZTF vs TESS combined-err checks:", mod_res["cross_instrument_ztf_vs_tess"])
    print("   ZTF A(f1) & phi(f2):", mod_res["ztf_a1_and_phi2_diagnostics"])
    print("   Full 9-freq pre-whitened f2 sideband:", mod_res["ztf_f2_sideband_audit"])

    print("3. Running 67.7-year 6-archive homogenized BJD_TDB O-C + GP suite + cycle-free Rayleigh 5-era...")
    oc_res = run_complete_68yr_oc_analysis(tess_res, mod_res)
    pq = oc_res["primary_quad_gp"]
    print(f"   PRIMARY Quad+GP: dP1/dt = +{pq['dpdt_s_yr']} +/- {pq['dpdt_err_s_yr']} s/yr ({pq['snr_sigma']} sigma), tau_P = {pq['tau_P_yr']:.0f} yr")
    print(f"   Delta BIC Quad+GP vs Lin+GP={pq['delta_bic_over_lin_gp']}, vs Lin+IBM={pq['delta_bic_over_lin_ibm']}, vs Lin+RW1={pq['delta_bic_over_lin_rw1']}")
    print(f"   2027.0 UK forecast: {pq['t_2027_uk_bjd']} +/- {pq['t_2027_uk_err_d']} d (+/- {pq['t_2027_uk_err_min']} min; {pq['t_2027_uk_tdb_str']})")
    print("   Post-glitch tests:", oc_res["post_glitch_tests"])
    print(f"   Cycle-free Rayleigh 5-era: +{oc_res['cycle_free_5era']['dpdt_direct_s_yr']} +/- {oc_res['cycle_free_5era']['dpdt_direct_err_s_yr']} s/yr (chi2_red={oc_res['cycle_free_5era']['chi2_red_with_floor']})")

    print("4. Running Gaia DR3 exact L21 ZP + PWZ + Anderson+2016/Fadeyev+2014 crossing comparison...")
    evol_res = analyze_gaia_astrometry_and_evolution(oc_res)
    print(f"   Exact L21 Z5 = {evol_res['lindegren2021_z5_uas']} uas => d_L21 = {evol_res['astrometry_l21']['d_pc']} pc, M_WG(L21) = {evol_res['M_WG_obs_l21']} (raw: {evol_res['M_WG_obs_raw']})")
    print("   PW/PWZ predictions:", evol_res["pw_pwz_predictions"])
    print("   Physical params (L21):", evol_res["physical_params_l21"])
    print("   Physical params (raw):", evol_res["physical_params_raw"])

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
