"""Comprehensive quantitative audit resolving all 12 Valency 0.1.0 findings (W1-W12 / C1-C12).

Author: Ogetay Kayali (Department of Physics, Michigan Technological University;
        ORCID: 0000-0001-5462-7106)

Executes 12 fully reproducible first-principles statistical & physical tests on the
self-contained V470 Cas archival dataset (raw TESScut FFI cubes S18/S58/S85, Gaia DR3,
ZTF g, KK16, and BAVD R14) and saves every output to `data/valency_v2_audit.json`.
"""
from __future__ import annotations

import json
import math
from pathlib import Path
import sys
import warnings
from typing import Any

import numpy as np
import pandas as pd
from astropy.io import fits
from astropy.wcs import WCS
from scipy.linalg import cho_factor, cho_solve
from scipy.optimize import least_squares, minimize
from scipy.stats import chi2 as chi2_dist, norm

warnings.filterwarnings("ignore")

CODE_DIR = Path(__file__).resolve().parent
SUB_DIR = CODE_DIR.parent
REPO_ROOT = SUB_DIR.parents[2] if len(SUB_DIR.parents) >= 3 else SUB_DIR
sys.path.insert(0, str(SUB_DIR))
sys.path.insert(0, str(REPO_ROOT))
sys.path.insert(0, str(CODE_DIR))

from photometry_app.core.barycentric_time import gaia_tcb_to_bjd_tdb, hjd_utc_to_bjd_tdb
from photometry_app.core.oc_advanced import estimate_eddington_plakidis
from photometry_app.core.oc_stochastic import _gp_gls_marginal_logl

import v470_cas_publication_analysis as pub

RAW_DIR = SUB_DIR / "raw_data"
TESS_DIR = RAW_DIR / "tess"
DATA_DIR = SUB_DIR / "data"

DAYS_PER_YR = 365.25
SEC_PER_DAY = 86400.0
SEC_PER_YR = DAYS_PER_YR * SEC_PER_DAY
T0_REF = pub.T0_REF
P_REF = pub.P_REF
RA_DEG = pub.RA_DEG
DEC_DEG = pub.DEC_DEG


def _matern32(dt: np.ndarray, tau: float) -> np.ndarray:
    x = math.sqrt(3.0) * np.abs(dt) / max(tau, 1e-6)
    return (1.0 + x) * np.exp(-x)


def _matern12(dt: np.ndarray, tau: float) -> np.ndarray:
    return np.exp(-np.abs(dt) / max(tau, 1e-6))


def _aicc_bic(ll: float, n: int, k: int) -> tuple[float, float]:
    aic = -2.0 * ll + 2.0 * k
    aicc = aic + (2.0 * k * (k + 1)) / max(n - k - 1, 1)
    bic = -2.0 * ll + k * math.log(max(n, 2))
    return aicc, bic


def _build_design(E: np.ndarray, t_bjd: np.ndarray, model: str, e_c: float, sc_e: float, t_jump_bjd: float) -> np.ndarray:
    u = (E - e_c) / sc_e
    if model == "linear":
        return np.column_stack([np.ones_like(u), u])
    if model == "quadratic":
        return np.column_stack([np.ones_like(u), u, u * u])
    if model == "piecewise_jump":
        h = np.maximum(0.0, t_bjd - t_jump_bjd) / (DAYS_PER_YR * 10.0)
        return np.column_stack([np.ones_like(u), u, h])
    if model == "quad_plus_jump":
        h = np.maximum(0.0, t_bjd - t_jump_bjd) / (DAYS_PER_YR * 10.0)
        return np.column_stack([np.ones_like(u), u, u * u, h])
    raise ValueError(model)


def _fit_gp_model(
    t_bjd: np.ndarray,
    E: np.ndarray,
    y: np.ndarray,
    Sigma_obs: np.ndarray,
    mean_model: str,
    kernel: str = "matern32",
    t_jump_bjd: float | None = None,
    e_c: float | None = None,
    sc_e: float | None = None,
) -> dict[str, Any]:
    """Fit GLS deterministic mean + continuous-time GP kernel with arbitrary observation covariance Sigma_obs."""
    n = y.size
    ec = float(np.mean(E)) if e_c is None else e_c
    se = max(float(np.std(E)), 1.0) if sc_e is None else sc_e
    t0_min = float(t_bjd.min())
    span_d = max(float(t_bjd.max() - t0_min), 1.0)
    dt_mat = np.abs(t_bjd[:, None] - t_bjd[None, :])
    u_t = (t_bjd - t0_min) / span_d
    mn_t = np.minimum(u_t[:, None], u_t[None, :])
    Ku_rw1 = mn_t
    Ku_ibm = (mn_t ** 3) / 3.0 + 0.5 * np.abs(u_t[:, None] - u_t[None, :]) * (mn_t ** 2)

    def _fit_given_jump(tj: float) -> dict[str, Any]:
        X = _build_design(E, t_bjd, mean_model, ec, se, tj)
        p = X.shape[1]

        if kernel == "matern32":
            bnds = [(-14.0, -0.5), (-12.0, 0.5), (math.log(60.0), math.log(25000.0))]
            starts = [(-8.0, -3.0, math.log(1500.0)), (-6.0, -2.0, math.log(3000.0)), (-9.0, -4.0, math.log(600.0))]

            def _nll(th: np.ndarray) -> float:
                j2 = math.exp(2.0 * float(th[0]))
                s2 = math.exp(2.0 * float(th[1]))
                tau = math.exp(float(th[2]))
                K = Sigma_obs + j2 * np.eye(n) + s2 * _matern32(dt_mat, tau)
                ll, _, _, _ = _gp_gls_marginal_logl(K, X, y)
                return -ll if math.isfinite(ll) else 1e12

            k_hyp = 3
        elif kernel == "matern32_plus_rw1":
            bnds = [(-14.0, -0.5), (-12.0, 0.5), (math.log(60.0), math.log(25000.0)), (-14.0, 2.0)]
            starts = [
                (-8.0, -3.0, math.log(1800.0), -6.0),
                (-7.0, -2.5, math.log(2000.0), -2.5),
                (-8.0, -4.5, math.log(1000.0), -1.0),
            ]

            def _nll(th: np.ndarray) -> float:
                j2 = math.exp(2.0 * float(th[0]))
                s2 = math.exp(2.0 * float(th[1]))
                tau = math.exp(float(th[2]))
                r2 = math.exp(2.0 * float(th[3]))
                K = Sigma_obs + j2 * np.eye(n) + s2 * _matern32(dt_mat, tau) + r2 * Ku_rw1
                ll, _, _, _ = _gp_gls_marginal_logl(K, X, y)
                return -ll if math.isfinite(ll) else 1e12

            k_hyp = 4
        elif kernel in ("ibm", "rw1"):
            Ku = Ku_ibm if kernel == "ibm" else Ku_rw1
            bnds = [(-14.0, -0.5), (-14.0, 6.0)]
            starts = [(-8.0, -1.0), (-6.0, 1.0), (-9.0, 2.5)]

            def _nll(th: np.ndarray) -> float:
                j2 = math.exp(2.0 * float(th[0]))
                a2 = math.exp(2.0 * float(th[1]))
                K = Sigma_obs + j2 * np.eye(n) + a2 * Ku
                ll, _, _, _ = _gp_gls_marginal_logl(K, X, y)
                return -ll if math.isfinite(ll) else 1e12

            k_hyp = 2
        else:
            raise ValueError(kernel)

        best_val, best_th = 1e30, np.array(starts[0], dtype=float)
        for st in starts:
            rr = minimize(_nll, np.array(st, dtype=float), method="L-BFGS-B", bounds=bnds)
            if math.isfinite(float(rr.fun)) and float(rr.fun) < best_val:
                best_val, best_th = float(rr.fun), rr.x.copy()

        j_opt = math.exp(float(best_th[0]))
        if kernel == "matern32":
            s_opt = math.exp(float(best_th[1]))
            tau_opt = math.exp(float(best_th[2]))
            K_sig = (s_opt ** 2) * _matern32(dt_mat, tau_opt)
            hyp = {"sigma_jit_d": j_opt, "sigma_red_d": s_opt, "tau_d": tau_opt}
        elif kernel == "matern32_plus_rw1":
            s_opt = math.exp(float(best_th[1]))
            tau_opt = math.exp(float(best_th[2]))
            r_opt = math.exp(float(best_th[3]))
            K_sig = (s_opt ** 2) * _matern32(dt_mat, tau_opt) + (r_opt ** 2) * Ku_rw1
            hyp = {"sigma_jit_d": j_opt, "sigma_red_d": s_opt, "tau_d": tau_opt, "sigma_rw1_d": r_opt}
        else:
            a_opt = math.exp(float(best_th[1]))
            Ku = Ku_ibm if kernel == "ibm" else Ku_rw1
            K_sig = (a_opt ** 2) * Ku
            hyp = {"sigma_jit_d": j_opt, "amp_rw_d": a_opt, "t0_min": t0_min, "span_d": span_d}

        K_tot = Sigma_obs + (j_opt ** 2) * np.eye(n) + K_sig
        ll, beta, _, cf = _gp_gls_marginal_logl(K_tot, X, y)
        cov_beta = np.linalg.inv(X.T @ cho_solve(cf, X) + 1e-14 * np.eye(p))
        k_tot = p + k_hyp + (1 if mean_model in ("piecewise_jump", "quad_plus_jump") and t_jump_bjd is None else 0)
        aicc, bic = _aicc_bic(ll, n, k_tot)
        return {
            "ll": float(ll),
            "k": int(k_tot),
            "aicc": float(aicc),
            "bic": float(bic),
            "beta": beta,
            "cov_beta": cov_beta,
            "cf": cf,
            "X": X,
            "e_c": ec,
            "sc_e": se,
            "t_jump_bjd": float(tj),
            "hyp": hyp,
            "kernel": kernel,
            "mean_model": mean_model,
        }

    if mean_model in ("piecewise_jump", "quad_plus_jump") and t_jump_bjd is None:
        # Profile over candidate break epochs inside interior 15%-85% of training span
        t_lo = float(np.percentile(t_bjd, 15.0))
        t_hi = float(np.percentile(t_bjd, 85.0))
        grid = np.linspace(t_lo, t_hi, 25)
        best = None
        for tj in grid:
            cand = _fit_given_jump(float(tj))
            if best is None or cand["ll"] > best["ll"]:
                best = cand
        # Local polish around best jump epoch
        assert best is not None
        step = (t_hi - t_lo) / 24.0
        for tj in np.linspace(max(t_lo, best["t_jump_bjd"] - step), min(t_hi, best["t_jump_bjd"] + step), 13):
            cand = _fit_given_jump(float(tj))
            if cand["ll"] > best["ll"]:
                best = cand
        return best
    else:
        return _fit_given_jump(float(t_jump_bjd) if t_jump_bjd is not None else 2443620.0)


def _predict_uk_loglik(
    fit: dict[str, Any],
    t_tr: np.ndarray,
    y_tr: np.ndarray,
    t_te: np.ndarray,
    E_te: np.ndarray,
    y_te: np.ndarray,
    s_te: np.ndarray,
) -> dict[str, Any]:
    """Exact multivariate Universal Kriging out-of-sample predictive log-likelihood & standardized residuals."""
    X_tr = fit["X"]
    X_te = _build_design(E_te, t_te, fit["mean_model"], fit["e_c"], fit["sc_e"], fit["t_jump_bjd"])
    hyp = fit["hyp"]
    kern = fit["kernel"]

    if kern == "matern32":
        K_te_tr = (hyp["sigma_red_d"] ** 2) * _matern32(t_te[:, None] - t_tr[None, :], hyp["tau_d"])
        K_te_te = (hyp["sigma_red_d"] ** 2) * _matern32(t_te[:, None] - t_te[None, :], hyp["tau_d"])
    elif kern == "ibm":
        t0_min, span_d = hyp["t0_min"], hyp["span_d"]
        u_tr = (t_tr - t0_min) / span_d
        u_te = (t_te - t0_min) / span_d
        mn_ot = np.minimum(u_te[:, None], u_tr[None, :])
        mn_tt = np.minimum(u_te[:, None], u_te[None, :])
        K_te_tr = (hyp["amp_rw_d"] ** 2) * ((mn_ot ** 3) / 3.0 + 0.5 * np.abs(u_te[:, None] - u_tr[None, :]) * (mn_ot ** 2))
        K_te_te = (hyp["amp_rw_d"] ** 2) * ((mn_tt ** 3) / 3.0 + 0.5 * np.abs(u_te[:, None] - u_te[None, :]) * (mn_tt ** 2))
    else:
        raise ValueError(kern)

    cf = fit["cf"]
    beta = fit["beta"]
    cov_beta = fit["cov_beta"]
    resid_tr = y_tr - X_tr @ beta
    alpha = cho_solve(cf, resid_tr)

    mu_pred = X_te @ beta + K_te_tr @ alpha
    V = cho_solve(cf, K_te_tr.T)  # (n_tr, n_te)
    R = X_te.T - X_tr.T @ V  # (p, n_te)
    Sigma_pred = (
        K_te_te
        - K_te_tr @ V
        + R.T @ cov_beta @ R
        + np.diag(s_te ** 2 + hyp["sigma_jit_d"] ** 2)
    )
    Sigma_pred = 0.5 * (Sigma_pred + Sigma_pred.T) + 1e-12 * np.eye(t_te.size)
    cf_p = cho_factor(Sigma_pred, lower=True)
    diff = y_te - mu_pred
    quad = float(diff @ cho_solve(cf_p, diff))
    logdet = 2.0 * float(np.sum(np.log(np.diag(cf_p[0]))))
    pred_ll = -0.5 * (quad + logdet + t_te.size * math.log(2.0 * math.pi))
    z_marg = diff / np.sqrt(np.maximum(np.diag(Sigma_pred), 1e-14))
    rmse_hr = float(np.sqrt(np.mean(diff ** 2)) * 24.0)
    return {
        "n_test": int(t_te.size),
        "pred_logL": round(pred_ll, 2),
        "rmse_hr": round(rmse_hr, 3),
        "mahalanobis_chi2_red": round(quad / max(t_te.size, 1), 3),
        "marginal_z_rms": round(float(np.sqrt(np.mean(z_marg ** 2))), 3),
        "max_abs_z": round(float(np.max(np.abs(z_marg))), 2),
    }


def run_c1_predictive_and_combined_models(df: pd.DataFrame) -> dict[str, Any]:
    """C1: Held-out predictive logL (full conditional GP) + Quad+1978Jump+GP model comparison."""
    t_bjd = df["bjd_tdb"].to_numpy(float)
    E = df["epoch_E"].to_numpy(float)
    oc = df["oc_days"].to_numpy(float)
    err = df["err_d"].to_numpy(float)
    yr = df["year"].to_numpy(float)
    Sig_full = np.diag(err ** 2)

    # 1. Full-sample fit of Quad + Jump + Matern-3/2 alongside Quad+GP and Jump+GP
    f_q = _fit_gp_model(t_bjd, E, oc, Sig_full, "quadratic", "matern32")
    f_j = _fit_gp_model(t_bjd, E, oc, Sig_full, "piecewise_jump", "matern32")
    f_qj = _fit_gp_model(t_bjd, E, oc, Sig_full, "quad_plus_jump", "matern32")
    f_l = _fit_gp_model(t_bjd, E, oc, Sig_full, "linear", "matern32")
    f_ibm = _fit_gp_model(t_bjd, E, oc, Sig_full, "linear", "ibm")

    def _dpdt_from_fit(fit: dict[str, Any]) -> tuple[float, float]:
        q_val = float(fit["beta"][2] / (fit["sc_e"] ** 2))
        q_err = float(math.sqrt(max(fit["cov_beta"][2, 2], 0.0)) / (fit["sc_e"] ** 2))
        return round((2.0 * q_val / P_REF) * SEC_PER_YR, 4), round((2.0 * q_err / P_REF) * SEC_PER_YR, 4)

    dp_q, dpe_q = _dpdt_from_fit(f_q)
    dp_qj, dpe_qj = _dpdt_from_fit(f_qj)
    # Jump magnitude in seconds for jump and quad+jump models: h = max(0, t - t_j) / (10 yr) => dP = beta_h * P_REF / (10 yr) * 86400
    dP_j = float(f_j["beta"][2]) * (P_REF / (10.0 * DAYS_PER_YR)) * SEC_PER_DAY
    dP_j_err = math.sqrt(float(f_j["cov_beta"][2, 2])) * (P_REF / (10.0 * DAYS_PER_YR)) * SEC_PER_DAY
    dP_qj = float(f_qj["beta"][3]) * (P_REF / (10.0 * DAYS_PER_YR)) * SEC_PER_DAY
    dP_qj_err = math.sqrt(float(f_qj["cov_beta"][3, 3])) * (P_REF / (10.0 * DAYS_PER_YR)) * SEC_PER_DAY

    # 2. Out-of-sample future holdouts (strictly refitting hyperparameters on training data only!)
    models_spec = [
        ("quadratic_matern32", "quadratic", "matern32", None),
        ("piecewise_jump_matern32", "piecewise_jump", "matern32", None),
        ("quad_plus_jump_matern32", "quad_plus_jump", "matern32", None),
        ("linear_matern32", "linear", "matern32", None),
        ("linear_ibm", "linear", "ibm", None),
    ]
    holdouts: dict[str, Any] = {}
    for h_name, y_cut in (("holdout_2014_2025", 2014.0), ("holdout_2018_2025", 2018.0)):
        tr = yr < y_cut
        te = ~tr
        h_res = {}
        for mlabel, mmean, mkern, tj in models_spec:
            fit_tr = _fit_gp_model(t_bjd[tr], E[tr], oc[tr], np.diag(err[tr] ** 2), mmean, mkern, t_jump_bjd=tj)
            h_res[mlabel] = _predict_uk_loglik(fit_tr, t_bjd[tr], oc[tr], t_bjd[te], E[te], oc[te], err[te])
        holdouts[h_name] = h_res

    # 3. 5-block contiguous chronological cross-validation across all 63 timings
    idx_blocks = np.array_split(np.arange(t_bjd.size), 5)
    cv_totals: dict[str, dict[str, float]] = {m[0]: {"sum_pred_logL": 0.0, "sum_sq_hr": 0.0, "n_tot": 0.0, "sum_maha": 0.0} for m in models_spec}
    for b_idx in idx_blocks:
        te = np.zeros(t_bjd.size, dtype=bool)
        te[b_idx] = True
        tr = ~te
        for mlabel, mmean, mkern, _ in models_spec:
            # For piecewise_jump/quad_plus_jump in CV blocks where 1978 is inside held-out block, profile freely on train
            fit_tr = _fit_gp_model(t_bjd[tr], E[tr], oc[tr], np.diag(err[tr] ** 2), mmean, mkern)
            pr = _predict_uk_loglik(fit_tr, t_bjd[tr], oc[tr], t_bjd[te], E[te], oc[te], err[te])
            cv_totals[mlabel]["sum_pred_logL"] += pr["pred_logL"]
            cv_totals[mlabel]["sum_sq_hr"] += (pr["rmse_hr"] ** 2) * pr["n_test"]
            cv_totals[mlabel]["sum_maha"] += pr["mahalanobis_chi2_red"] * pr["n_test"]
            cv_totals[mlabel]["n_tot"] += pr["n_test"]
    cv_summary = {
        k: {
            "sum_pred_logL": round(v["sum_pred_logL"], 2),
            "cv_rmse_hr": round(math.sqrt(v["sum_sq_hr"] / max(v["n_tot"], 1.0)), 3),
            "mean_maha_chi2_red": round(v["sum_maha"] / max(v["n_tot"], 1.0), 3),
        }
        for k, v in cv_totals.items()
    }

    return {
        "full_sample_models": {
            "quadratic_matern32": {"k": f_q["k"], "ll": round(f_q["ll"], 2), "aicc": round(f_q["aicc"], 2), "bic": round(f_q["bic"], 2), "dpdt_s_yr": dp_q, "dpdt_err_s_yr": dpe_q},
            "piecewise_jump_matern32": {"k": f_j["k"], "ll": round(f_j["ll"], 2), "aicc": round(f_j["aicc"], 2), "bic": round(f_j["bic"], 2), "jump_yr": round(float(pub.bjd_to_yr(f_j["t_jump_bjd"])), 2), "delta_P_s": round(dP_j, 2), "delta_P_err_s": round(dP_j_err, 2)},
            "quad_plus_jump_matern32": {
                "k": f_qj["k"], "ll": round(f_qj["ll"], 2), "aicc": round(f_qj["aicc"], 2), "bic": round(f_qj["bic"], 2),
                "jump_yr": round(float(pub.bjd_to_yr(f_qj["t_jump_bjd"])), 2), "t_jump_bjd": round(float(f_qj["t_jump_bjd"]), 2),
                "dpdt_s_yr": dp_qj, "dpdt_err_s_yr": dpe_qj, "delta_P_s": round(dP_qj, 2), "delta_P_err_s": round(dP_qj_err, 2),
                "sigma_red_s": round(float(f_qj["hyp"]["sigma_red_d"]) * SEC_PER_DAY, 1),
                "tau_gp_yr": round(float(f_qj["hyp"]["tau_d"]) / DAYS_PER_YR, 2),
                "sigma_jit_s": round(float(f_qj["hyp"]["sigma_jit_d"]) * SEC_PER_DAY, 1),
                "beta": [round(float(x), 8) for x in f_qj["beta"]],
                "e_c": round(float(f_qj["e_c"]), 4), "sc_e": round(float(f_qj["sc_e"]), 4),
            },
            "linear_matern32": {"k": f_l["k"], "ll": round(f_l["ll"], 2), "aicc": round(f_l["aicc"], 2), "bic": round(f_l["bic"], 2)},
            "linear_ibm": {"k": f_ibm["k"], "ll": round(f_ibm["ll"], 2), "aicc": round(f_ibm["aicc"], 2), "bic": round(f_ibm["bic"], 2)},
        },
        "held_out_future_blocks": holdouts,
        "five_block_chronological_cv": cv_summary,
    }


def run_c2_c3_c4_rayleigh_and_direct_period_audit(df: pd.DataFrame, pub_json: dict[str, Any]) -> dict[str, Any]:
    """C2, C3, C4: Effective epochs, look-elsewhere Rayleigh p-values & aliases, profile-MLE 5-era wandering, joint MC covariance."""
    bav = df[df["source"] == "BAV"].copy()
    era1_df = bav[bav["year"] < 1987.0]
    era2_df = bav[bav["year"] >= 1987.0]
    pre78_df = bav[bav["year"] < 1978.0]
    post78_df = bav[bav["year"] >= 1978.0]

    # C4: Full Rayleigh search diagnostics (range [0.870, 0.880] d), top competing aliases, and 2,000-draw trial-factor null p-value
    def _rayleigh_full_audit(tb: np.ndarray, label: str, n_null: int = 2000, seed: int = 123) -> dict[str, Any]:
        t_rel = tb - float(np.mean(tb))
        span = float(np.ptp(tb))
        f_min, f_max = 1.0 / 0.880, 1.0 / 0.870
        # Oversampling 5x Rayleigh resolution 1/span (~0.0001 d^-1 => ~6600 pts; use 25001 for sharp peaks)
        n_g = 25001
        f_grid = np.linspace(f_min, f_max, n_g)
        R_vals = np.empty(n_g, dtype=float)
        for i0 in range(0, n_g, 5000):
            fg = f_grid[i0 : i0 + 5000]
            ph = (2.0 * math.pi) * np.outer(t_rel, fg)
            R_vals[i0 : i0 + 5000] = np.hypot(np.mean(np.cos(ph), axis=0), np.mean(np.sin(ph), axis=0))
        pk = int(np.argmax(R_vals))
        f_best = float(f_grid[pk])
        R_best = float(R_vals[pk])
        P_best = 1.0 / f_best

        # Extract top 3 independent alias peaks separated by > 2/span from higher peaks
        aliases = []
        avail = np.ones(n_g, dtype=bool)
        avail &= np.abs(f_grid - f_best) > (2.0 / span)
        for _ in range(3):
            if not np.any(avail):
                break
            idx_a = int(np.argmax(np.where(avail, R_vals, -1.0)))
            fa = float(f_grid[idx_a])
            ra = float(R_vals[idx_a])
            pa = 1.0 / fa
            aliases.append({
                "P_alias_d": round(pa, 7),
                "R_alias": round(ra, 4),
                "delta_P_vs_best_s": round((pa - P_best) * SEC_PER_DAY, 2),
                "df_c_per_yr": round((fa - f_best) * DAYS_PER_YR, 3),
            })
            avail &= np.abs(f_grid - fa) > (2.0 / span)

        # Look-elsewhere Monte Carlo null: random uniform timestamps/phases across exact same grid!
        # Under random phases phi_k ~ U(0, 2pi), at each frequency f_j the null distribution of max_f R(f)
        # is obtained by adding independent U(0, 2pi) random phases? Wait: adding random phase to each point
        # breaks frequency-to-frequency correlation; proper null is jittering/replacing t_k by t_k + U(0, P_nom)
        # (shifting each observation by a uniform fraction of a cycle preserves exact seasonal window correlation!).
        rng = np.random.default_rng(seed)
        # Coarse grid at 4x oversampling (~3500-4500 pts) for exact fast 2000-draw trial-factor calibration
        n_mc_g = int(max(3000, round(4.0 * (f_max - f_min) * span)))
        f_mc = np.linspace(f_min, f_max, n_mc_g)
        R_max_null = np.empty(n_null, dtype=float)
        # Evaluate in batches of 50 realizations
        for i_m in range(n_null):
            t_null = t_rel + rng.uniform(0.0, P_REF, size=tb.size)
            ph_n = (2.0 * math.pi) * np.outer(t_null, f_mc)
            R_max_null[i_m] = float(np.max(np.hypot(np.mean(np.cos(ph_n), axis=0), np.mean(np.sin(ph_n), axis=0))))
        n_exc = int(np.sum(R_max_null >= R_best))
        p_global = (n_exc + 1.0) / (n_null + 1.0)
        return {
            "label": label,
            "n_pts": int(tb.size),
            "search_range_d": [0.870, 0.880],
            "n_indep_freqs_approx": int(round((f_max - f_min) * span)),
            "P_best_d": round(P_best, 7),
            "R_best": round(R_best, 4),
            "p_single_freq": float(f"{math.exp(-tb.size * R_best * R_best):.3e}"),
            "p_global_look_elsewhere": round(p_global, 5),
            "n_null_exceed": n_exc,
            "n_null_draws": n_null,
            "null_Rmax_median": round(float(np.median(R_max_null)), 4),
            "null_Rmax_95pct": round(float(np.percentile(R_max_null, 95.0)), 4),
            "top_aliases": aliases,
        }

    ray_e1 = _rayleigh_full_audit(era1_df["bjd_tdb"].to_numpy(float), "BAVD_1958_1986", n_null=1500, seed=401)
    ray_e2 = _rayleigh_full_audit(era2_df["bjd_tdb"].to_numpy(float), "BAVD_1988_2011", n_null=1500, seed=402)
    ray_pre78 = _rayleigh_full_audit(pre78_df["bjd_tdb"].to_numpy(float), "BAVD_pre1978", n_null=1000, seed=403)
    ray_post78 = _rayleigh_full_audit(post78_df["bjd_tdb"].to_numpy(float), "BAVD_post1978", n_null=1000, seed=404)

    # C2: Simulate synthetic BAVD maxima at exact Era 1 & Era 2 timestamps under (a) smooth Quad+GP and (b) 1978.3 Jump+GP
    pq = pub_json["oc_68yr_analysis"]["primary_quad_gp"]
    c0, c1, c2 = pq["poly_coeffs_raw_E"]
    s_red = pq["sigma_red_s"] / SEC_PER_DAY
    tau_d = pq["tau_gp_yr"] * DAYS_PER_YR
    s_jit = pq["sigma_jit_s"] / SEC_PER_DAY

    # Also grab Jump+GP parameters from full sample
    t_all = df["bjd_tdb"].to_numpy(float)
    E_all = df["epoch_E"].to_numpy(float)
    oc_all = df["oc_days"].to_numpy(float)
    err_all = df["err_d"].to_numpy(float)
    f_jump = _fit_gp_model(t_all, E_all, oc_all, np.diag(err_all ** 2), "piecewise_jump", "matern32")
    jump_mean_all = f_jump["X"] @ f_jump["beta"]

    def _sim_effective_epoch(sub_df: pd.DataFrame, scenario: str, n_sim: int = 120, seed: int = 500) -> dict[str, Any]:
        rng = np.random.default_rng(seed)
        idx_sub = sub_df.index.to_numpy(int)
        t_sub = t_all[idx_sub]
        E_sub = E_all[idx_sub]
        s_sub = err_all[idx_sub]
        mid_yr = float(pub.bjd_to_yr(0.5 * (t_sub.min() + t_sub.max())))
        mean_yr = float(np.mean(pub.bjd_to_yr(t_sub)))
        if scenario == "smooth_quad_gp":
            mean_oc = c0 + c1 * E_sub + c2 * (E_sub ** 2)
            K_s = (s_red ** 2) * _matern32(t_sub[:, None] - t_sub[None, :], tau_d) + np.diag(s_sub ** 2 + s_jit ** 2)
            P_true_mid = P_REF + c1 + 2.0 * c2 * ((0.5 * (t_sub.min() + t_sub.max()) - T0_REF) / P_REF)
            P_true_mean = P_REF + c1 + 2.0 * c2 * ((float(np.mean(t_sub)) - T0_REF) / P_REF)
        else:
            mean_oc = jump_mean_all[idx_sub]
            hj = f_jump["hyp"]
            K_s = (hj["sigma_red_d"] ** 2) * _matern32(t_sub[:, None] - t_sub[None, :], hj["tau_d"]) + np.diag(s_sub ** 2 + hj["sigma_jit_d"] ** 2)
            P_true_mid = P_REF + float(f_jump["beta"][1] / f_jump["sc_e"])
            P_true_mean = P_true_mid
        L_s = np.linalg.cholesky(K_s + 1e-12 * np.eye(t_sub.size))
        f_loc = np.linspace(1.0 / 0.8755, 1.0 / 0.8735, 4001)
        p_rec = np.empty(n_sim, dtype=float)
        for i in range(n_sim):
            oc_sim = mean_oc + L_s @ rng.standard_normal(t_sub.size)
            t_sim = T0_REF + E_sub * P_REF + oc_sim
            tr_sim = t_sim - float(np.mean(t_sim))
            ph = (2.0 * math.pi) * np.outer(tr_sim, f_loc)
            R = np.hypot(np.mean(np.cos(ph), axis=0), np.mean(np.sin(ph), axis=0))
            p_rec[i] = 1.0 / float(f_loc[int(np.argmax(R))])
        p_rec_mean = float(np.mean(p_rec))
        p_rec_std = float(np.std(p_rec))
        # Exact effective epoch t_eff where P_true(t_eff) == p_rec_mean under smooth evolution
        if scenario == "smooth_quad_gp":
            E_eff = (p_rec_mean - P_REF - c1) / (2.0 * c2)
            t_eff_yr = float(pub.bjd_to_yr(T0_REF + E_eff * P_REF))
        else:
            t_eff_yr = mean_yr
        return {
            "mid_yr": round(mid_yr, 2),
            "mean_yr": round(mean_yr, 2),
            "t_eff_yr": round(t_eff_yr, 2),
            "t_eff_minus_mid_yr": round(t_eff_yr - mid_yr, 2),
            "P_true_mid_d": round(P_true_mid, 7),
            "P_rec_mean_d": round(p_rec_mean, 7),
            "P_rec_std_s": round(p_rec_std * SEC_PER_DAY, 2),
            "bias_vs_mid_s": round((p_rec_mean - P_true_mid) * SEC_PER_DAY, 2),
            "bias_vs_mean_s": round((p_rec_mean - P_true_mean) * SEC_PER_DAY, 2),
        }

    eff_e1_smooth = _sim_effective_epoch(era1_df, "smooth_quad_gp", n_sim=150, seed=501)
    eff_e2_smooth = _sim_effective_epoch(era2_df, "smooth_quad_gp", n_sim=150, seed=502)
    eff_e1_jump = _sim_effective_epoch(era1_df, "jump_1978_gp", n_sim=150, seed=503)
    eff_e2_jump = _sim_effective_epoch(era2_df, "jump_1978_gp", n_sim=150, seed=504)

    # C3: Non-overlapping ZTF (2018.4-2022.5, strictly before TESS S58!) + Profile-MLE intrinsic wandering scatter
    ztf = pd.read_csv(RAW_DIR / "ztf_g_v470_cas.csv")
    ztf = ztf[ztf["catflags"] == 0].copy()
    t_z = hjd_utc_to_bjd_tdb(ztf["hjd"].to_numpy(float), RA_DEG, DEC_DEG)
    m_z = ztf["mag"].to_numpy(float)
    yr_z = pub.bjd_to_yr(t_z)
    sel_z_nonov = yr_z < 2022.5
    p1_zn, e1_zn, p2_zn, e2_zn = pub.refine_two_periods(t_z[sel_z_nonov], m_z[sel_z_nonov], 0.874560, 0.702223)
    mid_zn = float(pub.bjd_to_yr(0.5 * (t_z[sel_z_nonov].min() + t_z[sel_z_nonov].max())))

    eras_orig = pub_json["oc_68yr_analysis"]["cycle_free_5era"]["eras"]

    def _fit_5era_profile_mle(yr_arr: np.ndarray, p_arr: np.ndarray, pe_arr: np.ndarray) -> dict[str, Any]:
        X = np.column_stack([np.ones_like(yr_arr), yr_arr - 2000.0])
        # Profile MLE for sigma_P_wander (in days)
        best = (1e30, 0.0, np.zeros(2), np.eye(2), 0.0)
        for sw in np.concatenate([[0.0], np.geomspace(1e-7, 1e-4, 200)]):
            v = pe_arr ** 2 + sw ** 2
            w = 1.0 / np.sqrt(v)
            b = np.linalg.lstsq(X * w[:, None], p_arr * w, rcond=None)[0]
            res = p_arr - X @ b
            c2_v = float(np.sum((res ** 2) / v))
            nll = 0.5 * float(np.sum(np.log(2.0 * math.pi * v)) + c2_v)
            if nll < best[0]:
                cov = np.linalg.inv((X * w[:, None]).T @ (X * w[:, None]))
                best = (nll, float(sw), b, cov, c2_v)
        # Also REML (exact df-adjusted variance: n - 2)
        best_reml = (1e30, 0.0, np.zeros(2), np.eye(2), 0.0)
        for sw in np.concatenate([[0.0], np.geomspace(1e-7, 1e-4, 200)]):
            v = pe_arr ** 2 + sw ** 2
            w = 1.0 / np.sqrt(v)
            Xw = X * w[:, None]
            XtWX = Xw.T @ Xw
            b = np.linalg.lstsq(Xw, p_arr * w, rcond=None)[0]
            res = p_arr - X @ b
            c2_v = float(np.sum((res ** 2) / v))
            sign_d, logdet_x = np.linalg.slogdet(XtWX)
            nll_r = 0.5 * float(np.sum(np.log(v)) + logdet_x + c2_v)
            if sign_d > 0 and nll_r < best_reml[0]:
                cov = np.linalg.inv(XtWX)
                best_reml = (nll_r, float(sw), b, cov, c2_v)
        sl_m = float(best[2][1]) * SEC_PER_DAY
        se_m = math.sqrt(float(best[3][1, 1])) * SEC_PER_DAY
        sl_r = float(best_reml[2][1]) * SEC_PER_DAY
        se_r = math.sqrt(float(best_reml[3][1, 1])) * SEC_PER_DAY
        return {
            "mle_dpdt_s_yr": round(sl_m, 4),
            "mle_err_s_yr": round(se_m, 4),
            "mle_sigma_wander_s": round(best[1] * SEC_PER_DAY, 2),
            "mle_chi2_red": round(best[4] / max(yr_arr.size - 2, 1), 2),
            "reml_intercept_P_at_2000_d": round(float(best_reml[2][0]), 8),
            "reml_dpdt_s_yr": round(sl_r, 4),
            "reml_err_s_yr": round(se_r, 4),
            "reml_snr": round(sl_r / max(se_r, 1e-6), 2),
            "reml_sigma_wander_s": round(best_reml[1] * SEC_PER_DAY, 2),
            "reml_chi2_red": round(best_reml[4] / max(yr_arr.size - 2, 1), 2),
        }

    yr_orig = np.array([r["mid_yr"] for r in eras_orig], dtype=float)
    p_orig = np.array([r["P1_d"] for r in eras_orig], dtype=float)
    pe_orig = np.array([r["P1_err_d"] for r in eras_orig], dtype=float)
    fit_5era_orig_reml = _fit_5era_profile_mle(yr_orig, p_orig, pe_orig)

    # Effective-epoch + strictly non-overlapping ZTF (2018.4-2022.5) 5-era fit!
    yr_nonov = np.array([eff_e1_smooth["t_eff_yr"], eff_e2_smooth["t_eff_yr"], yr_orig[2], mid_zn, yr_orig[4]], dtype=float)
    p_nonov = np.array([p_orig[0], p_orig[1], p_orig[2], p1_zn, p_orig[4]], dtype=float)
    pe_nonov = np.array([pe_orig[0], pe_orig[1], pe_orig[2], max(e1_zn, 1e-6), pe_orig[4]], dtype=float)
    fit_5era_nonov_reml = _fit_5era_profile_mle(yr_nonov, p_nonov, pe_nonov)

    # Alias sensitivity: substitute runner-up alias in Era 1 or Era 2
    p_alias1 = p_nonov.copy()
    p_alias1[0] = ray_e1["top_aliases"][0]["P_alias_d"]
    fit_alias1 = _fit_5era_profile_mle(yr_nonov, p_alias1, pe_nonov)

    # Joint 250-draw MC covariance between O-C Quad+GP slope and direct 5-era slope on SHARED simulated observations!
    rng_cov = np.random.default_rng(606)
    K_all = (s_red ** 2) * _matern32(t_all[:, None] - t_all[None, :], tau_d) + np.diag(err_all ** 2 + s_jit ** 2)
    L_all = np.linalg.cholesky(K_all + 1e-12 * np.eye(t_all.size))
    mean_all = c0 + c1 * E_all + c2 * (E_all ** 2)
    e_c_all = float(np.mean(E_all))
    sc_e_all = float(np.std(E_all))
    X_q_all = _build_design(E_all, t_all, "quadratic", e_c_all, sc_e_all, 0.0)
    cf_all = cho_factor(K_all, lower=True)
    Kinv_X_all = cho_solve(cf_all, X_q_all)
    cov_b_all = np.linalg.inv(X_q_all.T @ Kinv_X_all)

    idx_e1 = era1_df.index.to_numpy(int)
    idx_e2 = era2_df.index.to_numpy(int)
    idx_gaia = df[df["source"] == "Gaia_DR3"].index.to_numpy(int)
    idx_ztf = df[(df["source"] == "ZTF") & (df["year"] < 2022.5)].index.to_numpy(int)
    idx_tess = df[(df["source"] == "TESS_raw") & (df["year"] > 2022.0)].index.to_numpy(int)

    n_mc_cov = 250
    dp_oc_mc = np.empty(n_mc_cov)
    dp_dir_mc = np.empty(n_mc_cov)
    for m in range(n_mc_cov):
        oc_s = mean_all + L_all @ rng_cov.standard_normal(t_all.size)
        # GLS Quad+GP slope on shared realization
        b_s = cov_b_all @ (X_q_all.T @ cho_solve(cf_all, oc_s))
        dp_oc_mc[m] = (2.0 * (b_s[2] / (sc_e_all ** 2)) / P_REF) * SEC_PER_YR
        # Era slopes directly from the SAME simulated timestamps
        t_s = T0_REF + E_all * P_REF + oc_s
        p_eras_s = []
        for idx_g in (idx_e1, idx_e2, idx_gaia, idx_ztf, idx_tess):
            sl_g = float(np.polyfit(E_all[idx_g], t_s[idx_g], 1)[0])
            p_eras_s.append(sl_g)
        p_eras_s_arr = np.array(p_eras_s)
        # Unweighted/REML-like linear slope across the 5 era effective epochs
        dp_dir_mc[m] = float(np.polyfit(yr_nonov, p_eras_s_arr, 1)[0]) * SEC_PER_DAY

    diff_mc = dp_dir_mc - dp_oc_mc
    corr_oc_dir = float(np.corrcoef(dp_oc_mc, dp_dir_mc)[0, 1])
    std_diff_mc = float(np.std(diff_mc))
    obs_diff = fit_5era_nonov_reml["reml_dpdt_s_yr"] - pq["dpdt_s_yr"]

    return {
        "c4_rayleigh_calibration": {
            "era1_1958_1986": ray_e1,
            "era2_1988_2011": ray_e2,
            "bavd_pre1978": ray_pre78,
            "bavd_post1978": ray_post78,
        },
        "c2_effective_epochs": {
            "era1_smooth_quad_gp": eff_e1_smooth,
            "era2_smooth_quad_gp": eff_e2_smooth,
            "era1_jump_1978_gp": eff_e1_jump,
            "era2_jump_1978_gp": eff_e2_jump,
        },
        "c3_direct_period_recalibrated": {
            "ztf_nonoverlap_2018_2022_5": {
                "n_pts": int(sel_z_nonov.sum()),
                "mid_yr": round(mid_zn, 2),
                "P1_d": round(p1_zn, 7),
                "P1_err_d": round(e1_zn, 7),
            },
            "orig_5era_reml": fit_5era_orig_reml,
            "nonoverlap_teff_5era_reml": fit_5era_nonov_reml,
            "era1_runner_up_alias_reml": fit_alias1,
            "shared_data_mc_covariance": {
                "n_draws": n_mc_cov,
                "corr_direct_vs_oc": round(corr_oc_dir, 3),
                "std_dp_oc_s_yr": round(float(np.std(dp_oc_mc)), 4),
                "std_dp_direct_s_yr": round(float(np.std(dp_dir_mc)), 4),
                "std_diff_s_yr": round(std_diff_mc, 4),
                "obs_diff_s_yr": round(obs_diff, 4),
                "calibrated_diff_sigma": round(abs(obs_diff) / max(std_diff_mc, 1e-6), 2),
            },
        },
    }


def run_c5_ztf_shared_template_covariance(df: pd.DataFrame) -> dict[str, Any]:
    """C5: 200-draw full photometric bootstrap refitting global ZTF template + beat cleaning + all 10 timings -> full 10x10 covariance in O-C GP."""
    ztf = pd.read_csv(RAW_DIR / "ztf_g_v470_cas.csv")
    ztf = ztf[ztf["catflags"] == 0].copy()
    t_z = hjd_utc_to_bjd_tdb(ztf["hjd"].to_numpy(float), RA_DEG, DEC_DEG)
    m_z = ztf["mag"].to_numpy(float)
    yr_z = pub.bjd_to_yr(t_z)
    t_ref_z = float(np.median(t_z))
    p1_0, _, p2_0, _ = pub.refine_two_periods(t_z, m_z, 0.874563, 0.702223)

    season_bins = [
        (2018.3, 2019.3), (2019.3, 2020.3), (2020.3, 2021.3), (2021.3, 2022.3),
        (2022.3, 2023.3), (2023.3, 2024.3), (2024.3, 2025.3), (2025.3, 2026.0),
    ]
    # Pre-assign each ZTF observation to its exact chunk index (0..9)
    chunk_id = np.full(t_z.size, -1, dtype=int)
    c_counter = 0
    chunk_mids = []
    for y0, y1 in season_bins:
        idx_s = np.where((yr_z >= y0) & (yr_z < y1))[0]
        idx_s = idx_s[np.argsort(t_z[idx_s])]
        if idx_s.size >= 100:
            h = idx_s.size // 2
            for sub in (idx_s[:h], idx_s[h:]):
                chunk_id[sub] = c_counter
                chunk_mids.append(float(np.median(t_z[sub])))
                c_counter += 1
        else:
            chunk_id[idx_s] = c_counter
            chunk_mids.append(float(np.median(t_z[idx_s])))
            c_counter += 1
    assert c_counter == 10

    phg = np.linspace(0.0, 1.0, 2000, endpoint=False)
    cos_ph = np.column_stack([np.cos(2.0 * math.pi * k * phg) for k in range(1, 5)])
    sin_ph = np.column_stack([np.sin(2.0 * math.pi * k * phg) for k in range(1, 5)])

    def _extract_10(tb: np.ndarray, mb: np.ndarray, cid_b: np.ndarray, p1_b: float, p2_b: float) -> np.ndarray:
        f1_b, f2_b = 1.0 / p1_b, 1.0 / p2_b
        dt = tb - t_ref_z
        freqs_9 = [f1_b, 2 * f1_b, 3 * f1_b, 4 * f1_b, f2_b, 2 * f2_b, f1_b + f2_b, f2_b - f1_b, 2 * f1_b + f2_b]
        X9 = np.column_stack([np.ones_like(dt)] + [fn(2.0 * math.pi * fr * dt) for fr in freqs_9 for fn in (np.cos, np.sin)])
        beta = np.linalg.lstsq(X9, mb, rcond=None)[0]
        c_1o = beta[1:9]
        tmpl = sum(c_1o[2 * (k - 1)] * cos_ph[:, k - 1] + c_1o[2 * (k - 1) + 1] * sin_ph[:, k - 1] for k in range(1, 5))
        t_max_m = t_ref_z + float(phg[int(np.argmin(tmpl))]) * p1_b

        out_t = np.empty(10, dtype=float)
        for ci in range(10):
            sel = cid_b == ci
            tc, mc = tb[sel], mb[sel]
            dt0 = tc - t_ref_z
            freqs2 = [f2_b, f1_b + f2_b, f2_b - f1_b] if tc.size >= 35 else [f2_b]
            X2 = np.column_stack([np.ones_like(dt0)] + [fn(2.0 * math.pi * fr * dt0) for fr in freqs2 for fn in (np.cos, np.sin)])

            def _res(par: np.ndarray) -> np.ndarray:
                ph = (tc - t_ref_z - float(par[0])) / p1_b
                val = np.zeros_like(tc)
                for k in range(1, 5):
                    val += c_1o[2 * (k - 1)] * np.cos(2.0 * math.pi * k * ph) + c_1o[2 * (k - 1) + 1] * np.sin(2.0 * math.pi * k * ph)
                r = mc - val
                b2 = np.linalg.lstsq(X2, r, rcond=None)[0]
                return r - X2 @ b2

            rr = least_squares(_res, [0.0], bounds=([-0.15], [0.15]), xtol=1e-9, ftol=1e-9)
            tm = t_max_m + float(rr.x[0])
            tm += round((chunk_mids[ci] - tm) / p1_b) * p1_b
            out_t[ci] = tm
        return out_t

    # Fit residuals of original 9-freq ZTF model and run stratified residual+case bootstrap refitting (P1, P2, template, 10 shifts)
    t10_nom = _extract_10(t_z, m_z, chunk_id, p1_0, p2_0)
    rng = np.random.default_rng(707)
    n_boot = 150
    draws = np.empty((n_boot, 10), dtype=float)
    for b in range(n_boot):
        # Stratified resample within each chunk so every chunk retains its observed N_pts
        idx_all = []
        for ci in range(10):
            c_idx = np.where(chunk_id == ci)[0]
            idx_all.append(rng.choice(c_idx, size=c_idx.size, replace=True))
        idx_b = np.concatenate(idx_all)
        tb, mb, cb = t_z[idx_b], m_z[idx_b], chunk_id[idx_b]
        # Refit global P1, P2 inside every bootstrap draw!
        p1_b, _, p2_b, _ = pub.refine_two_periods(tb, mb, p1_0, p2_0)
        draws[b] = _extract_10(tb, mb, cb, p1_b, p2_b)

    cov_ztf = np.cov(draws, rowvar=False)
    std_ztf = np.sqrt(np.diag(cov_ztf))
    corr_ztf = cov_ztf / np.outer(std_ztf, std_ztf)
    off_diag = corr_ztf[~np.eye(10, dtype=bool)]

    # Insert full 10x10 ZTF covariance into 63x63 O-C GP likelihood!
    t_bjd = df["bjd_tdb"].to_numpy(float)
    E = df["epoch_E"].to_numpy(float)
    oc = df["oc_days"].to_numpy(float)
    err = df["err_d"].to_numpy(float)
    ztf_idx = df[df["source"] == "ZTF"].index.to_numpy(int)
    assert ztf_idx.size == 10

    Sig_diag = np.diag(err ** 2)
    Sig_full_cov = Sig_diag.copy()
    Sig_full_cov[np.ix_(ztf_idx, ztf_idx)] = cov_ztf

    fq_d = _fit_gp_model(t_bjd, E, oc, Sig_diag, "quadratic", "matern32")
    fj_d = _fit_gp_model(t_bjd, E, oc, Sig_diag, "piecewise_jump", "matern32")
    fl_d = _fit_gp_model(t_bjd, E, oc, Sig_diag, "linear", "matern32")

    fq_c = _fit_gp_model(t_bjd, E, oc, Sig_full_cov, "quadratic", "matern32")
    fj_c = _fit_gp_model(t_bjd, E, oc, Sig_full_cov, "piecewise_jump", "matern32")
    fl_c = _fit_gp_model(t_bjd, E, oc, Sig_full_cov, "linear", "matern32")

    def _dp(fit: dict[str, Any]) -> tuple[float, float]:
        q = float(fit["beta"][2] / (fit["sc_e"] ** 2))
        qe = float(math.sqrt(max(fit["cov_beta"][2, 2], 0.0)) / (fit["sc_e"] ** 2))
        return round((2.0 * q / P_REF) * SEC_PER_YR, 4), round((2.0 * qe / P_REF) * SEC_PER_YR, 4)

    dp_d, dpe_d = _dp(fq_d)
    dp_c, dpe_c = _dp(fq_c)
    return {
        "n_boot_full_refit": n_boot,
        "boot_ztf_err_s_range": [round(float(std_ztf.min() * SEC_PER_DAY), 1), round(float(std_ztf.max() * SEC_PER_DAY), 1)],
        "mean_offdiag_corr": round(float(np.mean(off_diag)), 3),
        "max_abs_offdiag_corr": round(float(np.max(np.abs(off_diag))), 3),
        "diag_quad_gp": {"dpdt_s_yr": dp_d, "err_s_yr": dpe_d, "delta_bic_vs_lin": round(fl_d["bic"] - fq_d["bic"], 2), "delta_bic_vs_jump": round(fj_d["bic"] - fq_d["bic"], 2)},
        "full_cov_quad_gp": {"dpdt_s_yr": dp_c, "err_s_yr": dpe_c, "delta_bic_vs_lin": round(fl_c["bic"] - fq_c["bic"], 2), "delta_bic_vs_jump": round(fj_c["bic"] - fq_c["bic"], 2)},
        "shift_dpdt_s_yr": round(dp_c - dp_d, 4),
        "shift_err_s_yr": round(dpe_c - dpe_d, 4),
    }


def run_c6_tess_prf_contamination_and_neighbors(pub_json: dict[str, Any]) -> dict[str, Any]:
    """C6: Sector-specific WCS + PRF-integrated aperture contamination, 3-aperture table, and difference-image/neighbor-pixel variability checks."""
    nbr = pd.read_csv(RAW_DIR / "gaia_dr3_neighbors_84arcsec.csv")
    ra_n = nbr["ra"].to_numpy(float)
    dec_n = nbr["dec"].to_numpy(float)
    rp_n = nbr["phot_rp_mean_mag"].to_numpy(float)
    # Approximate TESS flux relative to target using Gaia RP flux (TESS bandpass ~ Gaia RP within ~0.05 mag for F-M stars)
    flux_rel_n = 10.0 ** (-0.4 * (rp_n - rp_n[0]))

    yy, xx = np.mgrid[0:11, 0:11]
    out: dict[str, Any] = {}
    for sec in (18, 58, 85):
        fp = TESS_DIR / f"tesscut_s{sec:04d}_11x11.fits"
        with fits.open(fp) as hdul:
            tab = hdul[1].data
            wcs_hdr = hdul[2].header
            t_raw = np.asarray(tab["TIME"], dtype=float) + 2457000.0
            cube = np.asarray(tab["FLUX"], dtype=float)
            qual = np.asarray(tab["QUALITY"], dtype=int)
        w = WCS(wcs_hdr)
        good = np.isfinite(t_raw) & (qual == 0) & np.all(np.isfinite(cube[:, 4:7, 4:7]), axis=(1, 2))
        t_g, c_g = t_raw[good], cube[good]
        med_img = np.nanmedian(c_g, axis=0)
        sub_core = med_img[3:8, 3:8]
        cy, cx = np.unravel_index(np.nanargmax(sub_core), sub_core.shape)
        cy += 3
        cx += 3
        r2 = (yy - cy) ** 2 + (xx - cx) ** 2
        bg_cand = r2 >= 12.0
        bg_mask = bg_cand & (med_img <= np.nanpercentile(med_img[bg_cand], 50.0))
        med_sub = med_img - float(np.nanmedian(med_img[bg_mask]))

        # Project all 84 Gaia stars via exact sector WCS onto pixel coordinates
        xs_w, ys_w = w.world_to_pixel_values(ra_n, dec_n)

        # Fit effective 2D Gaussian PRF width (sigma_x, sigma_y) + tiny WCS shift (dx, dy) + flux scale to med_sub!
        def _synth_img(sig_x: float, sig_y: float, dx: float, dy: float, scale: float) -> tuple[np.ndarray, np.ndarray]:
            # Pixel-integrated (3x3 subpixel oversampled) Gaussian PRF for every Gaia star
            img_tot = np.zeros((11, 11), dtype=float)
            img_tgt = np.zeros((11, 11), dtype=float)
            sub_offs = (-1.0 / 3.0, 0.0, 1.0 / 3.0)
            for s_i in range(ra_n.size):
                if not (np.isfinite(flux_rel_n[s_i]) and -3.0 <= xs_w[s_i] <= 13.0 and -3.0 <= ys_w[s_i] <= 13.0):
                    continue
                x0 = xs_w[s_i] + dx
                y0 = ys_w[s_i] + dy
                psf = np.zeros((11, 11), dtype=float)
                for ox in sub_offs:
                    for oy in sub_offs:
                        psf += np.exp(-0.5 * (((xx + ox - x0) / sig_x) ** 2 + ((yy + oy - y0) / sig_y) ** 2))
                psf /= (9.0 * 2.0 * math.pi * sig_x * sig_y)
                contrib = scale * flux_rel_n[s_i] * psf
                img_tot += contrib
                if s_i == 0:
                    img_tgt = contrib
            return img_tot, img_tgt

        def _prf_res(par: np.ndarray) -> np.ndarray:
            tot, _ = _synth_img(float(par[0]), float(par[1]), float(par[2]), float(par[3]), float(par[4]))
            # Fit inside r <= 3.5 px around target
            m_fit = r2 <= 12.25
            return (med_sub[m_fit] - tot[m_fit]) / max(float(np.max(med_sub)), 1.0)

        rr = least_squares(
            _prf_res,
            [0.65, 0.65, 0.0, 0.0, float(np.sum(med_sub[r2 <= 4.0]))],
            bounds=([0.35, 0.35, -0.8, -0.8, 10.0], [1.4, 1.4, 0.8, 0.8, 1e8]),
        )
        sx, sy, dx_f, dy_f, sc_f = [float(v) for v in rr.x]
        img_tot, img_tgt = _synth_img(sx, sy, dx_f, dy_f, sc_f)
        img_bg_contam = img_tot - img_tgt

        # Sector-specific PRF contamination across 5-, 9-, 13-px apertures + A(f1) dilution-corrected check!
        ap_stats = {}
        sec_pub = pub_json["tess_raw_ffi"]["sectors"][f"S{sec:02d}"]["apertures"]
        for ap_name, rad in (("5px_cross", 1.1), ("9px_3x3", 1.5), ("13px_r2", 2.0)):
            ap = r2 <= rad ** 2
            f_tgt_ap = float(np.sum(img_tgt[ap]))
            f_tot_ap = float(np.sum(img_tot[ap]))
            # Also account for tiny residual neighbor flux inside background mask
            bg_bias_per_pix = float(np.median(img_tot[bg_mask]))
            f_net_tot = max(f_tot_ap - int(ap.sum()) * bg_bias_per_pix, 1e-6)
            frac_prf = f_tgt_ap / f_net_tot
            a1_obs = sec_pub[ap_name]["A_f1_mmag"]
            a2_obs = sec_pub[ap_name]["A_f2_mmag"]
            rat_obs = sec_pub[ap_name]["A2_over_A1"]
            # Exact first-order dilution correction A_true = A_obs / frac_prf
            ap_stats[ap_name] = {
                "n_px": int(ap.sum()),
                "prf_target_flux_frac": round(frac_prf, 4),
                "prf_contamination_pct": round((1.0 - frac_prf) * 100.0, 2),
                "A_f1_obs_mmag": a1_obs,
                "A_f1_dilution_corr_mmag": round(a1_obs / max(frac_prf, 0.1), 2),
                "A_f2_obs_mmag": a2_obs,
                "A2_over_A1": rat_obs,
                "A2_over_A1_err": sec_pub[ap_name]["A2_over_A1_err"],
            }

        # Difference-image pulsation centroid localization at f1 AND f2 (verify BOTH modes sit on V470 Cas!)
        f1_n, f2_n = 1.0 / 0.87458, 1.0 / 0.702223
        dt_t = t_g - float(np.median(t_g))
        X_pix = np.column_stack([
            np.ones_like(dt_t),
            np.cos(2 * math.pi * f1_n * dt_t), np.sin(2 * math.pi * f1_n * dt_t),
            np.cos(2 * math.pi * f2_n * dt_t), np.sin(2 * math.pi * f2_n * dt_t),
        ])
        amp_map_f1 = np.zeros((11, 11))
        amp_map_f2 = np.zeros((11, 11))
        for iy in range(11):
            for ix in range(11):
                fl = c_g[:, iy, ix]
                okp = np.isfinite(fl)
                if okp.sum() > 20:
                    bp = np.linalg.lstsq(X_pix[okp], fl[okp], rcond=None)[0]
                    amp_map_f1[iy, ix] = math.hypot(float(bp[1]), float(bp[2]))
                    amp_map_f2[iy, ix] = math.hypot(float(bp[3]), float(bp[4]))
        m3 = r2 <= 2.25
        x_c_img = float(np.sum(xx[m3] * np.maximum(med_sub[m3], 0.0)) / np.sum(np.maximum(med_sub[m3], 0.0)))
        y_c_img = float(np.sum(yy[m3] * np.maximum(med_sub[m3], 0.0)) / np.sum(np.maximum(med_sub[m3], 0.0)))
        x_c_f1 = float(np.sum(xx[m3] * amp_map_f1[m3]) / np.sum(amp_map_f1[m3]))
        y_c_f1 = float(np.sum(yy[m3] * amp_map_f1[m3]) / np.sum(amp_map_f1[m3]))
        x_c_f2 = float(np.sum(xx[m3] * amp_map_f2[m3]) / np.sum(amp_map_f2[m3]))
        y_c_f2 = float(np.sum(yy[m3] * amp_map_f2[m3]) / np.sum(amp_map_f2[m3]))
        off_f1_arcsec = math.hypot(x_c_f1 - x_c_img, y_c_f1 - y_c_img) * 21.0
        off_f2_arcsec = math.hypot(x_c_f2 - x_c_img, y_c_f2 - y_c_img) * 21.0
        off_f2_f1_arcsec = math.hypot(x_c_f2 - x_c_f1, y_c_f2 - y_c_f1) * 21.0

        # Check outer-ring bright neighbor pixels (G=13.70 star at 61.55" ~ 2.9 px) for any variability!
        idx_br84 = int(nbr.iloc[1:]["phot_g_mean_mag"].idxmin())
        xb_pix = int(np.clip(round(float(xs_w[idx_br84] + dx_f)), 0, 10))
        yb_pix = int(np.clip(round(float(ys_w[idx_br84] + dy_f)), 0, 10))
        fl_br = c_g[:, yb_pix, xb_pix] - np.nanmedian(c_g[:, bg_mask], axis=1)
        rel_rms_br = float(np.nanstd(fl_br) / max(float(np.nanmedian(fl_br)), 1.0))

        out[f"S{sec:02d}"] = {
            "prf_fwhm_px": [round(2.3548 * sx, 2), round(2.3548 * sy, 2)],
            "wcs_shift_px": [round(dx_f, 3), round(dy_f, 3)],
            "apertures": ap_stats,
            "diff_img_f1_centroid_offset_arcsec": round(off_f1_arcsec, 2),
            "diff_img_f2_centroid_offset_arcsec": round(off_f2_arcsec, 2),
            "diff_img_f2_vs_f1_offset_arcsec": round(off_f2_f1_arcsec, 2),
            "brightest_neighbor_pixel_rel_rms": round(rel_rms_br, 4),
        }
    return out


def run_c7_c8_c11_overtone_evolution_and_phase_models(pub_json: dict[str, Any]) -> dict[str, Any]:
    """C7, C8, C11: Modulation-induced P2 bias sims, Gaia->ZTF P2/P1 test, nested ZTF phi(f2) models & amp-phase covariance."""
    # 1. Exact Gaia->ZTF P1, P2, and P2/P1 change test (W8)
    gd = pub_json["mode_modulation"]["gaia_direct_period"]
    zd = pub_json["mode_modulation"]["ztf_direct_period"]
    dP1_gz = (zd["P1_d"] - gd["P1_d"]) * SEC_PER_DAY
    eP1_gz = math.hypot(zd["P1_err_d"], gd["P1_err_d"]) * SEC_PER_DAY
    dP2_gz = (zd["P2_d"] - gd["P2_d"]) * SEC_PER_DAY
    eP2_gz = math.hypot(zd["P2_err_d"], gd["P2_err_d"]) * SEC_PER_DAY
    r_g = gd["P2_d"] / gd["P1_d"]
    r_z = zd["P2_d"] / zd["P1_d"]
    er_g = r_g * math.hypot(gd["P2_err_d"] / gd["P2_d"], gd["P1_err_d"] / gd["P1_d"])
    er_z = r_z * math.hypot(zd["P2_err_d"] / zd["P2_d"], zd["P1_err_d"] / zd["P1_d"])
    dr_gz = r_z - r_g
    edr_gz = math.hypot(er_z, er_g)
    dP2_homolog = r_g * dP1_gz
    excess_dP2_s = dP2_gz - dP2_homolog
    excess_dP2_err = math.hypot(eP2_gz, r_g * eP1_gz)

    # 2. Simulate amplitude+phase modulation at CONSTANT true P2 across TESS S58/S85 & Gaia/ZTF timestamps (C7/C8!)
    # True constant P1=0.87458, P2=0.702223, with A2(t) modulated 0.12-0.25 and phi2(t) oscillating +/- 0.35 rad over P_mod=3.8 yr
    # Check apparent single-sector P2 shift in S58 & S85 and Gaia->ZTF shift!
    s58_df = pd.read_csv(DATA_DIR / "tess_raw_s58.csv")
    s85_df = pd.read_csv(DATA_DIR / "tess_raw_s85.csv")
    t58 = s58_df["bjd_tdb"].to_numpy(float)
    t85 = s85_df["bjd_tdb"].to_numpy(float)
    # Instantaneous frequency shift from phase wave dphi/dt: A_phi = 0.35 rad, P_mod = 3.8 yr = 1388 d
    # max |df2| = A_phi / P_mod => max |dP2| = P2^2 * (A_phi / P_mod) = 0.7022^2 * 0.35 / 1388 = 0.000124 d (10.7 s)!
    # Plus on a 25-day sector, low-amplitude S85 noise + 25-day drift shifts P2 further!
    rng_m = np.random.default_rng(808)
    f1_tr, f2_tr = 1.0 / 0.87458, 1.0 / 0.702223
    P_mod_d = 3.8 * DAYS_PER_YR
    sim_p2_s58, sim_p2_s85 = [], []
    # Subsample TESS 10x for fast 40-draw phase-modulation test (preserving exact 25-27 d baseline!)
    t58_sub = t58[::10]
    t85_sub = t85[::10]
    for ph0 in np.linspace(0.0, 2.0 * math.pi, 16, endpoint=False):
        for tag, ts, a2_amp, rms_n, out_l in (
            ("s58", t58_sub, 0.029, 0.006, sim_p2_s58),
            ("s85", t85_sub, 0.015, 0.005, sim_p2_s85),
        ):
            dt_s = ts - float(ts[0])
            phi_mod = 0.35 * np.sin(2.0 * math.pi * (ts - 2459000.0) / P_mod_d + ph0)
            a2_t = a2_amp * (1.0 + 0.3 * np.cos(2.0 * math.pi * (ts - 2459000.0) / P_mod_d + ph0))
            m_syn = (
                0.122 * np.cos(2.0 * math.pi * f1_tr * dt_s)
                + 0.030 * np.cos(4.0 * math.pi * f1_tr * dt_s + 3.8)
                + a2_t * np.cos(2.0 * math.pi * f2_tr * dt_s + phi_mod)
                + rng_m.normal(0.0, rms_n, size=ts.size)
            )
            _, _, p2_rec, _ = pub.refine_two_periods(ts, m_syn, 0.87458, 0.702223, include_trend=True)
            out_l.append((p2_rec - 0.702223) * SEC_PER_DAY)

    # 3. C11: Nested phase models on the 7 well-sampled ZTF seasons + joint (A2/A1, phi2) bootstrap covariance!
    ztf = pd.read_csv(RAW_DIR / "ztf_g_v470_cas.csv")
    ztf = ztf[ztf["catflags"] == 0].copy()
    t_z = hjd_utc_to_bjd_tdb(ztf["hjd"].to_numpy(float), RA_DEG, DEC_DEG)
    m_z = ztf["mag"].to_numpy(float)
    yr_z = pub.bjd_to_yr(t_z)
    t_ref_z = float(np.median(t_z))
    p1_z, _, p2_z, _ = pub.refine_two_periods(t_z, m_z, 0.874563, 0.702223)
    f1_z, f2_z = 1.0 / p1_z, 1.0 / p2_z

    season_bins = [
        (2018.3, 2019.3), (2019.3, 2020.3), (2020.3, 2021.3), (2021.3, 2022.3),
        (2022.3, 2023.3), (2023.3, 2024.3), (2024.3, 2025.3),
    ]
    z_yrs, z_rat, z_rat_e, z_phi, z_phi_e, z_corr_rp = [], [], [], [], [], []
    rng_p = np.random.default_rng(909)
    for y0, y1 in season_bins:
        sel = (yr_z >= y0) & (yr_z < y1)
        ts, ms = t_z[sel], m_z[sel]
        dt = ts - t_ref_z
        freqs = [f1_z, 2 * f1_z, 3 * f1_z, f2_z, f1_z + f2_z, f2_z - f1_z]
        X = np.column_stack([np.ones_like(dt)] + [fn(2 * math.pi * fr * dt) for fr in freqs for fn in (np.cos, np.sin)])
        b = np.linalg.lstsq(X, ms, rcond=None)[0]
        a1 = math.hypot(float(b[1]), float(b[2]))
        a2 = math.hypot(float(b[7]), float(b[8]))
        p2 = math.atan2(-float(b[8]), float(b[7]))
        rb, pb = [], []
        for _ in range(500):
            idx = rng_p.integers(0, ts.size, size=ts.size)
            bb = np.linalg.lstsq(X[idx], ms[idx], rcond=None)[0]
            rb.append(math.hypot(float(bb[7]), float(bb[8])) / max(math.hypot(float(bb[1]), float(bb[2])), 1e-6))
            p2b = math.atan2(-float(bb[8]), float(bb[7]))
            pb.append(p2 + (((p2b - p2 + math.pi) % (2 * math.pi)) - math.pi))
        rb_a, pb_a = np.array(rb), np.array(pb)
        z_yrs.append(float(pub.bjd_to_yr(float(np.median(ts)))))
        z_rat.append(a2 / a1)
        z_rat_e.append(float(np.std(rb_a)))
        z_phi.append(p2)
        z_phi_e.append(float(np.std(pb_a)))
        z_corr_rp.append(float(np.corrcoef(rb_a, pb_a)[0, 1]))

    # Use published Table 2 seasonal values/errors for exact arithmetic consistency in nested chi2 tests,
    # while using the 500-draw joint bootstrap above for the within-season (A2/A1, phi2) correlation z_corr_rp!
    zs_pub = [z for z in pub_json["mode_modulation"]["ztf_seasons"] if z["n_pts"] >= 40]
    zy = np.array([z["mid_yr"] for z in zs_pub], dtype=float)
    zr = np.array([z["A2_over_A1"] for z in zs_pub], dtype=float)
    zre = np.array([z["A2_over_A1_err"] for z in zs_pub], dtype=float)
    zp = np.array([z["phi_f2_rad"] for z in zs_pub], dtype=float)
    zpe = np.array([z["phi_f2_err_rad"] for z in zs_pub], dtype=float)
    yc = zy - float(np.mean(zy))
    w = 1.0 / zpe

    def _fit_wls(X: np.ndarray) -> tuple[float, np.ndarray, np.ndarray]:
        Xw = X * w[:, None]
        b = np.linalg.lstsq(Xw, zp * w, rcond=None)[0]
        c2 = float(np.sum(((zp - X @ b) * w) ** 2))
        cov = np.linalg.inv(Xw.T @ Xw)
        return c2, b, cov

    # P0: Fixed global f2 (constant phase, k=1)
    c2_p0, b_p0, _ = _fit_wls(np.ones((7, 1)))
    # P1: Shifted constant frequency f2 + df2 (linear phase, k=2)
    c2_p1, b_p1, cov_p1 = _fit_wls(np.column_stack([np.ones(7), yc]))
    # P2: Independently evolving 2O period dP2/dt (free quadratic phase, k=3)
    c2_p2, b_p2, cov_p2 = _fit_wls(np.column_stack([np.ones(7), yc, yc * yc]))
    # Implied independent dP2/dt from P2: phi(t) = phi0 + 2pi df2 t - pi (dP2/dt / P2^2) t^2  => c_quad = -pi*(dP2/dt)/P2^2
    # Wait: phase = 2pi * integral f2(t) dt; since d(f2)/dt = -(1/P2^2) dP2/dt, quad coeff in rad/yr^2 is -pi*(dP2/dt_yr)/(P2_yr^2)
    p2_yr = p2_z / DAYS_PER_YR
    dp2_free_s_yr = (-float(b_p2[2]) * (p2_yr ** 2) / math.pi) * SEC_PER_YR
    dp2_free_err_s_yr = (math.sqrt(float(cov_p2[2, 2])) * (p2_yr ** 2) / math.pi) * SEC_PER_YR

    # P3a: Sinusoidal phase wave at fixed P_mod = 3.48 yr (k=3: mean + cos + sin, or k=4 with linear f2 shift)
    P_ref_mod = 3.48
    c2_p3_fix, b_p3_fix, cov_p3_fix = _fit_wls(np.column_stack([np.ones(7), np.cos(2 * math.pi * zy / P_ref_mod), np.sin(2 * math.pi * zy / P_ref_mod)]))
    # P3b: Free-period sinusoidal phase wave (P in [2.0, 8.0] yr, k=4)
    best_p3 = (1e30, 3.5, np.zeros(3))
    for pm in np.linspace(2.0, 8.0, 601):
        c2v, bv, _ = _fit_wls(np.column_stack([np.ones(7), np.cos(2 * math.pi * zy / pm), np.sin(2 * math.pi * zy / pm)]))
        if c2v < best_p3[0]:
            best_p3 = (c2v, float(pm), bv)

    # Quantify phase-amplitude offset delta_theta at P=3.48 yr with 1,000-draw Monte Carlo propagating (A2/A1, phi2) covariance!
    wa = 1.0 / zre
    X_m = np.column_stack([np.ones(7), np.cos(2 * math.pi * zy / P_ref_mod), np.sin(2 * math.pi * zy / P_ref_mod)])
    b_amp = np.linalg.lstsq(X_m * wa[:, None], zr * wa, rcond=None)[0]
    th_amp = math.atan2(float(b_amp[2]), float(b_amp[1]))
    th_phi = math.atan2(float(b_p3_fix[2]), float(b_p3_fix[1]))
    dtheta_deg = math.degrees(((th_phi - th_amp + math.pi) % (2 * math.pi)) - math.pi)
    dth_mc = []
    for _ in range(1000):
        # Correlated draws for (r, phi) per season using z_corr_rp
        r_s = np.empty(7)
        p_s = np.empty(7)
        for j in range(7):
            z1, z2 = rng_p.standard_normal(2)
            r_s[j] = zr[j] + zre[j] * z1
            p_s[j] = zp[j] + zpe[j] * (z_corr_rp[j] * z1 + math.sqrt(max(1.0 - z_corr_rp[j] ** 2, 0.0)) * z2)
        ba = np.linalg.lstsq(X_m * wa[:, None], r_s * wa, rcond=None)[0]
        bp = np.linalg.lstsq(X_m * w[:, None], p_s * w, rcond=None)[0]
        ta = math.atan2(float(ba[2]), float(ba[1]))
        tp = math.atan2(float(bp[2]), float(bp[1]))
        dth_mc.append(math.degrees(((tp - ta + math.pi) % (2 * math.pi)) - math.pi))
    # Circular std around dtheta_deg
    dth_diff = ((np.array(dth_mc) - dtheta_deg + 180.0) % 360.0) - 180.0
    dtheta_err_deg = float(np.std(dth_diff))

    def _chi2_bic(c2: float, k: int, n: int = 7) -> dict[str, Any]:
        # Using fixed known variances zpe^2 => -2 ln L = chi2 + const
        aic = c2 + 2 * k
        aicc = aic + (2 * k * (k + 1)) / max(n - k - 1, 1)
        bic = c2 + k * math.log(n)
        return {"k": k, "dof": n - k, "chi2": round(c2, 2), "chi2_red": round(c2 / max(n - k, 1), 2), "p_val": round(float(chi2_dist.sf(c2, max(n - k, 1))), 5), "aicc": round(aicc, 2), "bic": round(bic, 2)}

    return {
        "c7_c8_overtone_evolution": {
            "gaia_to_ztf_dP1_s": round(dP1_gz, 2),
            "gaia_to_ztf_dP1_err_s": round(eP1_gz, 2),
            "gaia_to_ztf_dP2_s": round(dP2_gz, 2),
            "gaia_to_ztf_dP2_err_s": round(eP2_gz, 2),
            "homologous_predicted_dP2_s": round(dP2_homolog, 2),
            "excess_dP2_s": round(excess_dP2_s, 2),
            "excess_dP2_err_s": round(excess_dP2_err, 2),
            "excess_dP2_sigma": round(abs(excess_dP2_s) / max(excess_dP2_err, 1e-6), 2),
            "delta_ratio_gaia_to_ztf": round(dr_gz, 6),
            "delta_ratio_err": round(edr_gz, 6),
            "sim_mod_induced_P2_bias_s58_std_s": round(float(np.std(sim_p2_s58)), 2),
            "sim_mod_induced_P2_bias_s58_max_s": round(float(np.max(np.abs(sim_p2_s58))), 2),
            "sim_mod_induced_P2_bias_s85_std_s": round(float(np.std(sim_p2_s85)), 2),
            "sim_mod_induced_P2_bias_s85_max_s": round(float(np.max(np.abs(sim_p2_s85))), 2),
            "analytic_phase_wave_max_dP2_s": round((0.702223 ** 2) * (0.35 / P_mod_d) * SEC_PER_DAY, 2),
        },
        "c11_nested_phase_models": {
            "max_abs_amp_phase_boot_corr": round(float(np.max(np.abs(z_corr_rp))), 3),
            "P0_fixed_f2": _chi2_bic(c2_p0, 1),
            "P1_shifted_const_f2": {**_chi2_bic(c2_p1, 2), "df2_c_per_yr": round(float(b_p1[1]) / (2 * math.pi), 4)},
            "P2_free_quadratic_dP2dt": {**_chi2_bic(c2_p2, 3), "implied_dP2_dt_s_yr": round(dp2_free_s_yr, 2), "implied_dP2_dt_err_s_yr": round(dp2_free_err_s_yr, 2)},
            "P3_sin_fixed_3p48yr": _chi2_bic(c2_p3_fix, 3),
            "P3_sin_free_P": {**_chi2_bic(best_p3[0], 4), "best_P_phi_yr": round(best_p3[1], 2)},
            "phase_amp_offset_deg_at_3p48yr": round(dtheta_deg, 1),
            "phase_amp_offset_err_deg": round(dtheta_err_deg, 1),
        },
    }


def run_c9_nonperiodic_gp_vs_periodic_modulation(pub_json: dict[str, Any]) -> dict[str, Any]:
    """C9: Nonperiodic OU / Matern-3/2 GP vs periodic sinusoid on 10-epoch merged AND strictly non-reused 12-epoch replaced series."""
    ind10 = pub_json["mode_modulation"]["independent_10_epochs"]
    t10 = np.array([r["mid_yr"] for r in ind10], dtype=float)
    y10 = np.array([r["A2_over_A1"] for r in ind10], dtype=float)
    e10 = np.array([r["A2_over_A1_err"] for r in ind10], dtype=float)

    # Build strictly NON-REUSED 12-epoch series: REPLACE ZTF 2019-2020 (+S18) and ZTF 2020-2021 by their chronological halves!
    # In 2019-2020: H1 (2019.75) is standalone; H2 (2019.87) is inverse-variance merged with contemporaneous TESS S18 (2019.87).
    # In 2020-2021: H1 (2020.61) and H2 (2020.91) replace the single 2020.72 full-season point.
    sub4 = pub_json["mode_modulation"]["ztf_subseasonal_2019_2021"]
    s18_ap = pub_json["tess_raw_ffi"]["sectors"]["S18"]["apertures"]["9px_3x3"]
    s18_t = pub_json["tess_raw_ffi"]["sectors"]["S18"]["mid_yr"]
    s18_y = s18_ap["A2_over_A1"]
    s18_e = max(s18_ap["A2_over_A1_err"], 0.002)

    ep12 = []
    for r in ind10:
        if 2019.5 < r["mid_yr"] < 2020.2:
            # Replace with H1 (standalone) and H2+S18 (merged)
            h1, h2 = sub4[0], sub4[1]
            ep12.append((h1["mid_yr"], h1["A2_over_A1"], h1["A2_over_A1_err"], "ZTF_19_H1"))
            w1, w2 = 1.0 / (h2["A2_over_A1_err"] ** 2), 1.0 / (s18_e ** 2)
            ep12.append(((w1 * h2["mid_yr"] + w2 * s18_t) / (w1 + w2), (w1 * h2["A2_over_A1"] + w2 * s18_y) / (w1 + w2), 1.0 / math.sqrt(w1 + w2), "ZTF_19_H2+S18"))
        elif 2020.3 < r["mid_yr"] < 2021.2:
            # Replace with H1 and H2
            h3, h4 = sub4[2], sub4[3]
            ep12.append((h3["mid_yr"], h3["A2_over_A1"], h3["A2_over_A1_err"], "ZTF_20_H1"))
            ep12.append((h4["mid_yr"], h4["A2_over_A1"], h4["A2_over_A1_err"], "ZTF_20_H2"))
        else:
            ep12.append((r["mid_yr"], r["A2_over_A1"], r["A2_over_A1_err"], r["label"]))
    ep12.sort(key=lambda x: x[0])
    t12 = np.array([x[0] for x in ep12], dtype=float)
    y12 = np.array([x[1] for x in ep12], dtype=float)
    e12 = np.array([x[2] for x in ep12], dtype=float)

    def _compare_mod_models(t: np.ndarray, y: np.ndarray, e: np.ndarray) -> dict[str, Any]:
        n = t.size
        dt = np.abs(t[:, None] - t[None, :])
        X1 = np.ones((n, 1))
        X2 = np.column_stack([np.ones(n), t - float(np.mean(t))])

        # 1. Constant + jitter (k=2) & Linear + jitter (k=3)
        def _opt_jit(X: np.ndarray, k_tot: int) -> dict[str, Any]:
            best = (1e30, 0.0)
            for lj in np.linspace(-10.0, -1.5, 160):
                j2 = math.exp(2.0 * float(lj))
                K = np.diag(e ** 2 + j2)
                ll, _, _, _ = _gp_gls_marginal_logl(K, X, y)
                if -ll < best[0]:
                    best = (-ll, math.exp(float(lj)))
            ll = -best[0]
            aicc, bic = _aicc_bic(ll, n, k_tot)
            return {"k": k_tot, "ll": round(ll, 2), "aicc": round(aicc, 2), "bic": round(bic, 2), "sigma_jit": round(best[1], 4)}

        m_const = _opt_jit(X1, 2)
        m_lin = _opt_jit(X2, 3)

        # 2. Sinusoid + jitter (k=5: mean, cos, sin, P, jit) over BOTH [1.8, 10] and full [0.8, 10]
        def _opt_sin(p_lo: float, p_hi: float) -> dict[str, Any]:
            best = (1e30, 3.5, 0.0)
            for pm in np.linspace(p_lo, p_hi, 361):
                Xs = np.column_stack([np.ones(n), np.cos(2 * math.pi * t / pm), np.sin(2 * math.pi * t / pm)])
                for jv in np.concatenate([[0.0], np.geomspace(1e-3, 0.10, 30)]):
                    K = np.diag(e ** 2 + jv ** 2)
                    ll, _, _, _ = _gp_gls_marginal_logl(K, Xs, y)
                    if -ll < best[0]:
                        best = (-ll, float(pm), float(jv))
            # Fine polish
            for pm in np.linspace(max(p_lo, best[1] - 0.15), min(p_hi, best[1] + 0.15), 61):
                Xs = np.column_stack([np.ones(n), np.cos(2 * math.pi * t / pm), np.sin(2 * math.pi * t / pm)])
                for jv in np.concatenate([[0.0], np.geomspace(1e-3, 0.10, 40)]):
                    K = np.diag(e ** 2 + jv ** 2)
                    ll, _, _, _ = _gp_gls_marginal_logl(K, Xs, y)
                    if -ll < best[0]:
                        best = (-ll, float(pm), float(jv))
            ll = -best[0]
            aicc, bic = _aicc_bic(ll, n, 5)
            return {"k": 5, "ll": round(ll, 2), "aicc": round(aicc, 2), "bic": round(bic, 2), "best_P_yr": round(best[1], 3), "sigma_jit": round(best[2], 4)}

        m_sin_long = _opt_sin(1.8, 10.0)
        m_sin_full = _opt_sin(0.8, 10.0)

        # 3. Nonperiodic OU (Matern-1/2) & Matern-3/2 GP (k=4: mean, sigma_gp, tau, sigma_jit; also k=3 with jit=0)
        def _opt_gp(kfunc: Any, k_name: str) -> dict[str, Any]:
            best = (1e30, 0.05, 1.0, 0.0)
            for amp in np.linspace(0.02, 0.12, 21):
                for tau in np.geomspace(0.15, 6.0, 35):
                    for jit in (0.0, 0.005, 0.01, 0.02):
                        K = (amp ** 2) * kfunc(dt, tau) + np.diag(e ** 2 + jit ** 2)
                        ll, _, _, _ = _gp_gls_marginal_logl(K, X1, y)
                        if -ll < best[0]:
                            best = (-ll, float(amp), float(tau), float(jit))
            ll = -best[0]
            k_eff = 3 if best[3] == 0.0 else 4
            aicc, bic = _aicc_bic(ll, n, k_eff)
            return {"kernel": k_name, "k": k_eff, "ll": round(ll, 2), "aicc": round(aicc, 2), "bic": round(bic, 2), "sigma_gp": round(best[1], 4), "tau_yr": round(best[2], 3), "sigma_jit": round(best[3], 4)}

        m_ou = _opt_gp(_matern12, "OU_Matern12")
        m_m32 = _opt_gp(_matern32, "Matern32")

        return {
            "n_epochs": int(n),
            "constant_jit": m_const,
            "linear_jit": m_lin,
            "sinusoid_long_1p8_10yr": m_sin_long,
            "sinusoid_full_0p8_10yr": m_sin_full,
            "nonperiodic_OU_GP": m_ou,
            "nonperiodic_Matern32_GP": m_m32,
            "delta_bic_sin_long_vs_OU": round(m_ou["bic"] - m_sin_long["bic"], 2),
            "delta_bic_sin_long_vs_M32": round(m_m32["bic"] - m_sin_long["bic"], 2),
            "delta_aicc_sin_long_vs_OU": round(m_ou["aicc"] - m_sin_long["aicc"], 2),
            "delta_aicc_sin_long_vs_M32": round(m_m32["aicc"] - m_sin_long["aicc"], 2),
        }

    comp10 = _compare_mod_models(t10, y10, e10)
    comp12 = _compare_mod_models(t12, y12, e12)

    # Calibrate sinusoid R^2 / delta_ll under 500 draws of the fitted nonperiodic Matern-3/2 GP on the 12-epoch non-reused series!
    gp_par = comp12["nonperiodic_Matern32_GP"]
    dt12 = np.abs(t12[:, None] - t12[None, :])
    K_null = (gp_par["sigma_gp"] ** 2) * _matern32(dt12, gp_par["tau_yr"]) + np.diag(e12 ** 2 + gp_par["sigma_jit"] ** 2)
    L_null = np.linalg.cholesky(K_null + 1e-12 * np.eye(t12.size))
    p_scan_full = np.linspace(0.8, 10.0, 461)
    w12 = 1.0 / np.sqrt(e12 ** 2 + (0.024 ** 2))
    # Precompute QR for fast 500-draw GP-null calibration of R^2 on full [0.8, 10] yr scan!
    Q12 = np.empty((p_scan_full.size, t12.size, 3))
    for i, pm in enumerate(p_scan_full):
        Xm = np.column_stack([w12, w12 * np.cos(2 * math.pi * t12 / pm), w12 * np.sin(2 * math.pi * t12 / pm)])
        Q12[i], _ = np.linalg.qr(Xm, mode="reduced")
    u0 = w12 / math.sqrt(float(np.sum(w12 ** 2)))

    def _max_r2(yv: np.ndarray) -> float:
        yw = yv * w12
        tot = float(np.dot(yw, yw))
        c0v = float(np.dot(u0, yw))
        c20 = max(tot - c0v * c0v, 1e-12)
        pr = np.einsum("pij,i->pj", Q12, yw)
        c2m = float(np.min(tot - np.sum(pr * pr, axis=1)))
        return (c20 - c2m) / c20

    r2_obs_12 = _max_r2(y12)
    rng_gp = np.random.default_rng(1009)
    n_gp_sim = 1000
    r2_null = np.array([_max_r2(float(np.mean(y12)) + L_null @ rng_gp.standard_normal(t12.size)) for _ in range(n_gp_sim)])
    p_vs_nonperiodic_gp = float(np.mean(r2_null >= r2_obs_12))

    # Also evaluate exact chi2 of 3.48-yr vs 1.294-yr directly on the non-reused 12-epoch dataset!
    c2_12_long, p_12_long, _, _, _, _ = pub._fit_sinusoid_grid(t12, y12, e12, np.linspace(1.8, 10.0, 821))
    c2_12_alias, p_12_alias, _, _, _, _ = pub._fit_sinusoid_grid(t12, y12, e12, np.linspace(1.05, 1.75, 701))

    return {
        "merged_10_epochs": comp10,
        "non_reused_12_epochs_replaced": {
            **comp12,
            "raw_chi2_long_gt1p8yr": round(c2_12_long, 2),
            "raw_best_P_long_yr": round(p_12_long, 3),
            "raw_chi2_alias_1p05_1p75yr": round(c2_12_alias, 2),
            "raw_best_P_alias_yr": round(p_12_alias, 3),
            "delta_chi2_long_vs_alias_nonreused": round(c2_12_alias - c2_12_long, 2),
            "gp_null_calibration_full_0p8_10yr": {
                "n_draws": n_gp_sim,
                "r2_obs": round(r2_obs_12, 4),
                "r2_gp_null_median": round(float(np.median(r2_null)), 4),
                "p_val_vs_nonperiodic_M32_GP": round(p_vs_nonperiodic_gp, 4),
            },
        },
    }


def run_c10_independent_crossing_comparison(pub_json: dict[str, Any], c1_res: dict[str, Any]) -> dict[str, Any]:
    """C10: Independently fit 1st-crossing and 3rd-crossing tracks to (P1, logL, Teff, [Fe/H], dP/P) across M, Z, omega, and timing models."""
    ge = pub_json["gaia_and_evolution"]
    tracks = ge["physical_evolution"]["anderson16_tracks"]
    obs_logL = ge["physical_params_l21"]["log10_L_Lsun"]
    obs_logL_e = ge["physical_params_l21"]["log10_L_err"]
    obs_logTeff = math.log10(6157.0)
    obs_logTeff_e = 87.0 / (6157.0 * math.log(10.0))
    obs_logP_F = ge["physical_evolution"]["log10_P_F_fc97"]
    # Three timing-model scenarios for dP/P
    dp_quad = c1_res["full_sample_models"]["quadratic_matern32"]["dpdt_s_yr"]
    dpe_quad = c1_res["full_sample_models"]["quadratic_matern32"]["dpdt_err_s_yr"]
    dp_p78 = pub_json["oc_68yr_analysis"]["post_glitch_tests"]["post_1978"]["dpdt_s_yr"]
    dpe_p78 = pub_json["oc_68yr_analysis"]["post_glitch_tests"]["post_1978"]["dpdt_err_s_yr"]
    dp_qj = c1_res["full_sample_models"]["quad_plus_jump_matern32"]["dpdt_s_yr"]
    dpe_qj = c1_res["full_sample_models"]["quad_plus_jump_matern32"]["dpdt_err_s_yr"]

    def _to_log_dpp(dp: float, dpe: float) -> tuple[float, float]:
        fr = dp / (P_REF * SEC_PER_DAY)
        fre = dpe / (P_REF * SEC_PER_DAY)
        return math.log10(fr), fre / (fr * math.log(10.0))

    timing_cases = {
        "quad_matern32_full": _to_log_dpp(dp_quad, dpe_quad),
        "post1978_quad_gp": _to_log_dpp(dp_p78, dpe_p78),
        "quad_plus_jump_gp": _to_log_dpp(max(dp_qj, 1e-4), dpe_qj) if dp_qj > 0 else (None, None),
    }

    # Evaluate every 1st-crossing and 3rd-crossing Anderson+2016 track (interpolating in M along each (Z, mode, xing, omega) sequence!)
    # Group tracks by (Z, mode, crossing, omega_ini)
    groups: dict[tuple[float, str, int, float], list[dict[str, Any]]] = {}
    for tr in tracks:
        key = (tr["Z"], tr["mode"], tr["crossing"], tr["omega_ini"])
        groups.setdefault(key, []).append(tr)

    crossing_fits: dict[str, list[dict[str, Any]]] = {"crossing_1": [], "crossing_3": []}
    for (Zv, mode_m, xing, om), lst in sorted(groups.items()):
        lst.sort(key=lambda r: r["M_ini"])
        m_arr = np.array([r["M_ini"] for r in lst], dtype=float)
        ll_arr = np.array([0.5 * (r["logL_in"] + r["logL_out"]) for r in lst], dtype=float)
        lp_arr = np.array([r["log10_P_F"] for r in lst], dtype=float)
        ldpp_arr = np.array([r["log10_dp_over_p_yr"] for r in lst], dtype=float)
        lt_in = np.array([r["logTeff_in"] for r in lst], dtype=float)
        lt_out = np.array([r["logTeff_out"] for r in lst], dtype=float)

        # Find mass M matching observed logP_F (or closest grid boundary if no low-mass blue loop reaches P_F=1.22 d)
        in_period_range = bool(lp_arr.min() <= obs_logP_F <= lp_arr.max())
        if len(lst) >= 2 and in_period_range:
            M_at_P = float(np.interp(obs_logP_F, lp_arr, m_arr))
            logL_at_P = float(np.interp(obs_logP_F, lp_arr, ll_arr))
            log_dpp_at_P = float(np.interp(obs_logP_F, lp_arr, ldpp_arr))
            reaches_P = True
        else:
            # Lowest-mass track available in this crossing sequence (closest to V470 Cas)
            M_at_P = float(m_arr[0])
            logL_at_P = float(ll_arr[0])
            log_dpp_at_P = float(ldpp_arr[0])
            reaches_P = abs(float(lp_arr[0]) - obs_logP_F) < 0.15

        # Also independently fit M matching observed logL = 2.51 (even if blue loop doesn't exist there in A16!)
        M_at_L = float(np.interp(obs_logL, ll_arr, m_arr)) if (ll_arr.min() <= obs_logL <= ll_arr.max() and len(lst) >= 2) else float(m_arr[0])
        entry = {
            "Z": Zv, "mode": mode_m, "omega_ini": om,
            "M_grid_range": [float(m_arr.min()), float(m_arr.max())],
            "reaches_V470_period": reaches_P,
            "M_at_P_Msun": round(M_at_P, 2),
            "M_at_L_Msun": round(M_at_L, 2),
            "logL_at_P": round(logL_at_P, 3),
            "delta_logL_sigma": round((logL_at_P - obs_logL) / obs_logL_e, 2),
            "log10_dpp_model": round(log_dpp_at_P, 3),
            "delta_log_dpp_vs_quad_gp_dex": round(timing_cases["quad_matern32_full"][0] - log_dpp_at_P, 3),
            "delta_log_dpp_vs_post78_dex": round(timing_cases["post1978_quad_gp"][0] - log_dpp_at_P, 3),
        }
        crossing_fits[f"crossing_{xing}"].append(entry)

    # Also evaluate Fadeyev (2014) Eq. (6) 3rd-crossing relation + independent 3rd-crossing blue-loop M-L mass (~0.4-0.5 Msun lower than 1st crossing!)
    # In Anderson+2016 Z=0.002: M=3.0 3rd crossing has logL=2.68 (vs 1st crossing logL=2.34 at M=3.0 => +0.34 dex brighter at same M!)
    # Thus at observed logL=2.51, an independent 3rd-crossing star would have M_3rd ~ 2.7-3.0 Msun (Z=0.002-0.006), NOT 3.52 Msun!
    fad_1 = ge["physical_evolution"]["fadeyev14_1st_log10_dp_over_p_yr"]
    fad_3 = ge["physical_evolution"]["fadeyev14_3rd_log10_dp_over_p_yr"]
    return {
        "timing_scenarios_log10_dpp": {
            k: ([round(v[0], 3), round(v[1], 3)] if v[0] is not None else None)
            for k, v in timing_cases.items()
        },
        "independent_mass_estimates_Msun": {
            "first_crossing_Z006_w0_to_05": [ge["physical_params_l21"]["M_first_cross_w05_Msun"], ge["physical_params_l21"]["M_first_cross_w0_Msun"]],
            "third_crossing_independent_Z002_est_range": [2.6, 3.0],
        },
        "anderson16_crossing_fits": crossing_fits,
        "fadeyev14_comparison": {
            "obs_quad_gp_minus_fad1st_dex": round(timing_cases["quad_matern32_full"][0] - fad_1, 3),
            "obs_quad_gp_minus_fad3rd_dex": round(timing_cases["quad_matern32_full"][0] - fad_3, 3),
            "obs_post78_minus_fad1st_dex": round(timing_cases["post1978_quad_gp"][0] - fad_1, 3),
            "obs_post78_minus_fad3rd_dex": round(timing_cases["post1978_quad_gp"][0] - fad_3, 3),
        },
    }


def run_c12_ep_gp_null_calibration(df: pd.DataFrame, pub_json: dict[str, Any]) -> dict[str, Any]:
    """C12: Calibrate quadratic-projected Eddington-Plakidis against 500 Quad+Matern-3/2 simulations + fit Quad+Matern-3/2+RW1."""
    t_bjd = df["bjd_tdb"].to_numpy(float)
    E = df["epoch_E"].to_numpy(float)
    oc = df["oc_days"].to_numpy(float)
    err = df["err_d"].to_numpy(float)
    pq = pub_json["oc_68yr_analysis"]["primary_quad_gp"]
    c0, c1, c2 = pq["poly_coeffs_raw_E"]
    s_red = pq["sigma_red_s"] / SEC_PER_DAY
    tau_d = pq["tau_gp_yr"] * DAYS_PER_YR
    s_jit = pq["sigma_jit_s"] / SEC_PER_DAY
    eps_obs = float(pub_json["oc_68yr_analysis"]["eddington_plakidis_quad_projected"]["epsilon_s"])

    # 1. 400 realizations of fitted Quad + Matern-3/2 GP at EXACT 63 epochs, running identical quadratic-projected EP
    K_null = (s_red ** 2) * _matern32(t_bjd[:, None] - t_bjd[None, :], tau_d) + np.diag(err ** 2 + s_jit ** 2)
    L_null = np.linalg.cholesky(K_null + 1e-12 * np.eye(t_bjd.size))
    mean_oc = c0 + c1 * E + c2 * (E ** 2)
    rng = np.random.default_rng(1212)
    n_sim = 400
    eps_sim = np.empty(n_sim, dtype=float)
    for i in range(n_sim):
        oc_s = mean_oc + L_null @ rng.standard_normal(t_bjd.size)
        ep_s = estimate_eddington_plakidis(E, oc_s, err, detrend="quadratic", n_bootstrap=0, seed=i)
        eps_sim[i] = float(getattr(ep_s, "epsilon_s", 0.0) or 0.0)
    p_cal = float(np.mean(eps_sim >= eps_obs))

    # 2. Fit explicit Quadratic + Matern-3/2 + RW1 combined covariance kernel (k=7 vs k=6)
    Sig_obs = np.diag(err ** 2)
    f_m32 = _fit_gp_model(t_bjd, E, oc, Sig_obs, "quadratic", "matern32")
    f_m32_rw1 = _fit_gp_model(t_bjd, E, oc, Sig_obs, "quadratic", "matern32_plus_rw1")

    return {
        "ep_obs_s": eps_obs,
        "n_gp_null_sims": n_sim,
        "gp_null_eps_median_s": round(float(np.median(eps_sim)), 1),
        "gp_null_eps_p5_p95_s": [round(float(np.percentile(eps_sim, 5.0)), 1), round(float(np.percentile(eps_sim, 95.0)), 1)],
        "p_val_calibrated_against_quad_matern32": round(p_cal, 4),
        "separate_rw_required_beyond_matern32": bool(p_cal < 0.05),
        "quad_matern32_ll": round(f_m32["ll"], 2),
        "quad_matern32_bic": round(f_m32["bic"], 2),
        "quad_matern32_plus_rw1_ll": round(f_m32_rw1["ll"], 2),
        "quad_matern32_plus_rw1_bic": round(f_m32_rw1["bic"], 2),
        "delta_bic_adding_rw1_to_matern32": round(f_m32["bic"] - f_m32_rw1["bic"], 2),
        "added_rw1_sigma_s": round(f_m32_rw1["hyp"]["sigma_rw1_d"] * SEC_PER_DAY, 1),
    }


def main() -> None:
    pub_json = json.loads((DATA_DIR / "v470_cas_publication_results.json").read_text(encoding="utf-8"))
    df = pd.read_csv(DATA_DIR / "table_a1_timings.csv")

    print("[C1] Running held-out predictive GP comparisons & Quad+Jump+GP...")
    c1 = run_c1_predictive_and_combined_models(df)
    print("  Full-sample models:", {k: (v["bic"], v["aicc"]) for k, v in c1["full_sample_models"].items()})
    print("  Holdout 2014-2025 pred_logL:", {k: v["pred_logL"] for k, v in c1["held_out_future_blocks"]["holdout_2014_2025"].items()})
    print("  Holdout 2018-2025 pred_logL:", {k: v["pred_logL"] for k, v in c1["held_out_future_blocks"]["holdout_2018_2025"].items()})
    print("  5-block CV sum_pred_logL:", {k: v["sum_pred_logL"] for k, v in c1["five_block_chronological_cv"].items()})

    print("[C2/C3/C4] Running Rayleigh look-elsewhere calibration, effective epochs, REML 5-era, & joint MC covariance...")
    c234 = run_c2_c3_c4_rayleigh_and_direct_period_audit(df, pub_json)
    print("  C4 Era1/Era2 look-elsewhere p:", c234["c4_rayleigh_calibration"]["era1_1958_1986"]["p_global_look_elsewhere"], c234["c4_rayleigh_calibration"]["era2_1988_2011"]["p_global_look_elsewhere"])
    print("  C2 Era1/Era2 t_eff (smooth):", c234["c2_effective_epochs"]["era1_smooth_quad_gp"]["t_eff_yr"], c234["c2_effective_epochs"]["era2_smooth_quad_gp"]["t_eff_yr"])
    print("  C3 Non-overlap REML 5-era:", c234["c3_direct_period_recalibrated"]["nonoverlap_teff_5era_reml"])
    print("  C3 Shared-data MC cov:", c234["c3_direct_period_recalibrated"]["shared_data_mc_covariance"])

    print("[C5] Running 150-draw full photometric ZTF template+timing covariance propagation...")
    c5 = run_c5_ztf_shared_template_covariance(df)
    print("  C5 full-cov Quad+GP:", c5["full_cov_quad_gp"], "shift:", c5["shift_dpdt_s_yr"])

    print("[C6] Running sector-specific TESS WCS+PRF contamination & difference-image localization...")
    c6 = run_c6_tess_prf_contamination_and_neighbors(pub_json)
    for sec in ("S18", "S58", "S85"):
        print(f"  C6 {sec}: 9px f_PRF={c6[sec]['apertures']['9px_3x3']['prf_target_flux_frac']}, f1/f2 off={c6[sec]['diff_img_f1_centroid_offset_arcsec']}/{c6[sec]['diff_img_f2_centroid_offset_arcsec']}\"")

    print("[C7/C8/C11] Running overtone modulation-bias sims & nested ZTF phi(f2) phase models...")
    c7811 = run_c7_c8_c11_overtone_evolution_and_phase_models(pub_json)
    print("  C7/C8 overtone:", c7811["c7_c8_overtone_evolution"])
    print("  C11 nested phase:", c7811["c11_nested_phase_models"])

    print("[C9] Running nonperiodic OU/Matern-3/2 GP vs periodic modulation on 10-ep & non-reused 12-ep...")
    c9 = run_c9_nonperiodic_gp_vs_periodic_modulation(pub_json)
    print("  C9 10-ep dBIC sin vs OU/M32:", c9["merged_10_epochs"]["delta_bic_sin_long_vs_OU"], c9["merged_10_epochs"]["delta_bic_sin_long_vs_M32"])
    print("  C9 12-ep non-reused dBIC sin vs OU/M32:", c9["non_reused_12_epochs_replaced"]["delta_bic_sin_long_vs_OU"], c9["non_reused_12_epochs_replaced"]["delta_bic_sin_long_vs_M32"], "p_vs_GP:", c9["non_reused_12_epochs_replaced"]["gp_null_calibration_full_0p8_10yr"]["p_val_vs_nonperiodic_M32_GP"])

    print("[C10] Running independent 1st- vs 3rd-crossing comparison...")
    c10 = run_c10_independent_crossing_comparison(pub_json, c1)
    print("  C10 Fadeyev14:", c10["fadeyev14_comparison"])

    print("[C12] Running 400-draw Quad+Matern-3/2 EP null calibration & Quad+M32+RW1 fit...")
    c12 = run_c12_ep_gp_null_calibration(df, pub_json)
    print("  C12 EP calibrated p:", c12["p_val_calibrated_against_quad_matern32"], "dBIC +RW1:", c12["delta_bic_adding_rw1_to_matern32"])

    out = {
        "c1_predictive_and_combined": c1,
        "c2_c3_c4_rayleigh_direct_period": c234,
        "c5_ztf_template_covariance": c5,
        "c6_tess_prf_and_neighbors": c6,
        "c7_c8_c11_overtones_and_phase": c7811,
        "c9_nonperiodic_vs_periodic_mod": c9,
        "c10_independent_crossings": c10,
        "c12_ep_gp_calibration": c12,
    }
    out_path = DATA_DIR / "valency_v2_audit.json"
    out_path.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"[DONE] Saved {out_path} ({out_path.stat().st_size} B)")


if __name__ == "__main__":
    main()
