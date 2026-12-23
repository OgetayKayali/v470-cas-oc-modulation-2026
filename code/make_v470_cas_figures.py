"""Generate four publication-grade 300-DPI figures (PDF + PNG) for Paper 1: V470 Cas.

Author: Ogetay Kayali (Michigan Technological University, Physics Department;
        ORCID: 0000-0001-5462-7106)
"""
from __future__ import annotations

import json
import math
from pathlib import Path
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.gridspec as gridspec
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(REPO_ROOT))

from photometry_app.core.barycentric_time import gaia_tcb_to_bjd_tdb, hjd_utc_to_bjd_tdb

SUB_DIR = REPO_ROOT / "discovery_results" / "oc_survey" / "paper1_v470_cas_submission"
RAW_DIR = SUB_DIR / "raw_data"
DATA_DIR = SUB_DIR / "data"
FIG_DIR = SUB_DIR / "figures"
FIG_DIR.mkdir(parents=True, exist_ok=True)
STAGED = REPO_ROOT / "discovery_results" / "oc_survey" / "staged"

RA_DEG, DEC_DEG = 23.07570954, 56.49941526
T0_REF, P_REF = 2447939.56752, 0.87446705
BJD_J2000, DAYS_PER_YR = 2451545.0, 365.25

plt.rcParams.update(
    {
        "font.family": "serif",
        "font.serif": ["DejaVu Serif"],
        "mathtext.fontset": "stix",
        "font.size": 9.0,
        "axes.labelsize": 9.5,
        "axes.titlesize": 9.8,
        "legend.fontsize": 7.8,
        "xtick.labelsize": 8.3,
        "ytick.labelsize": 8.3,
        "axes.linewidth": 0.9,
        "xtick.direction": "in",
        "ytick.direction": "in",
        "xtick.top": True,
        "ytick.right": True,
        "savefig.dpi": 300,
    }
)


def _bin_phase(ph: np.ndarray, y: np.ndarray, n_bins: int = 60) -> tuple[np.ndarray, np.ndarray]:
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    bx, by = [], []
    for i in range(n_bins):
        sel = (ph >= edges[i]) & (ph < edges[i + 1])
        if sel.sum() >= 3:
            bx.append(0.5 * (edges[i] + edges[i + 1]))
            by.append(float(np.median(y[sel])))
    return np.array(bx), np.array(by)


def _fit_components(t: np.ndarray, m: np.ndarray, P1: float, P2: float, include_trend: bool = True):
    t0 = float(np.median(t))
    dt = t - t0
    span = max(float(np.ptp(dt)), 1.0)
    f1, f2 = 1.0 / P1, 1.0 / P2
    freqs = [f1, 2 * f1, 3 * f1, 4 * f1, f2, 2 * f2, f1 + f2, f2 - f1, 2 * f1 + f2]
    cols = [np.ones_like(dt)]
    if include_trend:
        cols.append(dt / span)
    off = len(cols)
    for fr in freqs:
        cols.append(np.cos(2 * math.pi * fr * dt))
        cols.append(np.sin(2 * math.pi * fr * dt))
    X = np.column_stack(cols)
    b = np.linalg.lstsq(X, m, rcond=None)[0]
    # 1O component (harmonics 1..4)
    y_1o = X[:, off : off + 8] @ b[off : off + 8]
    # 2O + combinations
    y_2o_comb = X[:, off + 8 :] @ b[off + 8 :]
    y_trend = X[:, :off] @ b[:off]
    # Find 1O max phase (min mag)
    pg = np.linspace(0, 1, 2000, endpoint=False)
    m1 = np.zeros_like(pg)
    for k in range(1, 5):
        m1 += b[off + 2 * (k - 1)] * np.cos(2 * math.pi * k * pg) + b[off + 2 * (k - 1) + 1] * np.sin(2 * math.pi * k * pg)
    ph1_max = float(pg[int(np.argmin(m1))])
    ph1 = ((dt / P1) - ph1_max) % 1.0
    # Find 2O max phase (min mag)
    m2 = b[off + 8] * np.cos(2 * math.pi * pg) + b[off + 9] * np.sin(2 * math.pi * pg)
    ph2_max = float(pg[int(np.argmin(m2))])
    ph2 = ((dt / P2) - ph2_max) % 1.0
    return ph1, m - y_trend - y_2o_comb, ph2, m - y_trend - y_1o, b, off


def make_fig1(res: dict) -> None:
    """Fig 1: Raw TESScut S18 rescue vs QLP spline trap, multi-band 1O curve, and S18/S58/S85 2O curves."""
    fig = plt.figure(figsize=(11.0, 3.6))
    gs = gridspec.GridSpec(1, 3, width_ratios=[1.05, 1.05, 1.05], wspace=0.33)

    # Load raw TESScut LCs + QLP S18 + ZTF g
    s18 = pd.read_csv(DATA_DIR / "tess_raw_s18.csv")
    s58 = pd.read_csv(DATA_DIR / "tess_raw_s58.csv")
    s85 = pd.read_csv(DATA_DIR / "tess_raw_s85.csv")
    qlp = pd.read_csv(STAGED / "tess" / "V470_Cas.csv")
    qlp18 = qlp[qlp["bjd_tdb"] < 2459000]
    ztf = pd.read_csv(STAGED / "ztf" / "V470_Cas.csv")
    ztf = ztf[ztf["catflags"] == 0]
    tz = hjd_utc_to_bjd_tdb(ztf["hjd"].to_numpy(float), RA_DEG, DEC_DEG)
    mz = ztf["mag"].to_numpy(float)

    # Panel A: QLP S18 spline crushing vs Raw TESScut S18 recovery
    ax = fig.add_subplot(gs[0])
    ph_r18, y1_r18, ph2_18, y2_18, _, _ = _fit_components(s18["bjd_tdb"].to_numpy(), s18["rel_mag"].to_numpy(), 0.874565, 0.702223)
    # Phase QLP S18 on exact same ephemeris
    t0_18 = float(np.median(s18["bjd_tdb"].to_numpy()))
    ph_q18 = ((qlp18["bjd_tdb"].to_numpy() - t0_18) / 0.874565) % 1.0
    bx_r, by_r = _bin_phase(ph_r18, y1_r18, 45)
    bx_q, by_q = _bin_phase(ph_q18, qlp18["mag_rel"].to_numpy() - float(np.median(qlp18["mag_rel"])), 45)
    ax.scatter(ph_r18, y1_r18, s=5, alpha=0.25, color="#0072B2", rasterized=True)
    ax.plot(bx_r, by_r, "-", lw=2.0, color="#0072B2", label=r"Raw TESScut S18 ($A_1=123.5$ mmag)")
    ax.plot(bx_q, by_q, "--", lw=1.8, color="#D55E00", label=r"QLP S18 spline ($A_1=0.35$ mmag, $354\times$ crushed!)")
    ax.invert_yaxis()
    ax.set_xlim(0, 1)
    ax.set_ylim(0.24, -0.26)
    ax.set_xlabel(r"1O Pulsation Phase ($P_1 = 0.87457\;\mathrm{d}$)")
    ax.set_ylabel("Relative Magnitude (mag)")
    ax.set_title("(a) TESS S18 Raw FFI Rescue vs. QLP Trap")
    ax.legend(loc="lower right", frameon=True, framealpha=0.92)
    ax.grid(alpha=0.25, ls=":")

    # Panel B: Multi-band beat-cleaned 1O folded profiles (ZTF g, Gaia G, Raw TESS S18/S58/S85)
    ax2 = fig.add_subplot(gs[1])
    ph_z, y1_z, _, _, _, _ = _fit_components(tz, mz, 0.8745627, 0.7022226, include_trend=False)
    ep = pd.read_csv(RAW_DIR / "gaia_dr3_epoch_photometry.csv")
    sub_g = ep[ep["variability_flag_g_reject"].astype(str).str.lower() != "true"]
    tg = gaia_tcb_to_bjd_tdb(pd.to_numeric(sub_g["g_transit_time"], errors="coerce").to_numpy(float) + 2455197.5)
    mg = pd.to_numeric(sub_g["g_transit_mag"], errors="coerce").to_numpy(float)
    ok = np.isfinite(tg) & np.isfinite(mg)
    ph_g, y1_g, _, _, _, _ = _fit_components(tg[ok], mg[ok], 0.8745201, 0.7021488, include_trend=False)

    ph_58, y1_58, ph2_58, y2_58, _, _ = _fit_components(s58["bjd_tdb"].to_numpy(), s58["rel_mag"].to_numpy(), 0.8745824, 0.702223)
    ph_85, y1_85, ph2_85, y2_85, _, _ = _fit_components(s85["bjd_tdb"].to_numpy(), s85["rel_mag"].to_numpy(), 0.8745824, 0.702223)

    ax2.scatter(ph_z, y1_z, s=7, alpha=0.30, color="#6A3D9A", label=r"ZTF $g$ ($A_1=258.7$ mmag)")
    ax2.scatter(ph_g, y1_g, s=14, alpha=0.70, color="#E69F00", marker="^", label=r"Gaia $G$ ($A_1=171.6$ mmag)")
    bx58, by58 = _bin_phase(ph_58, y1_58, 60)
    bx85, by85 = _bin_phase(ph_85, y1_85, 60)
    ax2.plot(bx58, by58, "-", lw=2.0, color="#009E73", label=r"Raw TESS S58 ($A_1=121.4$ mmag)")
    ax2.plot(bx85, by85, "--", lw=1.8, color="#0072B2", label=r"Raw TESS S85 ($A_1=122.1$ mmag)")
    ax2.invert_yaxis()
    ax2.set_xlim(0, 1)
    ax2.set_ylim(0.36, -0.44)
    ax2.set_xlabel(r"1O Pulsation Phase ($\phi_1$)")
    ax2.set_ylabel("Beat-Cleaned Relative Mag")
    ax2.set_title("(b) Multi-Band Beat-Cleaned 1O Profiles")
    ax2.legend(loc="lower right", frameon=True, framealpha=0.92, fontsize=7.2)
    ax2.grid(alpha=0.25, ls=":")

    # Panel C: 1O-pre-whitened 2O curves directly comparing S18 -> S58 -> S85!
    ax3 = fig.add_subplot(gs[2])
    for lbl, ph2, y2, col, ls in [
        (r"S18 (2019.9): $A_2=23.7$ mmag", ph2_18, y2_18, "#E69F00", "-."),
        (r"S58 (2022.9): $A_2=29.3$ mmag (+25%)", ph2_58, y2_58, "#009E73", "-"),
        (r"S85 (2024.9): $A_2=14.9$ mmag ($-$49%!)", ph2_85, y2_85, "#D55E00", "--"),
    ]:
        bx, by = _bin_phase(ph2, y2 * 1000.0, 45)
        ax3.plot(bx, by, ls=ls, lw=2.1, color=col, label=lbl)
    ax3.invert_yaxis()
    ax3.set_xlim(0, 1)
    ax3.set_ylim(42, -45)
    ax3.set_xlabel(r"2O Pulsation Phase ($P_2 = 0.70222\;\mathrm{d}$)")
    ax3.set_ylabel("Pre-Whitened 2O Signal (mmag)")
    ax3.set_title("(c) Raw TESS 2O Surge & Collapse")
    ax3.legend(loc="lower right", frameon=True, framealpha=0.92, fontsize=7.3)
    ax3.grid(alpha=0.25, ls=":")

    for ext in ("pdf", "png"):
        fig.savefig(FIG_DIR / f"fig1_tess_raw_vs_qlp_and_beat.{ext}", bbox_inches="tight")
    plt.close(fig)


def make_fig2(res: dict) -> None:
    """Fig 2: 12-year cross-observatory cyclic 2O modulation, ZTF phi(f2) phase wave, and raw TESS spectra."""
    fig = plt.figure(figsize=(10.6, 6.2))
    gs = gridspec.GridSpec(2, 2, height_ratios=[1.15, 1.0], hspace=0.34, wspace=0.26)

    mod_df = pd.read_csv(DATA_DIR / "table_a2_mode_modulation.csv")
    cfit = res["mode_modulation"]["cyclic_modulation_fit"]

    # Panel A (top full width): 2013.5-2027.5 A(f2)/A(f1) cyclic modulation across 4 independent observatories!
    ax = fig.add_subplot(gs[0, :])
    t_grid = np.linspace(2013.5, 2027.5, 600)
    # Reconstruct exact best sinusoid on precision data
    prec = mod_df[mod_df["precision_era"] == True]
    tp = prec["mid_yr"].to_numpy(float)
    yp = prec["A2_over_A1"].to_numpy(float)
    ep = np.maximum(prec["A2_over_A1_err"].to_numpy(float), 0.008)
    wp = 1.0 / ep
    pm = cfit["best_P_mod_yr"]
    Xm = np.column_stack([np.ones_like(tp), np.cos(2 * math.pi * tp / pm), np.sin(2 * math.pi * tp / pm)])
    bm = np.linalg.lstsq(Xm * wp[:, None], yp * wp, rcond=None)[0]
    y_sin = bm[0] + bm[1] * np.cos(2 * math.pi * t_grid / pm) + bm[2] * np.sin(2 * math.pi * t_grid / pm)

    ax.axvspan(2025.8, 2027.5, color="#FEF3C7", alpha=0.45, label="2026–2027 Forecast Window")
    ax.plot(t_grid, y_sin, "-", lw=1.9, color="#1E3A5F", alpha=0.85,
            label=rf"Cyclic Modulation ($P_{{\mathrm{{mod}}}}={pm:.2f}\;\mathrm{{yr}}$, $\Delta\chi^2={cfit['delta_chi2_sin_vs_linear']:.0f}$ vs. linear)")
    ax.axhline(cfit["mean_ratio"], color="#94A3B8", ls=":", lw=1.0)

    styles = {
        "Tien Shan CCD (KK16)": ("s", "#334155", 6.5, "Khruslov & Kusakin (2016) CCD $V$"),
        "Gaia": ("^", "#E69F00", 7.5, r"ESA Gaia DR3 $G$ (2014.7–2017.4)"),
        "ZTF": ("o", "#6A3D9A", 6.0, r"ZTF $g$ seasonal (2018.4–2025.8)"),
        "TESS": ("D", "#009E73", 7.2, r"Raw TESScut 9-px (S18, S58, S85)"),
    }
    plotted = set()
    for _, r in mod_df[mod_df["mid_yr"] >= 2013.0].iterrows():
        src = str(r["source"])
        if "Tien Shan" in src:
            key = "Tien Shan CCD (KK16)"
        elif "Gaia" in src:
            key = "Gaia"
        elif "ZTF" in src:
            key = "ZTF"
        else:
            key = "TESS"
        mk, col, ms, lab = styles[key]
        # Skip ultra-uncertain 2025.7 N=25 point from cluttering y-range (plot as open circle with small errorbar cap)
        err_v = float(r["A2_over_A1_err"])
        if err_v > 0.10:
            ax.scatter([r["mid_yr"]], [r["A2_over_A1"]], marker="o", s=30, facecolors="none", edgecolors=col, lw=1.2, zorder=4)
            ax.annotate("2025.7 (N=25)", (r["mid_yr"], r["A2_over_A1"]), xytext=(-18, -14), textcoords="offset points", fontsize=7.0, color=col)
            continue
        ax.errorbar(
            r["mid_yr"], r["A2_over_A1"], yerr=err_v,
            fmt=mk, color=col, ms=ms, capsize=2.8, elinewidth=1.2,
            markeredgecolor="white", markeredgewidth=0.5,
            label=(lab if key not in plotted else None), zorder=5 if key == "TESS" else 4,
        )
        plotted.add(key)

    # Annotate exact ZTF vs TESS contemporaneous lockstep
    ax.annotate("S18 / ZTF\n(0.14σ)", (2019.87, 0.192), xytext=(12, 14), textcoords="offset points",
                fontsize=7.3, color="#0F766E", arrowprops=dict(arrowstyle="->", color="#0F766E", lw=0.8))
    ax.annotate("S58 / ZTF Peak\n(0.35σ)", (2022.87, 0.241), xytext=(14, 6), textcoords="offset points",
                fontsize=7.3, color="#0F766E", arrowprops=dict(arrowstyle="->", color="#0F766E", lw=0.8))
    ax.annotate("S85 / ZTF Trough\n(−49%, 0.58σ)", (2024.85, 0.122), xytext=(-58, -26), textcoords="offset points",
                fontsize=7.3, color="#B91C1C", arrowprops=dict(arrowstyle="->", color="#B91C1C", lw=0.8))
    ax.set_xlim(2013.6, 2027.4)
    ax.set_ylim(0.05, 0.348)
    ax.set_xlabel("Observation Year (BJD$_{\\mathrm{TDB}}$)")
    ax.set_ylabel(r"Mode Amplitude Ratio $A(f_2)\,/\,A(f_1)$")
    ax.set_title("(a) Multi-Observatory Cyclic 2O/1O Amplitude Modulation (Khruslov CCD · Gaia DR3 · ZTF $g$ · Raw TESS)")
    ax.legend(loc="upper left", ncol=2, frameon=True, framealpha=0.94, fontsize=7.3)
    ax.grid(alpha=0.25, ls=":")

    # Panel B (bottom left): ZTF g phase modulation phi(f2, t) AND anti-correlated A(f1)
    ax2 = fig.add_subplot(gs[1, 0])
    zseas = res["mode_modulation"]["ztf_seasons"]
    zy = np.array([z["mid_yr"] for z in zseas if z["n_pts"] >= 40])
    zp2 = np.array([z["phi_f2_rad"] for z in zseas if z["n_pts"] >= 40])
    zp2_e = np.array([z["phi_f2_err_rad"] for z in zseas if z["n_pts"] >= 40])
    za1 = np.array([z["A_f1_mmag"] for z in zseas if z["n_pts"] >= 40])
    za1_e = np.array([z["A_f1_err_mmag"] for z in zseas if z["n_pts"] >= 40])
    ax2.errorbar(zy, zp2, yerr=zp2_e, fmt="o-", color="#6A3D9A", lw=1.6, ms=5.5, capsize=2.5, label=r"2O Phase $\phi(f_2)$ (ZTF $g$)")
    ax2.set_xlabel("Year (BJD$_{\\mathrm{TDB}}$)")
    ax2.set_ylabel(r"2O Phase $\phi(f_2)$ (rad)", color="#6A3D9A")
    ax2.tick_params(axis="y", labelcolor="#6A3D9A")
    ax2.set_ylim(-2.65, -1.45)
    ax2.grid(alpha=0.25, ls=":")
    ax2b = ax2.twinx()
    ax2b.errorbar(zy, za1, yerr=za1_e, fmt="s--", color="#D55E00", lw=1.2, ms=4.8, capsize=2.0, alpha=0.85, label=r"1O Amp $A(f_1)$ (mmag)")
    ax2b.set_ylabel(r"1O Amplitude $A(f_1)$ (mmag)", color="#D55E00")
    ax2b.tick_params(axis="y", labelcolor="#D55E00")
    ax2b.set_ylim(246, 268)
    ax2.set_title(r"(b) Coherent 2O Phase Wave ($\sim 0.65$ rad) & $A(f_1)$")
    h1, l1 = ax2.get_legend_handles_labels()
    h2, l2 = ax2b.get_legend_handles_labels()
    ax2.legend(h1 + h2, l1 + l2, loc="lower left", frameon=True, framealpha=0.92, fontsize=7.2)

    # Panel C (bottom right): Direct Raw-TESS 9-px Bar Comparison of A(f1)/5, A(f2), A(f1+f2), A(f2-f1) across S18/S58/S85!
    ax3 = fig.add_subplot(gs[1, 1])
    cats = [r"$A(f_1)/5$", r"$A(f_2)$", r"$A(f_1{+}f_2)$", r"$A(f_2{-}f_1)$"]
    x = np.arange(len(cats))
    w = 0.25
    for idx_s, (sec, col, lab) in enumerate([("S18", "#E69F00", "S18 (2019.9)"), ("S58", "#009E73", "S58 (2022.9)"), ("S85", "#D55E00", "S85 (2024.9)")]):
        a9 = res["tess_raw_ffi"]["sectors"][sec]["apertures"]["9px_3x3"]
        vals = [a9["A_f1_mmag"] / 5.0, a9["A_f2_mmag"], a9["A_f1_plus_f2_mmag"], a9["A_f2_minus_f1_mmag"]]
        errs = [a9["A_f1_err_mmag"] / 5.0, a9["A_f2_err_mmag"], a9["A_f1_plus_f2_err_mmag"], a9["A_f2_minus_f1_err_mmag"]]
        ax3.bar(x + (idx_s - 1) * w, vals, width=w, yerr=errs, capsize=2.2, color=col, alpha=0.88, edgecolor="#1E293B", lw=0.6, label=lab)
    ax3.set_xticks(x)
    ax3.set_xticklabels(cats)
    ax3.set_ylabel("Raw TESS 9-px Amplitude (mmag)")
    ax3.set_ylim(0, 35.5)
    ax3.set_title("(c) Lockstep 2O & Combination-Mode Shift (Raw TESS)")
    ax3.legend(loc="upper right", frameon=True, framealpha=0.92, fontsize=7.4)
    ax3.grid(axis="y", alpha=0.25, ls=":")

    for ext in ("pdf", "png"):
        fig.savefig(FIG_DIR / f"fig2_cyclic_2o_modulation.{ext}", bbox_inches="tight")
    plt.close(fig)


def make_fig3(res: dict) -> None:
    """Fig 3: 67.7-yr 6-archive O-C parabola, cycle-free 5-era P1(t), and 1st vs 3rd crossing comparison."""
    fig = plt.figure(figsize=(11.2, 3.9))
    gs = gridspec.GridSpec(1, 3, width_ratios=[1.22, 1.05, 1.03], wspace=0.34)

    df = pd.read_csv(DATA_DIR / "table_a1_timings.csv")
    oc = res["oc_68yr_analysis"]
    cq = oc["quad_coeffs"]

    # Panel A: 67.7-year 6-archive O-C parabola
    ax = fig.add_subplot(gs[0])
    E_grid = np.linspace(df["epoch_E"].min() - 400, 15600, 500)
    t_grid = T0_REF + E_grid * P_REF
    yr_grid = 2000.0 + (t_grid - BJD_J2000) / DAYS_PER_YR
    oc_grid_hr = (cq[0] + cq[1] * E_grid + cq[2] * E_grid ** 2) * 24.0
    ax.plot(yr_grid, oc_grid_hr, "-", lw=2.0, color="#1E3A5F",
            label=rf"Quad+GP ($\dot{{P}}_1=+{oc['bootstrap_500']['dpdt_s_yr']['median']:.3f}\;\mathrm{{s\,yr^{{-1}}}}$)")

    src_styles = {
        "BAV": ("o", "#475569", 4.0, "BAVD R14 (N=42)"),
        "KK16": ("s", "#D55E00", 5.5, "KK16 NSVS/WASP/CCD (3)"),
        "Gaia_DR3": ("^", "#E69F00", 6.2, "Gaia DR3 G (2)"),
        "ZTF": ("D", "#6A3D9A", 4.6, "ZTF g (10)"),
        "TESS_raw": ("*", "#009E73", 8.5, "Raw TESS S18/58/85 (6)"),
    }
    for src, (mk, col, ms, lab) in src_styles.items():
        sub = df[df["source"] == src]
        ax.errorbar(
            sub["year"], sub["oc_hours"], yerr=sub["err_d"] * 24.0,
            fmt=mk, color=col, ms=ms, capsize=1.5, elinewidth=0.9,
            markeredgecolor="white", markeredgewidth=0.3, label=lab, zorder=5 if src != "BAV" else 3,
        )
    ax.set_xlim(1955, 2029)
    ax.set_ylim(-11.5, 21.5)
    ax.set_xlabel("Year (BJD$_{\\mathrm{TDB}}$)")
    ax.set_ylabel("O − C (hours)")
    ax.set_title(r"(a) 67.7-yr O−C ($\Delta\mathrm{BIC}_{\mathrm{Det|GP}}=+17.0$)")
    ax.legend(loc="upper center", frameon=True, framealpha=0.92, fontsize=6.8)
    ax.grid(alpha=0.25, ls=":")

    # Panel B: Cycle-count-free 5-era direct period evolution P1(t)
    ax2 = fig.add_subplot(gs[1])
    eras = oc["cycle_free_5era"]["eras"]
    ey = np.array([e["mid_yr"] for e in eras])
    ep_s = (np.array([e["P1_d"] for e in eras]) - 0.874373) * 86400.0
    ep_err_s = np.array([e["P1_err_d"] for e in eras]) * 86400.0
    era_cols = ["#475569", "#334155", "#E69F00", "#6A3D9A", "#009E73"]
    era_labs = ["BAV 1958–86", "BAV 1987–11", "Gaia DR3 G", "ZTF g", "Raw TESS"]
    offsets_b = [(8, -3), (-44, 8), (-18, -16), (-36, -2), (-56, -2)]
    for i in range(len(eras)):
        ax2.errorbar(ey[i], ep_s[i], yerr=max(ep_err_s[i], 0.25), fmt="o", color=era_cols[i], ms=6.5, capsize=2.5,
                     markeredgecolor="white", markeredgewidth=0.5, zorder=5)
        ox, oy = offsets_b[i]
        ax2.annotate(era_labs[i], (ey[i], ep_s[i]), xytext=(ox, oy), textcoords="offset points", fontsize=7.0, color=era_cols[i])

    yg2 = np.linspace(1965, 2028, 200)
    slope_dir = oc["cycle_free_5era"]["dpdt_direct_s_yr"]
    slope_oc = oc["bootstrap_500"]["dpdt_s_yr"]["median"]
    y_mid_e = float(np.mean(ey))
    p_mid_e = float(np.mean(ep_s))
    ax2.plot(yg2, p_mid_e + slope_dir * (yg2 - y_mid_e), "-", lw=1.8, color="#B91C1C",
             label=rf"5-era direct: $+{slope_dir:.3f}\pm{oc['cycle_free_5era']['dpdt_direct_err_s_yr']:.3f}\;\mathrm{{s\,yr^{{-1}}}}$")
    ax2.plot(yg2, p_mid_e + slope_oc * (yg2 - y_mid_e), "--", lw=1.5, color="#1E3A5F",
             label=rf"67.7-yr O−C: $+{slope_oc:.3f}\;\mathrm{{s\,yr^{{-1}}}}$ (0.24$\sigma$)")
    ax2.set_xlim(1966, 2028)
    ax2.set_ylim(-3.5, 22.5)
    ax2.set_xlabel("Era Mid-Epoch (Year)")
    ax2.set_ylabel(r"$\Delta P_1(t)$ relative to 1971.7 (seconds)")
    ax2.set_title("(b) Cycle-Count-Free 5-Era Period Growth")
    ax2.legend(loc="upper left", frameon=True, framealpha=0.92, fontsize=7.1)
    ax2.grid(alpha=0.25, ls=":")

    # Panel C: Theoretical 1st- vs 3rd-Crossing log(dP/dt) vs log(P_F) (Turner+2006 / Fadeyev 2014 / Anderson+2016)
    ax3 = fig.add_subplot(gs[2])
    logP_grid = np.linspace(-0.1, 1.3, 100)
    # Turner, Abdel-Sabour Abdel-Latif & Berdnikov (2006) empirical/theoretical crossing bands:
    # 1st crossing: log(dP/dt [s/yr]) ~ -0.78 + 2.35 * log(P_F) (+/- 0.25 dex)
    # 3rd crossing: log(dP/dt [s/yr]) ~ -1.80 + 2.45 * log(P_F) (+/- 0.25 dex)
    c1_med = -0.78 + 2.35 * logP_grid
    c3_med = -1.80 + 2.45 * logP_grid
    ax3.fill_between(logP_grid, c1_med - 0.28, c1_med + 0.28, color="#D55E00", alpha=0.22, label="1st Crossing (Hertzsprung Gap)")
    ax3.plot(logP_grid, c1_med, "-", color="#D55E00", lw=1.4)
    ax3.fill_between(logP_grid, c3_med - 0.28, c3_med + 0.28, color="#0072B2", alpha=0.22, label="3rd Crossing (Core-He Blue Loop)")
    ax3.plot(logP_grid, c3_med, "--", color="#0072B2", lw=1.4)

    # Plot V470 Cas (P_F = 1.239 d, logP_F = 0.093, log10(dP/dt) = -0.521) + benchmark 1st-crosser Polaris (logP_F~0.75, log dP/dt~+0.65 pre-2010)
    logP_v = res["gaia_and_evolution"]["physical_evolution"]["log10_P_F"]
    logdp_v = oc["log10_dpdt_s_yr"]
    ax3.errorbar([logP_v], [logdp_v], yerr=[0.02], fmt="*", ms=12, color="#B91C1C", markeredgecolor="black", markeredgewidth=0.6,
                 label=r"V470 Cas ($\log A(\mathrm{Li})=3.29$)", zorder=6)
    ax3.annotate("V470 Cas\n(+0.301 s/yr;\n6–19× faster\nthan 3rd cross.)", (logP_v, logdp_v), xytext=(52, -48),
                 textcoords="offset points", fontsize=7.0, color="#991B1B", fontweight="bold",
                 bbox=dict(boxstyle="round,pad=0.25", fc="white", ec="#FCA5A5", alpha=0.92),
                 arrowprops=dict(arrowstyle="->", color="#991B1B", lw=1.0))
    ax3.set_xlim(-0.08, 1.15)
    ax3.set_ylim(-2.2, 2.3)
    ax3.set_xlabel(r"$\log_{10}(P_F\,/\,\mathrm{d})$  (Fundamentalized)")
    ax3.set_ylabel(r"$\log_{10}(\dot{P}\,/\,\mathrm{s\,yr^{-1}})$")
    ax3.set_title("(c) First- vs. Third-Crossing Evolution")
    ax3.legend(loc="upper left", frameon=True, framealpha=0.92, fontsize=6.8)
    ax3.grid(alpha=0.25, ls=":")

    for ext in ("pdf", "png"):
        fig.savefig(FIG_DIR / f"fig3_68yr_oc_and_evolution.{ext}", bbox_inches="tight")
    plt.close(fig)


def make_fig4(res: dict) -> None:
    """Fig 4: Reddening-free Gaia DR3 1O Period-Wesenheit Law & GSP-Phot degeneracy fix on CMD."""
    fig = plt.figure(figsize=(9.8, 3.8))
    gs = gridspec.GridSpec(1, 2, wspace=0.26)
    ge = res["gaia_and_evolution"]

    # Panel A: Reddening-free 1O Period-Wesenheit Law (Ripepi et al. 2023)
    ax = fig.add_subplot(gs[0])
    lp = np.linspace(-0.45, 0.85, 100)
    mw_1o = -3.02 - 3.72 * lp
    mw_f = -2.60 - 3.32 * lp  # Fundamental mode PW (Ripepi+2023) for clear visual separation
    ax.fill_between(lp, mw_1o - 0.16, mw_1o + 0.16, color="#009E73", alpha=0.22, label=r"Galactic 1O Cepheid PW ($\pm 0.16$ mag; Ripepi+23)")
    ax.plot(lp, mw_1o, "-", lw=1.8, color="#009E73")
    ax.plot(lp, mw_f, "--", lw=1.4, color="#64748B", label="Galactic Fundamental (F) Cepheid PW")

    lp_v = math.log10(0.87458)
    ax.errorbar([lp_v], [ge["M_WG_obs_raw"]], yerr=[ge["mu_err_mag"]], fmt="*", ms=12, color="#D55E00",
                markeredgecolor="black", markeredgewidth=0.6, capsize=3.0,
                label=rf"V470 Cas raw $\varpi$ ($M_{{W_G}}={ge['M_WG_obs_raw']:.2f}$)", zorder=6)
    ax.errorbar([lp_v + 0.02], [ge["M_WG_obs_zp"]], yerr=[ge["mu_err_mag"]], fmt="D", ms=6.5, color="#1E3A5F",
                markeredgecolor="white", markeredgewidth=0.5, capsize=2.5,
                label=rf"V470 Cas L21 ZP ($M_{{W_G}}={ge['M_WG_obs_zp']:.2f}$)", zorder=6)
    ax.invert_yaxis()
    ax.set_xlim(-0.42, 0.78)
    ax.set_ylim(-1.0, -5.8)
    ax.set_xlabel(r"$\log_{10}(P\,/\,\mathrm{d})$")
    ax.set_ylabel(r"Reddening-Free $M_{W_G} = G - 1.90(G_{\mathrm{BP}}-G_{\mathrm{RP}}) - \mu$")
    ax.set_title("(a) Reddening-Free Gaia DR3 1O Period–Wesenheit Law")
    ax.legend(loc="lower right", frameon=True, framealpha=0.92, fontsize=7.2)
    ax.grid(alpha=0.25, ls=":")

    # Panel B: CMD showing Gaia GSP-Phot failure (15,006 K) vs Martin+2024 spectroscopic anchor!
    ax2 = fig.add_subplot(gs[1])
    # Instability strip schematic locus in (BP-RP)_0 vs M_G,0
    is_blue_x = np.array([0.45, 0.68, 0.90])
    is_red_x = np.array([0.75, 1.02, 1.32])
    is_y = np.array([0.5, -2.5, -5.5])
    ax2.fill(np.concatenate([is_blue_x, is_red_x[::-1]]), np.concatenate([is_y, is_y[::-1]]),
             color="#FEF08A", alpha=0.45, edgecolor="#CA8A04", lw=1.0, label="Classical Cepheid Instability Strip")

    # Raw observed (uncorrected for reddening)
    mg_raw_obs = ge["int_average_G"] - ge["mu_raw_mag"]
    c_obs = ge["int_average_BP_RP"]
    # Erroneous GSP-Phot dereddened
    c_gsp = c_obs - ge["gspphot_bug"]["ebpminrp_mag"]
    mg_gsp = ge["int_average_G"] - ge["gspphot_bug"]["ag_mag"] - ge["mu_raw_mag"]
    # True spectroscopic dereddened (Martin+2024 T_eff = 6157 K)
    c_true = 0.65
    mg_true = ge["M_G0_raw"]

    ax2.scatter([c_obs], [mg_raw_obs], s=55, color="#64748B", marker="o", zorder=5, label=r"Observed (unreddened): $G_{\mathrm{BP}}-G_{\mathrm{RP}}=1.14$")
    ax2.scatter([c_gsp], [mg_gsp], s=70, color="#DC2626", marker="X", zorder=5, label=r"Erroneous Gaia GSP-Phot ($15\,006\;\mathrm{K}$, $A_G=2.64$)")
    ax2.errorbar([c_true], [mg_true], yerr=[0.20], xerr=[0.04], fmt="*", ms=13, color="#009E73",
                 markeredgecolor="black", markeredgewidth=0.6, capsize=2.5, zorder=6,
                 label=r"Spectroscopic anchor (Martin+24: $6157\;\mathrm{K}$, $M_{G,0}=-1.65$)")
    ax2.annotate("", xy=(c_true, mg_true), xytext=(c_obs, mg_raw_obs), arrowprops=dict(arrowstyle="->", color="#009E73", lw=1.8))
    ax2.annotate("", xy=(c_gsp, mg_gsp), xytext=(c_obs, mg_raw_obs), arrowprops=dict(arrowstyle="->", color="#DC2626", lw=1.3, ls="--"))
    ax2.invert_yaxis()
    ax2.set_xlim(-0.48, 1.55)
    ax2.set_ylim(0.6, -4.6)
    ax2.set_xlabel(r"Intrinsic Color $(G_{\mathrm{BP}} - G_{\mathrm{RP}})_0$ (mag)")
    ax2.set_ylabel(r"Absolute Magnitude $M_{G,0}$ (mag)")
    ax2.set_title("(b) Resolving Gaia DR3 GSP-Phot Degeneracy")
    ax2.legend(loc="lower left", frameon=True, framealpha=0.92, fontsize=6.9)
    ax2.grid(alpha=0.25, ls=":")

    for ext in ("pdf", "png"):
        fig.savefig(FIG_DIR / f"fig4_gaia_wesenheit_hrd.{ext}", bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    res = json.loads((DATA_DIR / "v470_cas_publication_results.json").read_text(encoding="utf-8"))
    make_fig1(res)
    make_fig2(res)
    make_fig3(res)
    make_fig4(res)
    print("Generated 4 publication-grade 300-DPI figures (PDF + PNG) in", FIG_DIR)


if __name__ == "__main__":
    main()
