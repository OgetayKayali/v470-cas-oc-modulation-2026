"""Generate four publication-grade 300-DPI figures (PDF + PNG) for Paper 1: V470 Cas.

Author: Ogetay Kayali (Michigan Technological University, Physics Department;
        ORCID: 0000-0001-5462-7106)

100% self-contained: reads exclusively from `data/` and `raw_data/` inside
`paper1_v470_cas_submission/`.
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

SUB_DIR = Path(__file__).resolve().parents[1]
REPO_ROOT = Path(__file__).resolve().parents[4] if len(Path(__file__).resolve().parents) >= 5 else SUB_DIR
sys.path.insert(0, str(SUB_DIR))
sys.path.insert(0, str(REPO_ROOT))

from photometry_app.core.barycentric_time import gaia_tcb_to_bjd_tdb, hjd_utc_to_bjd_tdb

SUB_DIR = Path(__file__).resolve().parents[1]
RAW_DIR = SUB_DIR / "raw_data"
DATA_DIR = SUB_DIR / "data"
FIG_DIR = SUB_DIR / "figures"
FIG_DIR.mkdir(parents=True, exist_ok=True)

RA_DEG, DEC_DEG = 23.07570954, 56.49941526
T0_REF, P_REF = 2447939.56752, 0.87446705
BJD_J2000, DAYS_PER_YR = 2451545.0, 365.25

plt.rcParams.update(
    {
        "font.family": "serif",
        "font.serif": ["DejaVu Serif"],
        "mathtext.fontset": "stix",
        "font.size": 8.8,
        "axes.labelsize": 9.2,
        "axes.titlesize": 9.4,
        "legend.fontsize": 7.3,
        "xtick.labelsize": 8.1,
        "ytick.labelsize": 8.1,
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
    """Decompose 9-frequency beat model into pure 1O, pure 2O (f2+2f2), and combination terms."""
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
        cols.append(np.cos(2.0 * math.pi * fr * dt))
        cols.append(np.sin(2.0 * math.pi * fr * dt))
    X = np.column_stack(cols)
    b = np.linalg.lstsq(X, m, rcond=None)[0]
    y_trend = X[:, :off] @ b[:off]
    y_1o = X[:, off : off + 8] @ b[off : off + 8]
    y_2o = X[:, off + 8 : off + 12] @ b[off + 8 : off + 12]
    y_comb = X[:, off + 12 :] @ b[off + 12 :]

    pg = np.linspace(0.0, 1.0, 2000, endpoint=False)
    m1 = np.zeros_like(pg)
    for k in range(1, 5):
        m1 += b[off + 2 * (k - 1)] * np.cos(2.0 * math.pi * k * pg) + b[off + 2 * (k - 1) + 1] * np.sin(2.0 * math.pi * k * pg)
    ph1_max = float(pg[int(np.argmin(m1))])
    ph1 = ((dt / P1) - ph1_max) % 1.0

    m2 = b[off + 8] * np.cos(2.0 * math.pi * pg) + b[off + 9] * np.sin(2.0 * math.pi * pg)
    ph2_max = float(pg[int(np.argmin(m2))])
    ph2 = ((dt / P2) - ph2_max) % 1.0

    # Pure 1O residual (trend, 2O, and combinations removed) & pure 2O residual (trend, 1O, and combinations removed)
    y_1o_clean = m - y_trend - y_2o - y_comb
    y_2o_pure = m - y_trend - y_1o - y_comb
    return ph1, y_1o_clean, ph2, y_2o_pure, t0, ph1_max


def make_fig1(res: dict) -> None:
    """Fig 1: Raw TESScut S18 rescue vs QLP spline attenuation, multi-band 1O profiles, and pure 2O curves."""
    fig = plt.figure(figsize=(11.2, 3.75))
    gs = gridspec.GridSpec(1, 3, width_ratios=[1.05, 1.05, 1.05], wspace=0.33)

    s18 = pd.read_csv(DATA_DIR / "tess_raw_s18.csv")
    s58 = pd.read_csv(DATA_DIR / "tess_raw_s58.csv")
    s85 = pd.read_csv(DATA_DIR / "tess_raw_s85.csv")
    qlp = pd.read_csv(RAW_DIR / "tess_qlp_v470_cas.csv")
    qlp18 = qlp[qlp["bjd_tdb"] < 2459000]
    ztf = pd.read_csv(RAW_DIR / "ztf_g_v470_cas.csv")
    ztf = ztf[ztf["catflags"] == 0]
    tz = hjd_utc_to_bjd_tdb(ztf["hjd"].to_numpy(float), RA_DEG, DEC_DEG)
    mz = ztf["mag"].to_numpy(float)

    # Panel (a): QLP S18 spline attenuation vs Raw TESScut S18 on IDENTICAL ephemeris (t0_18, ph1_max_18)
    ax = fig.add_subplot(gs[0])
    p1_18 = 0.874574  # joint 3-sector P1 rounded consistently with axis label
    ph_r18, y1_r18, ph2_18, y2_18, t0_18, ph1_max_18 = _fit_components(
        s18["bjd_tdb"].to_numpy(), s18["rel_mag"].to_numpy(), p1_18, 0.702224
    )
    ph_q18 = (((qlp18["bjd_tdb"].to_numpy() - t0_18) / p1_18) - ph1_max_18) % 1.0
    bx_r, by_r = _bin_phase(ph_r18, y1_r18, 45)
    bx_q, by_q = _bin_phase(ph_q18, qlp18["mag_rel"].to_numpy() - float(np.median(qlp18["mag_rel"])), 45)
    ax.scatter(ph_r18, y1_r18, s=5, alpha=0.22, color="#0072B2", rasterized=True)
    ax.plot(bx_r, by_r, "-", lw=2.0, color="#0072B2", label=r"Raw TESScut S18 ($A_1=123.5$ mmag)")
    ax.plot(bx_q, by_q, "--", lw=1.8, color="#D55E00", label=r"QLP S18 ($A_1=0.35$ mmag, $354\times$ attenuated)")
    ax.invert_yaxis()
    ax.set_xlim(0, 1)
    ax.set_ylim(0.27, -0.25)
    ax.set_xlabel(r"1O Pulsation Phase ($P_1 = 0.874574\;\mathrm{d}$)")
    ax.set_ylabel("Relative Magnitude (mag)")
    ax.set_title("(a) TESS S18 Raw FFI Rescue vs. QLP")
    ax.legend(loc="lower right", frameon=True, framealpha=0.94, fontsize=6.9)
    ax.grid(alpha=0.25, ls=":")

    # Panel (b): Multi-band beat-cleaned 1O folded profiles (ZTF g, Gaia G, Raw TESS S18/S58/S85)
    ax2 = fig.add_subplot(gs[1])
    ph_z, y1_z, _, _, _, _ = _fit_components(tz, mz, 0.8745627, 0.7022226, include_trend=False)
    ep = pd.read_csv(RAW_DIR / "gaia_dr3_epoch_photometry.csv")
    sub_g = ep[ep["variability_flag_g_reject"].astype(str).str.lower() != "true"]
    tg = gaia_tcb_to_bjd_tdb(pd.to_numeric(sub_g["g_transit_time"], errors="coerce").to_numpy(float) + 2455197.5)
    mg = pd.to_numeric(sub_g["g_transit_mag"], errors="coerce").to_numpy(float)
    ok = np.isfinite(tg) & np.isfinite(mg)
    ph_g, y1_g, _, _, _, _ = _fit_components(tg[ok], mg[ok], 0.8745201, 0.7021488, include_trend=False)

    ph_58, y1_58, ph2_58, y2_58, _, _ = _fit_components(s58["bjd_tdb"].to_numpy(), s58["rel_mag"].to_numpy(), 0.8745824, 0.7022129)
    ph_85, y1_85, ph2_85, y2_85, _, _ = _fit_components(s85["bjd_tdb"].to_numpy(), s85["rel_mag"].to_numpy(), 0.8745824, 0.7022129)

    ax2.scatter(ph_z, y1_z, s=6, alpha=0.26, color="#6A3D9A", label=r"ZTF $g$ ($A_1=258.7$ mmag)")
    ax2.scatter(ph_g, y1_g, s=13, alpha=0.68, color="#E69F00", marker="^", label=r"Gaia $G$ ($A_1=171.6$ mmag)")
    bx18, by18 = _bin_phase(ph_r18, y1_r18, 45)
    bx58, by58 = _bin_phase(ph_58, y1_58, 60)
    bx85, by85 = _bin_phase(ph_85, y1_85, 60)
    ax2.plot(bx18, by18, ":", lw=1.6, color="#CC79A7", label=r"Raw TESS S18 ($123.5$ mmag)")
    ax2.plot(bx58, by58, "-", lw=2.0, color="#009E73", label=r"Raw TESS S58 ($121.4$ mmag)")
    ax2.plot(bx85, by85, "--", lw=1.7, color="#0072B2", label=r"Raw TESS S85 ($122.1$ mmag)")
    ax2.invert_yaxis()
    ax2.set_xlim(0, 1)
    ax2.set_ylim(0.45, -0.43)
    ax2.set_xlabel(r"1O Pulsation Phase ($\phi_1$)")
    ax2.set_ylabel("Beat-Cleaned Relative Mag")
    ax2.set_title("(b) Multi-Band Beat-Cleaned 1O Profiles")
    ax2.legend(loc="lower right", frameon=True, framealpha=0.94, fontsize=6.6)
    ax2.grid(alpha=0.25, ls=":")

    # Panel (c): Pure 2O phase profiles (1O harmonics AND combination frequencies pre-whitened!)
    ax3 = fig.add_subplot(gs[2])
    for lbl, ph2, y2, col, ls in [
        (r"S18 (2019.9): $A_2=23.7$ mmag", ph2_18, y2_18, "#E69F00", "-."),
        (r"S58 (2022.9): $A_2=29.3$ mmag (+25%)", ph2_58, y2_58, "#009E73", "-"),
        (r"S85 (2024.9): $A_2=14.9$ mmag ($-$49%)", ph2_85, y2_85, "#D55E00", "--"),
    ]:
        bx, by = _bin_phase(ph2, y2 * 1000.0, 45)
        ax3.plot(bx, by, ls=ls, lw=2.1, color=col, label=lbl)
    ax3.invert_yaxis()
    ax3.set_xlim(0, 1)
    ax3.set_ylim(58, -42)
    ax3.set_xlabel(r"2O Pulsation Phase ($P_2 = 0.70222\;\mathrm{d}$)")
    ax3.set_ylabel("Pre-Whitened Pure 2O Signal (mmag)")
    ax3.set_title("(c) Raw TESS 2O Surge & Collapse")
    ax3.legend(loc="lower right", frameon=True, framealpha=0.94, fontsize=7.0)
    ax3.grid(alpha=0.25, ls=":")

    for ext in ("pdf", "png"):
        fig.savefig(FIG_DIR / f"fig1_tess_raw_vs_qlp_and_beat.{ext}", bbox_inches="tight")
    plt.close(fig)


def make_fig2(res: dict, aud: dict) -> None:
    """Fig 2: Multi-observatory non-monotonic 2O modulation, ZTF phi(f2) vs A2/A1, and TESS modes."""
    fig = plt.figure(figsize=(10.8, 6.4))
    gs = gridspec.GridSpec(2, 2, height_ratios=[1.2, 1.0], hspace=0.35, wspace=0.28)

    mod_df = pd.read_csv(DATA_DIR / "table_a2_mode_modulation.csv")
    cfit = res["mode_modulation"]["cyclic_modulation_fit"]
    cross = res["mode_modulation"]["cross_instrument_ztf_vs_tess"]
    c9_12 = aud["c9_nonperiodic_vs_periodic_mod"]["non_reused_12_epochs_replaced"]
    c11 = aud["c7_c8_c11_overtones_and_phase"]["c11_nested_phase_models"]

    # Panel (a): 2013.5-2027.8 A(f2)/A(f1) non-monotonic evolution across 4 independent observatories
    ax = fig.add_subplot(gs[0, :])
    t_grid = np.linspace(2013.5, 2027.8, 600)
    pm = cfit["best_P_mod_yr_10ep_raw"]
    bm = cfit["beta_10ep_raw"]
    y_sin = bm[0] + bm[1] * np.cos(2 * math.pi * t_grid / pm) + bm[2] * np.sin(2 * math.pi * t_grid / pm)

    # Tentative rebound envelope across P = 3.5 - 4.5 yr anchored to the 2024.85 trough
    t_fc = np.linspace(2024.85, 2027.8, 200)
    fc_curves = []
    for p_try in np.linspace(3.45, 4.45, 21):
        fc_curves.append(0.180 - 0.062 * np.cos(2.0 * math.pi * (t_fc - 2024.85) / p_try))
    fc_arr = np.array(fc_curves)
    ax.axvspan(2025.8, 2027.8, color="#FEF3C7", alpha=0.40, label="2026–2027 Monitoring Window")
    ax.fill_between(t_fc, np.min(fc_arr, axis=0), np.max(fc_arr, axis=0), color="#64748B", alpha=0.18,
                    label=r"Tentative Rebound Range ($\sim 3.5$–$4.5\;\mathrm{yr}$; $p_{\mathrm{GP}}=0.26$)")
    ax.plot(t_grid, y_sin, "-", lw=1.8, color="#1E3A5F", alpha=0.88,
            label=rf"Ref. Sinusoid ($P={pm:.2f}\;\mathrm{{yr}}$, $\Delta\mathrm{{BIC}}_{{\mathrm{{M3/2}}}}=+{c9_12['delta_bic_sin_long_vs_M32']:.1f}$)")
    ax.axhline(cfit["mean_ratio_10ep_raw"], color="#94A3B8", ls=":", lw=1.0)

    styles = {
        "Tien Shan CCD (KK16)": ("s", "#334155", 6.2, r"Khruslov & Kusakin (2016) CCD $V$"),
        "Gaia": ("^", "#E69F00", 7.2, r"ESA Gaia DR3 $G$ (2014.7–2017.4)"),
        "ZTF": ("o", "#6A3D9A", 5.8, r"ZTF $g$ seasonal (2018.4–2025.8)"),
        "TESS": ("D", "#009E73", 6.8, r"Raw TESScut 9-px (S18, S58, S85)"),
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
        err_v = float(r["A2_over_A1_err"])
        if r["n_pts"] == 25:  # sparse 2025.7 ZTF point: plot WITH honest error bar & open symbol!
            ax.errorbar(
                r["mid_yr"], r["A2_over_A1"], yerr=err_v,
                fmt="o", color=col, mfc="white", mec=col, ms=5.8, capsize=2.5, elinewidth=1.0, alpha=0.75, zorder=4,
            )
            ax.annotate("2025.7\n(N=25)", (r["mid_yr"], r["A2_over_A1"]), xytext=(7, -14), textcoords="offset points",
                        fontsize=6.8, color=col)
            continue
        ax.errorbar(
            r["mid_yr"], r["A2_over_A1"], yerr=err_v,
            fmt=mk, color=col, ms=ms, capsize=2.6, elinewidth=1.15,
            markeredgecolor="white", markeredgewidth=0.5,
            label=(lab if key not in plotted else None), zorder=5 if key == "TESS" else 4,
        )
        plotted.add(key)

    # Annotate combined-error ZTF vs TESS lockstep cleanly with zero error-bar or legend overlap
    ax.annotate(f"S18 / ZTF\n({cross[0]['diff_sigma']:.2f}$\\sigma$)", (2019.87, 0.192), xytext=(-62, -32), textcoords="offset points",
                fontsize=7.1, color="#0F766E", arrowprops=dict(arrowstyle="->", color="#0F766E", lw=0.8))
    ax.annotate(f"S58 / ZTF Peak\n({cross[1]['diff_sigma']:.2f}$\\sigma$)", (2022.86, 0.241), xytext=(16, 12), textcoords="offset points",
                fontsize=7.1, color="#0F766E", arrowprops=dict(arrowstyle="->", color="#0F766E", lw=0.8))
    ax.annotate(f"S85 / ZTF Trough\n($-$49%, {cross[2]['diff_sigma']:.2f}$\\sigma$)", (2024.85, 0.122), xytext=(-92, -36), textcoords="offset points",
                fontsize=7.1, color="#B91C1C", arrowprops=dict(arrowstyle="->", color="#B91C1C", lw=0.8))

    ax.set_xlim(2013.6, 2027.7)
    ax.set_ylim(-0.03, 0.415)
    ax.set_xlabel("Observation Year (BJD$_{\\mathrm{TDB}}$)")
    ax.set_ylabel(r"Mode Amplitude Ratio $A(f_2)\,/\,A(f_1)$")
    ax.set_title(r"(a) Multi-Observatory Non-Monotonic 2O/1O Modulation (CCD $\cdot$ Gaia DR3 $\cdot$ ZTF $g$ $\cdot$ Raw TESS)")
    ax.legend(loc="upper left", ncol=2, frameon=True, framealpha=0.95, fontsize=6.7)
    ax.grid(alpha=0.25, ls=":")

    # Panel (b): Non-linear ZTF phi(f2) variation (left axis) paired with contemporaneous ZTF A(f2)/A(f1) (right axis)
    ax2 = fig.add_subplot(gs[1, 0])
    zseas = res["mode_modulation"]["ztf_seasons"]
    zy = np.array([z["mid_yr"] for z in zseas if z["n_pts"] >= 40])
    zp2 = np.array([z["phi_f2_rad"] for z in zseas if z["n_pts"] >= 40])
    zp2_e = np.array([z["phi_f2_err_rad"] for z in zseas if z["n_pts"] >= 40])
    zrat = np.array([z["A2_over_A1"] for z in zseas if z["n_pts"] >= 40])
    zrat_e = np.array([z["A2_over_A1_err"] for z in zseas if z["n_pts"] >= 40])

    ax2.errorbar(zy, zp2, yerr=zp2_e, fmt="o-", color="#6A3D9A", lw=1.6, ms=5.5, capsize=2.5,
                 label=rf"2O Phase $\phi(f_2)$ (const. $\chi^2/\mathrm{{dof}}={c11['P0_fixed_f2']['chi2']:.1f}/6$)")
    ax2.set_xlabel("Year (BJD$_{\\mathrm{TDB}}$)")
    ax2.set_ylabel(r"2O Phase $\phi(f_2)$ (rad)", color="#6A3D9A")
    ax2.tick_params(axis="y", labelcolor="#6A3D9A")
    ax2.set_xlim(2018.1, 2025.4)
    ax2.set_ylim(-2.85, -1.02)
    ax2.grid(alpha=0.25, ls=":")

    ax2b = ax2.twinx()
    ax2b.errorbar(zy, zrat, yerr=zrat_e, fmt="s--", color="#009E73", lw=1.3, ms=4.8, capsize=2.2, alpha=0.90,
                  label=r"Amplitude Ratio $A(f_2)/A(f_1)$ (ZTF $g$)")
    ax2b.set_ylabel(r"ZTF $g$ Ratio $A(f_2)\,/\,A(f_1)$", color="#009E73")
    ax2b.tick_params(axis="y", labelcolor="#009E73")
    ax2b.set_ylim(0.05, 0.37)
    ax2.set_title(r"(b) Non-Linear 2O Phase Variation vs. Amplitude Ratio (ZTF $g$)")
    h1, l1 = ax2.get_legend_handles_labels()
    h2, l2 = ax2b.get_legend_handles_labels()
    ax2.legend(h1 + h2, l1 + l2, loc="upper right", frameon=True, framealpha=0.95, fontsize=6.5)
    ax2.text(0.03, 0.05, r"$A(f_1)$ const. ($p=0.98$); free-$\dot{P}_2$ quad. rej. ($p=0.007$)",
             transform=ax2.transAxes, fontsize=6.4, color="#475569",
             bbox=dict(boxstyle="round,pad=0.22", fc="white", ec="#CBD5E1", alpha=0.9))

    # Panel (c): Raw-TESS 9-px Mode & Combination-Frequency Amplitudes across S18/S58/S85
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
    ax3.set_title("(c) Raw TESS 2O & Combination-Mode Shift")
    ax3.legend(loc="upper right", frameon=True, framealpha=0.94, fontsize=7.2)
    ax3.grid(axis="y", alpha=0.25, ls=":")

    for ext in ("pdf", "png"):
        fig.savefig(FIG_DIR / f"fig2_cyclic_2o_modulation.{ext}", bbox_inches="tight")
    plt.close(fig)


def make_fig3(res: dict, aud: dict) -> None:
    """Fig 3: Quad+GP & Quad+Jump+GP O-C, REML non-overlapping 5-era P1(t), and independent crossing tracks."""
    fig = plt.figure(figsize=(11.8, 4.45))
    outer = gridspec.GridSpec(1, 3, width_ratios=[1.30, 1.05, 1.07], wspace=0.33)
    gs_a = gridspec.GridSpecFromSubplotSpec(2, 1, subplot_spec=outer[0], height_ratios=[2.3, 1.0], hspace=0.06)

    df = pd.read_csv(DATA_DIR / "table_a1_timings.csv")
    oc = res["oc_68yr_analysis"]
    pq = oc["primary_quad_gp"]
    uk = oc["uk_curve_grid"]
    yr_g = np.array(uk["year"], dtype=float)
    det_g = np.array(uk["det_mean_hr"], dtype=float)
    uk_g = np.array(uk["uk_mean_hr"], dtype=float)
    uk_se = np.array(uk["uk_se_hr"], dtype=float)

    # Compute exact Quad+Jump+GP deterministic mean curve on yr_g
    qj = aud["c1_predictive_and_combined"]["full_sample_models"]["quad_plus_jump_matern32"]
    t_g_bjd = BJD_J2000 + (yr_g - 2000.0) * DAYS_PER_YR
    E_g = (t_g_bjd - T0_REF) / P_REF
    u_g = (E_g - qj["e_c"]) / qj["sc_e"]
    h_g = np.maximum(0.0, t_g_bjd - qj["t_jump_bjd"]) / (DAYS_PER_YR * 10.0)
    bqj = qj["beta"]
    qj_det_hr = (bqj[0] + bqj[1] * u_g + bqj[2] * (u_g ** 2) + bqj[3] * h_g) * 24.0

    # Panel (a) top: 67.7-yr O-C with Quad+GP, Quad+Jump+GP, and GP conditional mean +/- 1sigma
    ax = fig.add_subplot(gs_a[0])
    ax.fill_between(yr_g, uk_g - uk_se, uk_g + uk_se, color="#0072B2", alpha=0.18, label=r"Quad+GP cond. $\pm 1\sigma$")
    ax.plot(yr_g, uk_g, "--", lw=1.15, color="#0072B2", alpha=0.85, label="Quad+GP cond. mean")
    ax.plot(yr_g, det_g, "-", lw=1.8, color="#1E3A5F",
            label=rf"Quad+GP ($+{pq['dpdt_s_yr']:.3f}\;\mathrm{{s\,yr^{{-1}}}}$)")
    ax.plot(yr_g, qj_det_hr, "-.", lw=1.6, color="#DC2626", alpha=0.92,
            label=rf"Quad+Jump+GP ($+{qj['dpdt_s_yr']:.3f}$, $+{qj['delta_P_s']:.1f}\,\mathrm{{s}}$)")

    src_styles = {
        "BAV": ("o", "#475569", 3.6, "BAVD R14 (42)"),
        "KK16": ("s", "#D55E00", 5.0, "KK16 (3)"),
        "Gaia_DR3": ("^", "#E69F00", 5.6, "Gaia DR3 (2)"),
        "ZTF": ("D", "#6A3D9A", 4.2, "ZTF g (10)"),
        "TESS_raw": ("*", "#009E73", 7.8, "Raw TESS (6)"),
    }
    for src, (mk, col, ms, lab) in src_styles.items():
        sub = df[df["source"] == src]
        ax.errorbar(
            sub["year"], sub["oc_hours"], yerr=sub["err_d"] * 24.0,
            fmt=mk, color=col, ms=ms, capsize=1.3, elinewidth=0.85,
            markeredgecolor="white", markeredgewidth=0.3, label=lab, zorder=5 if src != "BAV" else 3,
        )
    ax.set_xlim(1955, 2029)
    ax.set_ylim(-11.5, 31.0)
    ax.set_ylabel("O − C (hr)")
    ax.tick_params(labelbottom=False)
    ax.set_title(r"(a) 67.7-yr O−C ($\Delta\mathrm{BIC}=+16.8$ / $+21.3$)")
    ax.legend(loc="upper center", ncol=2, frameon=True, framealpha=0.94, fontsize=5.75, columnspacing=0.7, handlelength=1.45)
    ax.grid(alpha=0.25, ls=":")

    # Panel (a) bottom: Correlated red-noise residuals relative to Quad+GP mean (and Quad+Jump+GP curve)
    ax_res = fig.add_subplot(gs_a[1], sharex=ax)
    cq_raw = pq["poly_coeffs_raw_E"]
    E_obs = df["epoch_E"].to_numpy(float)
    det_obs_hr = (cq_raw[0] + cq_raw[1] * E_obs + cq_raw[2] * E_obs ** 2) * 24.0
    res_obs_hr = df["oc_hours"].to_numpy(float) - det_obs_hr
    ax_res.axhline(0.0, color="#1E3A5F", lw=0.9, ls="-")
    ax_res.fill_between(yr_g, (uk_g - det_g) - uk_se, (uk_g - det_g) + uk_se, color="#0072B2", alpha=0.18)
    ax_res.plot(yr_g, uk_g - det_g, "--", lw=1.1, color="#0072B2")
    ax_res.plot(yr_g, qj_det_hr - det_g, "-.", lw=1.35, color="#DC2626", alpha=0.9)
    for src, (mk, col, ms, _) in src_styles.items():
        m_s = (df["source"] == src).to_numpy()
        ax_res.errorbar(
            df.loc[m_s, "year"], res_obs_hr[m_s], yerr=df.loc[m_s, "err_d"] * 24.0,
            fmt=mk, color=col, ms=ms * 0.85, capsize=1.0, elinewidth=0.75,
            markeredgecolor="white", markeredgewidth=0.25, zorder=5 if src != "BAV" else 3,
        )
    ax_res.set_ylim(-5.2, 5.2)
    ax_res.set_xlabel("Year (BJD$_{\\mathrm{TDB}}$)")
    ax_res.set_ylabel("Resid. (hr)")
    ax_res.grid(alpha=0.25, ls=":")

    # Panel (b): Cycle-free 5-era interval periods at effective epochs with non-overlapping ZTF & REML wandering fit!
    ax2 = fig.add_subplot(outer[1])
    c5 = oc["cycle_free_5era"]
    eras = c5["eras"]
    c234 = aud["c2_c3_c4_rayleigh_direct_period"]
    reml5 = c234["c3_direct_period_recalibrated"]["nonoverlap_teff_5era_reml"]
    zn = c234["c3_direct_period_recalibrated"]["ztf_nonoverlap_2018_2022_5"]
    sh_cov = c234["c3_direct_period_recalibrated"]["shared_data_mc_covariance"]
    p0_era1 = eras[0]["P1_d"]

    ey = np.array([
        c234["c2_effective_epochs"]["era1_smooth_quad_gp"]["t_eff_yr"],
        c234["c2_effective_epochs"]["era2_smooth_quad_gp"]["t_eff_yr"],
        eras[2]["mid_yr"],
        zn["mid_yr"],
        eras[4]["mid_yr"],
    ], dtype=float)
    ep_s = (np.array([eras[0]["P1_d"], eras[1]["P1_d"], eras[2]["P1_d"], zn["P1_d"], eras[4]["P1_d"]], dtype=float) - p0_era1) * 86400.0
    ep_err_s = np.array([eras[0]["P1_err_d"], eras[1]["P1_err_d"], eras[2]["P1_err_d"], max(zn["P1_err_d"], 1e-6), eras[4]["P1_err_d"]], dtype=float) * 86400.0
    sw_s = float(reml5["reml_sigma_wander_s"])

    era_cols = ["#475569", "#334155", "#E69F00", "#6A3D9A", "#009E73"]
    era_labs = ["BAVD 1958–86\n(Rayleigh)", "BAVD 1988–11\n(Rayleigh)", "Gaia DR3 G", "ZTF g\n(2018–22.5)", "Raw TESS\nS58+S85"]
    offsets_b = [(9, -7), (-52, 12), (-44, -36), (-12, -36), (-66, 10)]
    for i in range(len(ey)):
        # Show formal error + REML wandering dispersion lightly
        ax2.errorbar(ey[i], ep_s[i], yerr=math.hypot(ep_err_s[i], sw_s), fmt="none", ecolor=era_cols[i], elinewidth=0.9, capsize=2.0, alpha=0.45, zorder=4)
        ax2.errorbar(ey[i], ep_s[i], yerr=ep_err_s[i], fmt="o", color=era_cols[i], ms=6.0, capsize=2.3,
                     markeredgecolor="white", markeredgewidth=0.5, zorder=5)
        ox, oy = offsets_b[i]
        arr = dict(arrowstyle="->", color=era_cols[i], lw=0.7) if i in (2, 3, 4) else None
        ax2.annotate(era_labs[i], (ey[i], ep_s[i]), xytext=(ox, oy), textcoords="offset points", fontsize=6.4, color=era_cols[i], arrowprops=arr)

    yg2 = np.linspace(1967, 2028, 200)
    p5_line_s = (reml5["reml_intercept_P_at_2000_d"] - p0_era1) * 86400.0 + reml5["reml_dpdt_s_yr"] * (yg2 - 2000.0)
    poc_line_s = (c5["oc_P_at_2000_d"] - p0_era1) * 86400.0 + pq["dpdt_s_yr"] * (yg2 - 2000.0)

    ax2.fill_between(yg2, p5_line_s - sw_s, p5_line_s + sw_s, color="#B91C1C", alpha=0.11,
                     label=rf"REML $\pm\sigma_{{\mathrm{{wander}}}}$ ($\pm{sw_s:.2f}\,\mathrm{{s}}$)")
    ax2.plot(yg2, p5_line_s, "-", lw=1.8, color="#B91C1C",
             label=rf"5-era REML: $+{reml5['reml_dpdt_s_yr']:.3f}\pm{reml5['reml_err_s_yr']:.3f}\;\mathrm{{s\,yr^{{-1}}}}$")
    ax2.plot(yg2, poc_line_s, "--", lw=1.45, color="#1E3A5F",
             label=rf"Quad+GP O−C: $+{pq['dpdt_s_yr']:.3f}$ ({sh_cov['calibrated_diff_sigma']:.2f}$\sigma$ cal.)")
    ax2.set_xlim(1967, 2030.5)
    ax2.set_ylim(-4.2, 24.8)
    ax2.set_xlabel("Effective Era Epoch (Year)")
    ax2.set_ylabel(r"$\Delta P_1(t)$ relative to 1972.9 (s)")
    ax2.set_title("(b) Cycle-Free 5-Era Trend (REML)")
    ax2.legend(loc="upper left", frameon=True, framealpha=0.94, fontsize=6.35)
    ax2.grid(alpha=0.25, ls=":")

    # Panel (c): Mode-invariant fractional rate log10(dP/P [yr^-1]) vs log10(P_F [d]) with BOTH timing models!
    ax3 = fig.add_subplot(outer[2])
    pe = res["gaia_and_evolution"]["physical_evolution"]
    tracks = pe["anderson16_tracks"]

    lp_fad = np.linspace(0.18, 1.35, 100)
    lp_ext = np.linspace(-0.08, 0.18, 30)
    log_dy = math.log10(DAYS_PER_YR)
    f1_y = -7.57 + log_dy + 1.15 * lp_fad
    f3_y = -9.92 + log_dy + 1.79 * lp_fad
    ax3.fill_between(lp_fad, f1_y - 0.30, f1_y + 0.30, color="#FDBA74", alpha=0.28, label="Fadeyev (2014) 1st crossing")
    ax3.plot(lp_fad, f1_y, "-", color="#EA580C", lw=1.1, alpha=0.8)
    ax3.plot(lp_ext, -7.57 + log_dy + 1.15 * lp_ext, ":", color="#EA580C", lw=1.0, alpha=0.7)
    ax3.fill_between(lp_fad, f3_y - 0.20, f3_y + 0.20, color="#93C5FD", alpha=0.28, label="Fadeyev (2014) 3rd crossing")
    ax3.plot(lp_fad, f3_y, "--", color="#2563EB", lw=1.1, alpha=0.8)
    ax3.plot(lp_ext, -9.92 + log_dy + 1.79 * lp_ext, ":", color="#2563EB", lw=1.0, alpha=0.7)

    for om, mk_a, col_a, lab_a in [
        (0.0, "o", "#D97706", r"Anderson+16 $Z{=}0.006$ 1O 1st ($\omega{=}0,0.5$)"),
        (0.5, "o", "#B45309", None),
    ]:
        pts = sorted([t for t in tracks if t["Z"] == 0.006 and t["mode"] == "1O" and t["crossing"] == 1 and t["omega_ini"] == om], key=lambda x: x["log10_P_F"])
        ax3.plot([p["log10_P_F"] for p in pts], [p["log10_dp_over_p_yr"] for p in pts],
                 marker=mk_a, ls="-" if om == 0.5 else "--", ms=3.8, lw=1.25, color=col_a, label=lab_a, zorder=4)

    pts_3rd = [t for t in tracks if t["crossing"] == 3]
    ax3.scatter([p["log10_P_F"] for p in pts_3rd], [p["log10_dp_over_p_yr"] for p in pts_3rd],
                marker="s", s=22, color="#1D4ED8", edgecolor="white", lw=0.4,
                label=r"Anderson+16 3rd crossing ($Z{=}0.002$–$0.014$)", zorder=4)

    # V470 Cas under BOTH Quad+GP AND Quad+Jump+GP timing models!
    lp_v = pe["log10_P_F_fc97"]
    ldpp_v, ldpp_e = aud["c10_independent_crossings"]["timing_scenarios_log10_dpp"]["quad_matern32_full"]
    ldpp_qj, ldpp_qje = aud["c10_independent_crossings"]["timing_scenarios_log10_dpp"]["quad_plus_jump_gp"]
    ax3.errorbar([lp_v], [ldpp_v], yerr=[ldpp_e], fmt="*", ms=12.5, color="#B91C1C",
                 markeredgecolor="black", markeredgewidth=0.6, capsize=2.5,
                 label=r"V470 Cas Quad+GP ($+0.311\;\mathrm{s\,yr^{-1}}$)", zorder=6)
    ax3.errorbar([lp_v + 0.035], [ldpp_qj], yerr=[ldpp_qje], fmt="D", ms=5.8, color="#DC2626",
                 mfc="#FDE047", markeredgecolor="black", markeredgewidth=0.7, capsize=2.3,
                 label=r"V470 Cas Quad+Jump+GP ($+0.176$)", zorder=6)
    ax3.annotate(
        "V470 Cas\n(Both secular models\n1.1–1.8 dex above 3rd)",
        (lp_v + 0.02, 0.5 * (ldpp_v + ldpp_qj)), xytext=(52, -78), textcoords="offset points",
        fontsize=6.2, color="#991B1B", fontweight="bold",
        bbox=dict(boxstyle="round,pad=0.22", fc="white", ec="#FCA5A5", alpha=0.95),
        arrowprops=dict(arrowstyle="->", color="#991B1B", lw=0.95),
    )

    ax3.set_xlim(-0.22, 1.32)
    ax3.set_ylim(-7.7, -2.0)
    ax3.set_xlabel(r"$\log_{10}(P_F\,/\,\mathrm{d})$  (Fundamentalized)")
    ax3.set_ylabel(r"Mode-Invariant $\log_{10}(\dot{P}\,/\,P\;[\mathrm{yr^{-1}}])$")
    ax3.set_title("(c) First- vs. Third-Crossing Tracks")
    ax3.legend(loc="upper left", frameon=True, framealpha=0.94, fontsize=5.85)
    ax3.grid(alpha=0.25, ls=":")

    for ext in ("pdf", "png"):
        fig.savefig(FIG_DIR / f"fig3_68yr_oc_and_evolution.{ext}", bbox_inches="tight")
    plt.close(fig)


def make_fig4(res: dict) -> None:
    """Fig 4: Reddening-free Gaia DR3 1O PW/PWZ with L21 ZP & RUWE bar, and CMD GSP-Phot fix."""
    fig = plt.figure(figsize=(10.2, 4.0))
    gs = gridspec.GridSpec(1, 2, wspace=0.27)
    ge = res["gaia_and_evolution"]
    pw = ge["pw_pwz_predictions"]
    dr = ge["dereddening_mucciarelli21"]
    pl21 = ge["physical_params_l21"]
    praw = ge["physical_params_raw"]

    # Panel (a): Reddening-free 1O PWZ ([Fe/H]=-0.48, Ripepi+2022) & All-Sky 1O PW (Ripepi+2023)
    ax = fig.add_subplot(gs[0])
    lp1 = np.linspace(-0.42, 0.72, 100)
    # Convert 1O grid to P_F via Feast & Catchpole (1997) for Ripepi+2022 Table 2 Case 8 PWZ
    p1_g = 10.0 ** lp1
    lpF_g = np.log10(p1_g / (0.716 - 0.027 * lp1))
    mw_pwz_m048 = -5.988 - 3.176 * (lpF_g - 1.0) - 0.520 * (-0.48)
    mw_r23_1o = -3.224 - 3.588 * lp1  # Ripepi+2023 Table 3 All-Sky Galactic 1O PW
    mw_r23_f = -2.744 - 3.391 * lp1   # Ripepi+2023 Table 3 All-Sky Galactic F PW

    ax.fill_between(lp1, mw_pwz_m048 - 0.12, mw_pwz_m048 + 0.12, color="#009E73", alpha=0.22,
                    label=r"Galactic 1O PWZ ($[\mathrm{Fe/H}]=-0.48$; Ripepi+22)")
    ax.plot(lp1, mw_pwz_m048, "-", lw=1.9, color="#009E73")
    ax.plot(lp1, mw_r23_1o, "--", lw=1.4, color="#0F766E", label="All-Sky 1O PW (no $Z$ term; Ripepi+23)")
    ax.plot(lp1, mw_r23_f, ":", lw=1.4, color="#64748B", label="All-Sky Fundamental (F) PW (Ripepi+23)")

    lp_v = math.log10(0.87458)
    # Exact L21 ZP point: show BOTH RUWE-inflated (thin) and formal (thick) uncertainty bars!
    ax.errorbar([lp_v], [ge["M_WG_obs_l21"]], yerr=[ge["astrometry_l21_ruwe"]["mu_err_mag"]],
                fmt="none", ecolor="#1E3A5F", elinewidth=1.0, capsize=2.2, alpha=0.75, zorder=5)
    ax.errorbar([lp_v], [ge["M_WG_obs_l21"]], yerr=[ge["astrometry_l21"]["mu_err_mag"]],
                fmt="*", ms=12.5, color="#1E3A5F", markeredgecolor="black", markeredgewidth=0.6,
                elinewidth=2.0, capsize=3.5,
                label=rf"V470 Cas L21 ZP ($M_{{W_G}}={ge['M_WG_obs_l21']:.2f}\pm 0.18$)", zorder=6)
    # Raw parallax point offset +0.025 dex in log P for visual clarity (disclosed in caption!)
    ax.errorbar([lp_v + 0.025], [ge["M_WG_obs_raw"]], yerr=[ge["astrometry_raw_ruwe"]["mu_err_mag"]],
                fmt="D", ms=5.8, color="#D55E00", markeredgecolor="white", markeredgewidth=0.5,
                elinewidth=1.1, capsize=2.4,
                label=rf"V470 Cas raw $\varpi$ ($M_{{W_G}}={ge['M_WG_obs_raw']:.2f}$, $+0.025$ offset)", zorder=6)

    ax.invert_yaxis()
    ax.set_xlim(-0.42, 0.72)
    ax.set_ylim(-0.9, -5.9)
    ax.set_xlabel(r"$\log_{10}(P\,/\,\mathrm{d})$")
    ax.set_ylabel(r"Reddening-Free $M_{W_G} = G - 1.90(G_{\mathrm{BP}}-G_{\mathrm{RP}}) - \mu$")
    ax.set_title("(a) Gaia DR3 1O Period–Wesenheit–Metallicity Law")
    ax.legend(loc="lower right", frameon=True, framealpha=0.94, fontsize=6.6)
    ax.grid(alpha=0.25, ls=":")

    # Panel (b): Extinction-corrected CMD with Anderson+2016 Z=0.006 IS edges & GSP-Phot degeneracy fix!
    ax2 = fig.add_subplot(gs[1])
    is_pts = ge["instability_strip_z006_a16"]
    bx_is = np.array([p["blue_bprp0"] for p in is_pts])
    by_is = np.array([p["blue_MG0"] for p in is_pts])
    rx_is = np.array([p["red_bprp0"] for p in is_pts])
    ry_is = np.array([p["red_MG0"] for p in is_pts])
    ax2.fill(np.concatenate([bx_is, rx_is[::-1]]), np.concatenate([by_is, ry_is[::-1]]),
             color="#FEF08A", alpha=0.48, edgecolor="#CA8A04", lw=1.1,
             label=r"Instability Strip ($Z{=}0.006$, Anderson+16)")

    # Observed reddened datum (using L21 distance modulus)
    c_obs = ge["int_average_BP_RP"]
    mg_obs_l21 = ge["int_average_G"] - ge["astrometry_l21"]["mu_mag"]
    # Erroneous GSP-Phot dereddened
    c_gsp = c_obs - ge["gspphot_bug"]["ebpminrp_mag"]
    mg_gsp = ge["int_average_G"] - ge["gspphot_bug"]["ag_mag"] - ge["astrometry_l21"]["mu_mag"]
    # True spectroscopic dereddened (Martin+2024 Teff=6157 K + Mucciarelli+2021 (BP-RP)_0=0.616)
    c_true = dr["BP_RP_0_spec"]
    c_true_err = dr["BP_RP_0_err"]

    ax2.scatter([c_obs], [mg_obs_l21], s=52, color="#64748B", marker="o", zorder=5,
                label=rf"Observed (reddened): $G_{{\mathrm{{BP}}}}-G_{{\mathrm{{RP}}}}={c_obs:.2f}$")
    ax2.scatter([c_gsp], [mg_gsp], s=68, color="#DC2626", marker="X", zorder=5,
                label=r"Erroneous Gaia GSP-Phot ($15\,006\;\mathrm{K}$, $A_G=2.64$)")
    ax2.errorbar([c_true], [pl21["M_G0_mag"]], yerr=[pl21["M_G0_err_mag"]], xerr=[c_true_err],
                 fmt="*", ms=12.5, color="#009E73", markeredgecolor="black", markeredgewidth=0.6, capsize=2.5, zorder=6,
                 label=rf"Martin+24 anchor, L21 ($M_{{G,0}}={pl21['M_G0_mag']:.2f}\pm{pl21['M_G0_err_mag']:.2f}$)")
    ax2.scatter([c_true], [praw["M_G0_mag"]], s=36, facecolors="none", edgecolors="#009E73", marker="D", lw=1.1, zorder=5,
                label=rf"Martin+24 anchor, raw $\varpi$ ($M_{{G,0}}={praw['M_G0_mag']:.2f}$)")

    ax2.annotate("", xy=(c_true, pl21["M_G0_mag"]), xytext=(c_obs, mg_obs_l21),
                 arrowprops=dict(arrowstyle="->", color="#009E73", lw=1.7))
    ax2.annotate("", xy=(c_gsp, mg_gsp), xytext=(c_obs, mg_obs_l21),
                 arrowprops=dict(arrowstyle="->", color="#DC2626", lw=1.25, ls="--"))

    ax2.invert_yaxis()
    ax2.set_xlim(-0.48, 1.50)
    ax2.set_ylim(1.65, -4.65)
    ax2.set_xlabel(r"Intrinsic Color $(G_{\mathrm{BP}} - G_{\mathrm{RP}})_0$ (mag)")
    ax2.set_ylabel(r"Absolute Magnitude $M_{G,0}$ (mag)")
    ax2.set_title("(b) Resolving Gaia DR3 GSP-Phot Degeneracy")
    ax2.legend(loc="lower left", frameon=True, framealpha=0.95, fontsize=6.4)
    ax2.grid(alpha=0.25, ls=":")

    for ext in ("pdf", "png"):
        fig.savefig(FIG_DIR / f"fig4_gaia_wesenheit_hrd.{ext}", bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    res = json.loads((DATA_DIR / "v470_cas_publication_results.json").read_text(encoding="utf-8"))
    aud = json.loads((DATA_DIR / "valency_v2_audit.json").read_text(encoding="utf-8"))
    make_fig1(res)
    make_fig2(res, aud)
    make_fig3(res, aud)
    make_fig4(res)
    print("Generated 4 publication-grade 300-DPI figures (PDF + PNG) in", FIG_DIR)


if __name__ == "__main__":
    main()
