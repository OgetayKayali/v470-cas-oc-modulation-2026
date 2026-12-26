# V470 Cas: 67.7-Year First-Crossing Period Lengthening & Multi-Observatory Non-Monotonic 2O Modulation

**Author:** Ogetay Kayali  
**Affiliation:** Michigan Technological University, Physics Department  
**ORCID:** `0000-0001-5462-7106`  
**Target Venue:** Valency Hub (`valency.io`) & *Astronomy & Astrophysics Letters*  
**Repository Status:** Public (reproducible code, self-contained raw archival inputs, machine-readable tables, Valency v0.2.0 revision audit, and 300-DPI figures)

---

## Overview

This repository archives the complete self-contained raw archival inputs, machine-readable timing and modulation tables, extracted raw-pixel TESS FFI light curves, ESA *Gaia* DR3 epoch photometry and crowding queries, reproducible Python analysis, revision-audit, and plotting scripts, and 300-DPI publication figures for:

> **Kayali, O. (2026):** *First-Crossing Evolutionary Period Lengthening and Multi-Observatory Non-Monotonic Second-Overtone Modulation in the Primordial-Lithium Beat Cepheid V470 Cas*

### Headline Verified Results (Valency v0.2.0 Revision)
- **67.7-Year Correlated-Noise-Vetted & Out-of-Sample-Tested Period Lengthening (1958–2025.8, $N = 63$ Homogenized $\mathrm{BJD}_{\mathrm{TDB}}$ Maxima across 6 Archives):**
  Both smooth `Quadratic + Matérn-3/2` (`dP1/dt = +0.3113 ± 0.0268 s yr⁻¹`, `ΔBIC = +16.75`, negligible `-0.0003 s yr⁻¹` shift under full `10 × 10` shared ZTF template covariance) and joint `Quadratic + 1978.1 Jump + Matérn-3/2` (`dP1/dt = +0.1763 ± 0.0334 s yr⁻¹`, `ΔP = +7.30 ± 1.60 s`, `ΔBIC = +21.33`, best global `AICc/BIC`) decisively outperform a pure zero-drift 1978 jump-plus-GP in full conditional Universal Kriging held-out predictive log-likelihoods (`2014–2025.8`: `+50.82` / `+49.88` vs. `+41.06`, `max|z| = 4.76`; `2018–2025.8`: `+45.27` / `+45.66` vs. `+37.16`, `max|z| = 4.43`; 5-block CV: `+117.53` / `+115.65` vs. `-95.31`). GP-null calibration (`p_cal = 0.213`) and `Quad + Matérn-3/2 + RW1` (`ΔBIC = -4.14`) confirm no separate random-walk kernel is needed beyond stationary Matérn-3/2 noise. Look-elsewhere calibrated Rayleigh searches (`[0.870, 0.880] d`, `p_global < 6.7 × 10⁻⁴`) and strictly non-overlapping five-era REML regression at simulated effective epochs (`+0.314 ± 0.041 s yr⁻¹`, `σ_wander = 1.52 s`, `χ²_ν = 1.00`, calibrated `0.06σ` shared-data consistency) corroborate positive period lengthening without cycle counting.
- **Multi-Observatory Non-Monotonic 1O/2O Modulation & Sector-Specific TESS PRF Audit (2014–2025.8):**
  Custom raw-pixel TESScut extraction rescues Sector 18 (`354×` attenuated by QLP short-window B-spline detrending). Sector-specific WCS + 2D Gaussian PRF contamination modeling across 5-, 9-, and 13-px apertures (`15.0–17.6%` in 9 px) converges dilution-corrected `A(f1)` to `142.8–148.0 mmag`, difference-image centroiding localizes both `f1` and `f2` on V470 Cas (`0.80"` / `0.41"` in S58), and `A(f2)/A(f1)` evolves from `0.1922` (S18) → `0.2410` (S58, `+25.4%`) → `0.1223` (S85, `-49.3%`), matched within `0.11σ–0.56σ` by ZTF `g`. Non-reused 12-epoch comparisons show a tentative `~3.5–4.5 yr` timescale beats nonperiodic OU/Matérn-3/2 GPs in BIC (`ΔBIC = +7.4–9.2`) but does not yet exclude nonperiodic correlated variability (`p_GP = 0.263`). Nested ZTF `φ(f2, t)` models reject fixed, shifted, and unconstrained quadratically evolving `f2` (`p = 0.0073`) without proving a quadrature wave, while modulation-bias simulations (`7.9–17.1 s` single-sector `P2` scatter) preclude claiming strict overtone Petersen-ratio locking.
- **Metallicity-Aware *Gaia* DR3 1O PWZ Anchoring & Independent Crossing Comparison:**
  Source-specific Lindegren et al. (2021) parallax zero-point (`Z_5 = -22.52 μas`) and `1.4×` `RUWE = 1.490` inflation yield `d = 3259 (+297/-251) pc` and `M_WG = -2.717 ± 0.181 mag`, matching Ripepi et al. (2022)'s `[Fe/H] = -0.48` 1O PWZ law (`-2.835 mag`) while exposing a `15,006 K` `GSP-Phot` failure. Independent first- (`M = 3.36–3.68 M_sun`) and third-crossing (`M ~ 2.6–3.0 M_sun`) fits across Anderson et al. (2016) and Fadeyev (2014) show both secular `dP/P` rates (`2.33–4.12 × 10⁻⁶ yr⁻¹`) match `Z = 0.006` first-crossing tracks and exceed tested third-crossing tracks by `1.1–1.8 dex`, reinforcing Martin et al. (2024)'s primordial-lithium first-crossing diagnosis conditionally on the secular timing models and tested evolutionary grids.

---

## Repository Contents

- `raw_data/` — Self-contained raw archival inputs (`bavd_r14_v470_cas.csv`, `ztf_g_v470_cas.csv`, `tess_qlp_v470_cas.csv`, `gaia_dr3_source_full.json`, `gaia_dr3_astrometry_l21.json`, `gaia_dr3_epoch_photometry.csv`, `gaia_dr3_neighbors_84arcsec.csv`).
- `data/table_a1_timings.csv` & `data/table_a1_timings.dat` — All 63 homogenized `BJD_TDB` 1O maximum timings (1958–2025.7).
- `data/table_a2_mode_modulation.csv` — Multi-observatory 1O/2O amplitude ratio `A(f2)/A(f1)` and `φ(f2)` time series (1999–2025.8).
- `data/tess_raw_s18.csv`, `data/tess_raw_s58.csv`, `data/tess_raw_s85.csv` — Custom 9-pixel raw TESScut FFI aperture light curves (`BJD_TDB`, relative mag).
- `data/v470_cas_publication_results.json` — Complete primary analysis numerical ledger.
- `data/valency_v2_audit.json` & `data/valency_v3_audit.json` — Complete Valency v0.2.0 and v0.3.0 revision audit ledgers covering all 24 quantitative tests across Rounds 1 and 2.
- `code/` — Reproducible fetch, primary analysis (`v470_cas_publication_analysis.py`), Valency revision audits (`valency_v2_audit.py`, `valency_v3_audit.py`), and plotting (`make_v470_cas_figures.py`) scripts.
- `photometry_app/core/` — Self-contained CAst O–C Engine core timing, barycentric-conversion, and GP-vetting modules.
- `figures/` — All four 300-DPI publication figures (`fig1`–`fig4`, PDF & PNG).

## Reproducing the Results

```bash
pip install -r requirements.txt
python code/fetch_v470_cas_paper1.py          # optional: re-downloads raw 11x11 TESScut FITS cubes from MAST
python code/v470_cas_publication_analysis.py  # regenerates primary JSON metrics and Tables A1 & 2
python code/valency_v2_audit.py               # regenerates Round 1 Valency audit metrics (C1-C12)
python code/valency_v3_audit.py               # regenerates Round 2 Valency audit metrics (C1-C12)
python code/make_v470_cas_figures.py          # regenerates Figures 1-4 (PDF + PNG, 300 DPI)
```
