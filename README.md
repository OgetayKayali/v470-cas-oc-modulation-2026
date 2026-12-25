# V470 Cas: 67.7-Year First-Crossing Period Lengthening & Multi-Observatory Quasi-Periodic 2O Modulation

**Author:** Ogetay Kayali  
**Affiliation:** Michigan Technological University, Physics Department  
**ORCID:** `0000-0001-5462-7106`  
**Target Venue:** Valency Hub (`valency.io`) & *Astronomy & Astrophysics Letters*  
**Repository Status:** Public (reproducible code, self-contained raw archival inputs, machine-readable tables, and 300-DPI figures)

---

## Overview

This repository archives the complete self-contained raw archival inputs, machine-readable timing and modulation tables, extracted raw-pixel TESS FFI light curves, ESA *Gaia* DR3 epoch photometry and crowding queries, reproducible Python analysis and plotting scripts, and 300-DPI publication figures for the *Astronomy & Astrophysics Letters* study:

> **Kayali, O. (2026):** *First-crossing evolutionary period lengthening and multi-observatory quasi-periodic second-overtone modulation in the primordial-lithium beat Cepheid V470 Cas*

### Headline Verified Results
- **67.7-Year Correlated-Noise-Vetted Evolutionary Lengthening (1958–2025.8, $N = 63$ Homogenized $\mathrm{BJD}_{\mathrm{TDB}}$ Maxima across 6 Archives):**
  GP-marginalized Matérn-3/2 rate `dP1/dt = +0.3113 ± 0.0268 s yr⁻¹` (`Q = +4.313 ± 0.372 × 10⁻⁹ d cyc⁻²`, `dP1/P1 = +4.12 × 10⁻⁶ yr⁻¹`, `τ_P = 2.43 × 10⁵ yr`, `11.6σ`), decisively beating `Linear + Matérn-3/2` (`ΔBIC = +16.75`), `Linear + IBM/RW2` (`ΔBIC = +10.81`), and `Linear + RW1` (`ΔBIC = +42.55`), outperforming a single 1978 period glitch by `2.35×` in modern 2014–2025.8 RMS, and matching truly cycle-count-free Rayleigh five-era direct period growth (`+0.3249 ± 0.0732 s yr⁻¹`, `0.17σ` agreement). Properly scaled into mode-invariant `log10(dP/P) = -5.385` (fundamentalized `dP_F/dt = +0.434 s yr⁻¹`), V470 Cas sits squarely on Anderson et al. (2016) `Z = 0.006` first-crossing tracks.
- **Multi-Observatory Quasi-Periodic 1O/2O Blazhko-Like Modulation (2014–2025.8):**
  Custom raw-pixel TESScut extraction rescues Sector 18 (`354×` attenuated by QLP short-window B-spline detrending) and reveals first-order dilution-invariant `A(f2)/A(f1)` evolving from `0.1922` (S18, 2019.9) → `0.2410` (S58, 2022.9, `+25.4%`) → `0.1223` (S85, 2024.9, `-49.3%`), independently matched within `0.11σ–0.56σ` (combined errors) by contemporaneous ground-based ZTF `g` (`0.1903`, `0.2495`, `0.1128`). De-duplicated 10-epoch testing rejects constant and linear models at `>20σ`, while sub-seasonal ZTF splits disfavor the 1.294-yr sampling alias (`Δχ² = +8.66`), establishing quasi-periodic `~3.5–4.5 yr` Blazhko-like modulation paired with a `0.63 rad` non-secular phase wave in `φ(f2)` (`p = 2.4 × 10⁻⁴`) at constant `A(f1)` (`χ²/dof = 1.14/6`).
- **Metallicity-Aware *Gaia* DR3 1O PWZ Anchoring:**
  Applying the exact source-specific Lindegren et al. (2021) five-parameter parallax zero-point (`Z_5 = -22.52 μas`) and `1.4×` `RUWE = 1.490` uncertainty inflation gives `d = 3259 (+297/-251) pc`, `R_GC = 10.51 kpc`, and `M_WG = -2.717 ± 0.181 mag`, matching Ripepi et al. (2022)'s `[Fe/H] = -0.48` Galactic 1O PWZ law (`-2.835 ± 0.081 mag`) and Ripepi et al. (2023)'s LMC 1O PW law (`-2.767 mag`), yielding a self-consistent `M = 3.52 ± 0.25 M_sun` first-crossing star while exposing a `15,006 K` `GSP-Phot` failure.

---

## Repository Contents

- `raw_data/` — Self-contained raw archival inputs (`bavd_r14_v470_cas.csv`, `ztf_g_v470_cas.csv`, `tess_qlp_v470_cas.csv`, `gaia_dr3_source_full.json`, `gaia_dr3_astrometry_l21.json`, `gaia_dr3_epoch_photometry.csv`, `gaia_dr3_neighbors_84arcsec.csv`).
- `data/table_a1_timings.csv` & `data/table_a1_timings.dat` — All 63 homogenized `BJD_TDB` 1O maximum timings (1958–2025.7) across BAVD R14, Khruslov & Kusakin (2016), ESA *Gaia* DR3, ZTF `g`, and raw TESScut S18/S58/S85.
- `data/table_a2_mode_modulation.csv` — Multi-observatory 1O/2O amplitude ratio `A(f2)/A(f1)` and `φ(f2)` time series (1999–2025.8).
- `data/tess_raw_s18.csv`, `data/tess_raw_s58.csv`, `data/tess_raw_s85.csv` — Custom 9-pixel raw TESScut FFI aperture light curves (`BJD_TDB`, relative mag).
- `data/v470_cas_publication_results.json` — Complete machine-readable numerical ledger of every reported parameter, GP kernel fit, permutation test, and astrometric diagnostic.
- `code/` — Reproducible fetch, analysis (`v470_cas_publication_analysis.py`), and plotting (`make_v470_cas_figures.py`) scripts.
- `photometry_app/core/` — Self-contained CAst O–C Engine core timing, barycentric-conversion, and GP-vetting modules.
- `figures/` — All four 300-DPI publication figures (`fig1`–`fig4`, PDF & PNG).

## Reproducing the Results

```bash
pip install -r requirements.txt
python code/fetch_v470_cas_paper1.py          # optional: re-downloads raw 11x11 TESScut FITS cubes from MAST
python code/v470_cas_publication_analysis.py  # regenerates all JSON metrics and Tables A.1 & A.2
python code/make_v470_cas_figures.py          # regenerates Figures 1-4 (PDF + PNG, 300 DPI)
```
