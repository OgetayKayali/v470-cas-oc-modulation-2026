# V470 Cas: 67.7-Year First-Crossing Period Lengthening & Multi-Observatory Cyclic 2O Amplitude Modulation

**Author:** Ogetay Kayali  
**Affiliation:** Michigan Technological University, Physics Department  
**ORCID:** `0000-0001-5462-7106`  
**Target Journal:** *Astronomy & Astrophysics Letters* (*A&A Letters*)  
**Repository Status:** Private (available to journal referees upon request; will be made public upon manuscript acceptance)

---

## Overview

This repository archives the complete machine-readable timing tables, raw TESS FFI extracted light curves, ESA Gaia DR3 epoch photometry and crowding queries, reproducible Python analysis code, and 300-DPI publication figures for the *Astronomy & Astrophysics Letters* study:

> **Kayali, O. (2026):** *First-Crossing Period Lengthening and Multi-Observatory Cyclic Second-Overtone Modulation in the Primordial-Lithium Beat Cepheid V470 Cas*

### Headline Verified Results
- **67.7-Year Red-Noise-Vetted Evolutionary Lengthening (`1958–2025.7`, `N = 63` Homogenized `BJD_TDB` Maxima across 6 Archives):**
  `dP1/dt = +0.3010 (+0.0074 / -0.0095) s yr⁻¹` (`Q = +4.170 × 10⁻⁹ d cyc⁻²`, `τ_P = 2.51 × 10⁵ yr`), surviving correlated Matérn-3/2 Gaussian-process marginalization (`ΔBIC_Det|GP = +16.98`) and confirmed without cycle counting across 5 independent eras (`+0.3165 ± 0.0630 s yr⁻¹`, `0.24σ` agreement).
- **Discovery of Multi-Observatory Cyclic `1O/2O` Blazhko-Like Modulation (`2014–2025.8`):**
  Custom raw-pixel TESScut extraction rescues Sector `18` (`354×` crushed by QLP B-spline detrending) and reveals dilution-invariant `A(f2)/A(f1)` evolving from `0.1922` (`S18`, `2019.9`) → `0.2410` (`S58`, `2022.9`, `+25.4%`) → `0.1223` (`S85`, `2024.9`, `-49.3%`), independently matched at `<0.6σ` by contemporaneous ground-based ZTF `g` (`0.1903`, `0.2495`, `0.1128`). Together with Khruslov & Kusakin (2016) CCD (`0.1030`) and ESA Gaia DR3 (`0.2364 → 0.1977`), this reveals a cyclic/quasi-periodic `P_mod ≈ 3.46 yr` (`1,264 d`; `Δχ² = 205.6` over monotonic linear decay) modulation accompanied by a `~0.65 rad` phase wave in `φ(f2)`.
- **Reddening-Free Gaia DR3 `1O` Period–Wesenheit Anchoring:**
  `M_WG = -2.882 mag` (raw `ϖ`) and `-2.756 mag` (Lindegren+2021 ZP) bracket Ripepi et al. (2023)'s Galactic `1O` Cepheid Period–Wesenheit relation (`-2.803 mag`) to `±0.05–0.08 mag`, resolving a severe `GSP-Phot` `15,006 K` temperature/extinction failure.

---

## Repository Contents

- `data/table_a1_timings.csv` & `data/table_a1_timings.dat` — All 63 homogenized `BJD_TDB` `1O` maximum timings (`1958–2025.7`) across BAVD R14, Khruslov & Kusakin (2016), ESA Gaia DR3, ZTF `g`, and raw TESScut `S18/S58/S85`.
- `data/table_a2_mode_modulation.csv` — Multi-observatory `1O/2O` amplitude ratio `A(f2)/A(f1)` and `φ(f2)` time series (`1999–2025.8`).
- `data/tess_raw_s18.csv`, `data/tess_raw_s58.csv`, `data/tess_raw_s85.csv` — Custom 9-pixel raw TESScut FFI aperture light curves (`BJD_TDB`, relative mag).
- `data/ztf_g_v470_cas.csv` — Public ZTF `g` light curve (`2018.4–2025.8`).
- `data/gaia_dr3_source_full.json`, `data/gaia_dr3_epoch_photometry.csv`, `data/gaia_dr3_neighbors_84arcsec.csv` — ESA Gaia DR3 astrometry, `vari_cepheid`, 141-epoch `G/BP/RP` photometry, and `84"` crowding catalog.
- `data/v470_cas_publication_results.json` — Complete machine-readable numerical ledger of every reported parameter, bootstrap posterior, and diagnostic.
- `code/` — Reproducible fetch, analysis (`v470_cas_publication_analysis.py`), and plotting (`make_v470_cas_figures.py`) scripts.
- `photometry_app/core/` — Self-contained CAst O-C Engine v2.7 core timing, barycentric-conversion, and GP-vetting modules.
- `figures/` — All four 300-DPI publication figures (`fig1`–`fig4`, PDF & PNG).

## Reproducing the Results

```bash
pip install -r requirements.txt
python code/fetch_v470_cas_paper1.py          # optional: re-downloads raw 11x11 TESScut FITS cubes from MAST
python code/v470_cas_publication_analysis.py  # regenerates all JSON metrics and Tables A.1 & A.2
python code/make_v470_cas_figures.py          # regenerates Figures 1-4 (PDF + PNG, 300 DPI)
```
