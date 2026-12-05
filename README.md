# Replication package

**Paper:** administrative friction in spatial spillovers and Vietnam's 2025 provincial merger (manuscript under review; the full reference will be added on publication). Files of earlier analyses of the same data (`b*.py` outputs at the top level of `results/`) are kept for completeness.

This package holds all code, the derived cell-level panels, and every estimate, feasible merger plan, randomisation draw and simulation output behind the tables. All inputs are public. Raw satellite files are not included because of their size (about 10 GB). The download scripts fetch them from NASA.

## Contents

| Folder | Content |
|---|---|
| `code/` | Python scripts. `bB*.py` run the analysis of the manuscript (row-normalised estimator, feasible-plan inference, screening, theory checks); `b*.py` build the panels, segments and feasible plans they use. `fill_B_jrsB.py` shows how every number in the manuscript is computed from `results/`; it needs the manuscript template, which is not included. |
| `data/` | Derived panels and public inputs (below) |
| `results/` | Stored outputs (`*.json`, `*.csv`); `results/B/` holds the outputs of the `bB*.py` scripts used in the manuscript |
| `output/` | Figures |

### Data in `data/`

- `VIIRS_BlackMarble/grid005/panel.npz`: monthly night-light panel, 10,590 cells of 0.05 degrees in Vietnam, Nov 2022–Nov 2026. The panel holds radiance and the valid-pixel share, both for quality-0 pixels only and for quality 0/2 pixels, plus production dates, coordinates, district, old and new province. Built by `b3_grid.py` from NASA Black Marble VNP46A3 v2 (doi:10.5067/VIIRS/VNP46A3.002).
- `VIIRS_BlackMarble/grid005_border/panel.npz`: the same panel plus the land cells of Laos, Cambodia and China within three cells of Vietnam (`b11_border_panel.py`).
- `VIIRS_BlackMarble/grid02*/panel.npz`: the two panels aggregated to 0.2-degree cells (`b22_coarse_panel.py`).
- `TROPOMI_NO2/grid01/panel.npz`: monthly tropospheric NO2 on 2,165 cells of 0.1 degrees, Jan 2019–Sep 2026. Built by `b7_no2_grid.py` from HAQ_TROPOMI_NO2_GLOBAL_M_L3 v2.4 (doi:10.5067/KKPPL39PEIGE).
- `boundaries/huyen_G3_638.gpkg`, `boundaries/vn_districts_G3.csv`: 638 harmonised districts, derived from geoBoundaries VNM ADM2 (Runfola et al., 2020).
- `NaturalEarth/ne_10m_admin_0_countries.geojson`: Natural Earth 1:10m country boundaries, v5.1.2 (public domain).
- `gso/province_area_pop_2023.csv`: area and population of the 63 old provinces, 2023 (GSO provincial statistics).
- The 63 old provinces and their assignment to the 34 new provinces (Resolution 202/2025/QH15) are in `code/prov_codes.py`. The border segments are in `results/segments.csv` (`b1_segments.py`).

## Software

Python 3.9 with numpy, scipy, pandas, matplotlib, h5py and shapely. Set `OMP_NUM_THREADS=1` when running many scripts in parallel.

## How to run (from `code/`)

- **Raw data (optional).** `EARTHDATA_TOKEN=<token> python3 b2_download_blackmarble.py 2022-11-01 2026-12-31` and `python3 b6_download_no2.py`. A NASA Earthdata account is needed, with the GES DISC application approved. Then run `b3_grid.py`, `b7_no2_grid.py`, `b11_border_panel.py` and `b22_coarse_panel.py`. These scripts expect the raw files in `../data/VIIRS_BlackMarble/VNP46A3/` and `../data/TROPOMI_NO2/HAQ_M_L3/`.
- **From the derived panels** (all outputs in `results/B/` unless stated):

| Manuscript | Script | Stored result |
|---|---|---|
| Segments, feasible set (Sections 2, 4.5) | `b1_segments.py`, `b12_plans.py 2000 11`, `b17_plan_value.py` | `results/segments.csv`, `results/plans.json`, `results/plan_value.json` |
| Feasible plans from the tilted target (Section 4.5) | `bB4_tilted_mh.py` (λ = 0.06 and λ = 0, five chains each) | `mh_l0.06_c*.json`, `mh_l0.0_c*.json` |
| Comovement weights and merger estimate (Table 2) | `bB2_main.py` | `main_norm.json` |
| Feasible-plan inference (Table 2, by-chain table in the Supplementary Material) | `bB6_plan_ri.py <first> <last> mh006 hqml` | `ri_mh006_hqml_*.json` |
| Identification checks (Section 4.3) | `bB10_theory.py`, `bB5_info.py` | `theory_counts.json`, `info.json` |
| Type-level weights under heterogeneous permeability (Section 4.4) | `bB13_pooled.py` | `pooled_weights.json` |
| Component without borders (Section 4.4) | `bB14_atten.py` | `attenuation.json` |
| Simulated panels (Table 1) | `bB9_extra.py recov <seed> <reps>` | `extra_recov_s*.json` |
| Weights of other borders (Table 3) | `bB7_checks_norm.py district`, `bB7_checks_norm.py national` (border panels via `PANEL=`), `bB9_extra.py dark`, `bB9_extra.py provq` | `norm_district.json`, `norm_national_border*.json`, `extra_dark.json`, `extra_provq.json` |
| Placebo mergers and variants (Table 4), weights by processing batch | `bB7_checks_norm.py presplit\|wbatch\|season\|no25q1\|loo\|batch` | `norm_*.json` |
| Sample selection, estimator checks | `bB3_check_norm.py` | `check_norm.json`, `norm_selection.json` |
| Variance and the number of quarters (Section 5.4) | `bB12_post2.py <first> <last>`, `bB12b_post2_actual.py -1 0` | `post2_*.json`, `post2_actual_hessian.json` |
| Chain and lattice solutions (Supplementary Material) | `fill_B_jrsB.py` (closed forms) | |

Randomised steps take a seed as an argument. Every number in the paper is computed from the stored results, so it can be checked without rerunning the estimation.

## Licence

Code: MIT licence (`LICENSE`). Derived data in `data/` and `results/`: CC BY 4.0. Boundary data remain under the geoBoundaries terms (VNM ADM2); Natural Earth data are in the public domain.

## References

Runfola, D., et al. (2020). geoBoundaries: A global database of political administrative boundaries. *PLoS ONE*, 15(4), e0231866. https://doi.org/10.1371/journal.pone.0231866
