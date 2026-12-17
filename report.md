# IOCG prospectivity, Tennant Creek – Mt Isa: tuned LightGBM leads near known districts, the blind baseline transfers to new ground

*Geoscience Data Scientist assessment · Amrith · 17 Dec 2026 · Contains data from Geoscience Australia, licensed under CC BY 4.0.*

**Bottom line.** Under 50 km spatial block CV, a **nested-tuned LightGBM** puts **82 % of known IOCG deposit cells in the top 10 % of the area** (AUC 0.893). A transparent mineral-systems baseline, written before the deposit list was opened, reaches 56 % (AUC 0.875). But LightGBM's edge shrinks with distance from known deposits (AUC 0.89 → 0.71–0.74 with a 25 km buffer → 0.59 across districts), while the baseline does not depend on training data. Most greenfield targets lie 100+ km from any deposit, so **targets come from the baseline**, with LightGBM as a second opinion. With 27 clustered positives, intervals are wide; scores are ranks, not probabilities.

## 1. Data, grid, labels

**Inventory** (`inventory.csv`): 31 criteria + 10 GA potential rasters (comparison only), the boundary shapefile, and vector layers in Esri CDF format that GDAL 3.10 cannot open (recorded). Quirks: integers 0–1000 without NoData; P3 labelled EPSG:4326; ~34 m offsets; GA's boundary omits Cloncurry; Gulf cells are sea.

**Grid.** **EPSG:3577** (equal-area metres) for all distances. **5 km cells** (25,144): coarser than the worst coordinate precision (±0.56 km), near the GA criteria's scale, and 50 km blocks = 10 × 10 cells.

**Labels.** Appendix A *Australia* sheet, classes from Appendix C (*Iron oxide copper-gold*, *Iron oxide apatite*; principal type or type 1): **1,094** rows → **1,069** with coordinates → **47** IOCG/iron-oxide → **31** inside the study area → **31** snapped to a cell → **27 unique positive cells** (4 cells hold 2 deposits).

**Positive-unlabelled.** 27 of 25,144 cells are positive (**0.107 %**); the rest are *unlabelled*. Treating them as 0 counts undiscovered deposits as false positives, so **precision and PR-AUC are understated** (random = 0.001); hence the headline is **capture at x % of area**. Imbalance: class weighting, no undersampling.

## 2. Features and models

**13 features** from GA input layers only, never GA potential maps or deposit locations (`data_dictionary.csv`); each merges exclusive GA criterion classes into one 0–1 value (QC: no missing, all 0–1).
**Source:** `src_granite`, `src_mafic`, `src_mantle_conductor`. **Energy:** `eng_felsic_heat`, `eng_mafic_heat`, `eng_deep_underplate`. **Pathway:** `path_faults`, `path_crustal_boundary`, `path_litho_boundary`, `path_crustal_conductor`. **Trap:** `trap_magnetite`, `trap_hematite`, `trap_redox_gradient`. Dropped: one duplicate (r = 1.0) and four layers mapped almost only inside GA's boundary.

**Baseline (blind):** component = GA-weighted mean of its criteria; score = **geometric mean** of the four (ε = 0.01), so a missing ingredient pulls the score down. It uses only GA's published weights; nothing is fitted to labels. **Git caveat:** the formula was written before Appendix A was opened, but `baseline.py` was first committed in `b5db9bf` together with `labels.py`, not in `29abc1e`, whose message claims the blind step (it holds grid, features and config, including the GA weights). The formula and weights are unchanged since. `b5db9bf` also moved the study area to the brief's extent (adding Cloncurry), shifting baseline values via max-scaling, and dropped 4 model features (the baseline still uses all 31 layers); both followed the brief and data coverage, not the labels.
**LightGBM.** A first run with fixed settings (300 trees, 7 leaves, rate 0.03, class weighting) scored AUC 0.627 and produced extreme log-odds (~100), i.e. it overfit. I then tuned it with **nested Optuna** (30 seeded TPE trials per fold): inside each outer training set, an inner 50 km block CV chooses tree size, learning rate, regularisation, monotone constraints and feature set, and the outer test block only scores the choice. I chose to tune after seeing the fixed result; nesting keeps the estimate honest. Chosen: rate 0.010–0.030, 3–9 leaves, all 13 features, **monotone in 4 of 5 folds**.

## 3. Validation

288 blocks of 50 × 50 km; `StratifiedGroupKFold` (5 folds) keeps blocks whole. Held-out positive cells per fold: **4, 10, 7, 3, 3**. Training cells within **10 km** of a test cell are removed (closest pair 11.2 km; asserted). Out-of-fold scores are pooled; nothing is fitted outside the folds. Capture CI: 2,000-draw **block bootstrap** (deposits cluster). Curves with bands: `success_rate_curve.png`.

| Model (same cells and positives) | AUC | PR-AUC | Cap. 5 % | **Cap. 10 % [95 % CI]** | Cap. 20 % |
|---|---|---|---|---|---|
| **LightGBM, nested Optuna (headline)** | **0.893** | 0.020 | 0.44 | **0.82** [0.56–0.94] | 0.85 |
| **Baseline, blind** | 0.875 | 0.024 | 0.52 | **0.56** [0.06–0.81] | 0.81 |
| LightGBM, fixed settings | 0.627 | 0.016 | 0.41 | 0.41 [0.13–0.65] | 0.44 |
| LightGBM fixed, random split (contrast) | 0.862 | 0.054 | 0.74 | 0.85 [0.58–0.97] | 0.85 |
| LightGBM, non-nested Optuna (contrast) | 0.915 | 0.044 | 0.70 | 0.85 [0.64–0.97] | 0.85 |
| GA final map (comparison only) | 0.866 | 0.016 | 0.52 | 0.56 [0.06–0.81] | 0.67 |

**Optimism:** random split +0.24 AUC (fixed); tuning on the test folds only +0.02 over nested, and inner AUCs (0.90–0.94) match the outer 0.893, so the tuning gain is real. **Intervals:** one cell = 3.7 points and positives sit in two districts, so CIs are wide and overlap.

**Transfer (only the split changes; AUC / capture 10 %).**

| Test | Fixed LightGBM | Nested-tuned LightGBM |
|---|---|---|
| 50 km + 10 km buffer | 0.627 / 0.41 | **0.893 / 0.82** |
| 50 km + 25 km buffer | 0.466 / 0.22 | 0.71–0.74 / 0.52–0.56* |
| District transfer (inside ↔ outside GA boundary) | 0.442 / 0.04 | 0.593 / 0.48 [CI 0.00–0.75] |

\*Varies between runs (multithreaded LightGBM). More splits: `validation_comparison.csv`. Tuning helps everywhere, but **skill falls with distance**. Fixed in-sample AUC 0.996.

## 4. Explanation

**LightGBM, fixed settings (SHAP, diagnosis).** Contributions + base value = log-odds for every cell (tested; error 8e-13). Top drivers: `path_crustal_boundary` (50.6), `path_litho_boundary` (12.7), `eng_deep_underplate` (12.6), i.e. *near a major crustal boundary, a lithospheric edge and deep underplating*. These regional layers explain the district memorisation that tuning reduced.
**Baseline (exact).** log score = Σ ¼·log(component + ε), so contributions are exact and additive (tested; error < 1e-14). Top drivers for its targets: **trap** (magnetite/hematite, redox), then **source** and **energy**.

## 5. Targets (baseline; ≥ 10 km from deposits, ≥ 25 km apart)

| # | Lon, Lat | Pct | Km to deposit | Reason | Coverage caveat |
|---|---|---|---|---|---|
| T1 | 133.98, −19.34 | 1.000 | 11.9 | Trap + source | Consistent; near Tennant Creek |
| T2 | 134.33, −19.97 | 0.9999 | 28.4 | Trap + source | Consistent |
| T3 | 133.94, −19.84 | 0.9998 | 26.0 | Trap + source | Consistent |
| T4 | 134.85, −19.91 | 0.9996 | 61.4 | Trap + source | Partly regional layers |
| T5 | 135.26, −20.80 | 0.9995 | 157.7 | Trap + energy | Consistent |
| T6 | 134.93, −20.94 | 0.9986 | 152.1 | Trap + energy | Consistent |
| T7 | 135.16, −20.58 | 0.9985 | 132.2 | Trap + energy | Consistent |
| T8 | 133.65, −19.35 | 0.9984 | 21.5 | Trap + source | Partly regional layers |
| T9 | 134.18, −19.52 | 0.9981 | 12.4 | Source + trap | No magnetite/hematite (redox only) |
| T10 | 135.10, −20.31 | 0.9979 | 107.6 | Trap + energy | Consistent |

**Why the baseline:** far from known deposits, tuned LightGBM drops to AUC 0.59–0.74, whereas the baseline's ranking uses no training deposits. Map: `targets_map_baseline.png`. **Independence:** T1, T3, T8, T9 are **Tennant Creek extensions**; T5, T6, T7, T10 (108–158 km out, within ~60 km of each other) are the greenfield result but likely **one anomaly**, not four. None lie in Cloncurry (§6).

## 6. Failure analysis

**Baseline:** Tennant Creek deposits rank in the top 2 % (except Rover 1, 87th, weak trap). The lowest are all **Cloncurry deposits outside GA's boundary**: Kalman (32nd percentile), Mount Elliott, Starra, SWAN/Lady Ella, Eloise (~63rd), each pulled down by **energy** (−0.21 to −0.25) and **trap** (−0.12). Likely cause: GA proxies are mapped in less detail outside its boundary, a coverage failure, not geology. **Fixed LightGBM:** Ivanhoe, White Devil, Gecko/Goanna, Orlando fall to the **bottom 0.3 %** out-of-fold: their fold hid most Tennant Creek training deposits.

## 7. Limits, and what would change the conclusion

27 positives in **two districts** give wide intervals. The baseline is blind to our labels but **GA's weights were set knowing the deposits**, which is why it matches GA's map. **Coverage bias** under-ranks Cloncurry; Gulf sea cells should be masked. **Not done:** SHAP/targets for the tuned model, PU learners, calibration, residual autocorrelation, target stability. If tuned district-transfer AUC rose well above 0.6, its targets should replace the baseline's.

**Reproduce:** `uv run python run_all.py`; `uv run pytest`. Seed 42. Python 3.11.0, GDAL 3.10.3, LightGBM 4.7.0, SHAP 0.51.0, Optuna 5.1.0.
