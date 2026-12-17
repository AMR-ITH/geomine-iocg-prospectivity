# AI usage

**Tool:** Claude (Anthropic), in the Claude app. No other AI tools.

**What I used it for**
- **Learning the domain.** I had no GIS/geology background. I used it as a tutor for CRSs (EPSG:4283 vs 3577), rasters vs vectors, file geodatabases, the mineral-systems approach, spatial autocorrelation, block CV and positive-unlabelled framing.
- **Code drafts.** First versions of the pipeline scripts (`grid.py`, `features.py`, `baseline.py`, `labels.py`, `ga_benchmark.py`, `model.py`, `run_all.py`), the modelling notebook and the tests. I ran every script on the real data, checked the outputs at each step, and asked for changes when something looked wrong.
- **Review of my results.** It helped interpret metrics, SHAP and the sensitivity tests, and pointed out problems: features mapped only inside GA's boundary (dropped), LightGBM probabilities saturating at 1.0 (now ranked by log-odds), and scratch cells breaking Run All.
- **Report.** It drafted the report from my output tables; I checked every number against `outputs/`.

**What I decided and checked myself**
- Study-area choice (brief's extent clipped to the data, keeping Cloncurry), dropping coverage-biased features, keeping the blind baseline as committed, and recommending baseline targets over LightGBM.
- The blind step: I wrote the baseline formula before opening Appendix A, but committed `baseline.py` late, together with `labels.py` (commit `b5db9bf`); the earlier commit `29abc1e` claims the blind step but holds only grid, features and config. The formula and GA weights are unchanged since `29abc1e`'s config; `b5db9bf` also revised the study area (to the brief's extent), which changes baseline values through the max-scaling. All stated in the report.
- I can explain every figure, parameter and line of code, and re-derive the numbers from `outputs/`.

**Hours (approx.)**

| Day | Hours | Work |
|---|---|---|
| [Day 1] | [x] | Reading the brief, learning GIS basics, data inventory and QC |
| [Day 2] | [x] | Grid, features, data dictionary, blind baseline (committed) |
| [Day 3] | [x] | Labels, GA comparison, spatial CV, LightGBM, sensitivity tests |
| 17 Dec | [x] | Explanations, targets, failures, tests, report, packaging |
| **Total** | **[x]** | |
