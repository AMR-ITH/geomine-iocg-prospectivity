IOCG prospectivity, Tennant Creek–Mt Isa: put the two GA downloads in `data/raw/` (layout in `src/config.py`), then `uv sync`.
Run everything (raw files → features → labels → models → nested tuning → targets, ~15 min): `uv run python run_all.py`; results go to `outputs/`.
Tests: `uv run pytest`. Report (3 pages): `report.pdf` (source `report.md`). Exploration notebooks: `notebooks/` (`modelling.ipynb` repeats `src/model.py` cell by cell).
Key outputs: `metrics.csv`, `validation_comparison.csv`, `success_rate_curve.png`, `targets_baseline.csv`, `targets_map_baseline.png`, `optuna_*.csv`, `failures_*.csv`, `data_dictionary.csv`.
Contains data from Geoscience Australia, licensed under CC BY 4.0. AI use: `AI_USAGE.md`.

- **IOCG prospectivity, Tennant Creek–Mt Isa.** Data (not in repo): unzip GA's TISA IOCG download into `data/raw/TISA_IOCG_Prospectivity/` 
and also unzip the zips inside it (they hold the boundary shapefile); put Appendix A `149917_01_1.xlsx` and Appendix C `149917_03_0.xlsx` in `data/raw/`. 
Exact paths: `src/config.py`. Then `uv sync`. Pipeline map: ![pipeline](outputs/pipeline_map.png)

<img width="745" height="622" alt="image" src="https://github.com/user-attachments/assets/b41b7a00-dc66-4b9d-b385-fac4d5d1654d" />

