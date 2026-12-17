IOCG prospectivity, Tennant Creek–Mt Isa: put the two GA downloads in `data/raw/` (layout in `src/config.py`), then `uv sync`.
Run everything (raw files → features → labels → models → nested tuning → targets, ~15 min): `uv run python run_all.py`; results go to `outputs/`.
Tests: `uv run pytest`. Report (3 pages): `report.pdf` (source `report.md`). Exploration notebooks: `notebooks/` (`modelling.ipynb` repeats `src/model.py` cell by cell).
Key outputs: `metrics.csv`, `validation_comparison.csv`, `success_rate_curve.png`, `targets_baseline.csv`, `targets_map_baseline.png`, `optuna_*.csv`, `failures_*.csv`, `data_dictionary.csv`.
Contains data from Geoscience Australia, licensed under CC BY 4.0. AI use: `AI_USAGE.md`.
<img width="745" height="622" alt="image" src="https://github.com/user-attachments/assets/b41b7a00-dc66-4b9d-b385-fac4d5d1654d" />

