"""One command: raw GA downloads -> grid, features, baseline, labels, GA comparison, models, targets.

Run from the project folder:  uv run python run_all.py
"""
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent
STEPS = [
    "inventory.py",     # layer inventory of both geodatabases -> outputs/inventory.csv
    "grid.py",          # 5 km grid in EPSG:3577          -> outputs/grid.gpkg
    "features.py",      # 13 features + dictionary + QC  -> outputs/features.parquet
    "baseline.py",      # blind geometric-mean baseline  -> outputs/baseline_scores.csv
    "labels.py",        # Appendix A/C labels, counts    -> outputs/labels.parquet
    "ga_benchmark.py",  # GA maps per cell (comparison)  -> outputs/ga_scores.parquet
    "model.py",         # spatial CV, metrics, SHAP, targets, failures -> outputs/
    "tune.py",          # nested Optuna tuning + hard transfer tests      -> outputs/optuna_*.csv
]


def run_step(script: str) -> None:
    """Run one pipeline script with this Python; stop the pipeline if it fails.

    Args:
        script: file name inside src/.
    """
    start = time.time()
    print(f"\n=== {script} ===", flush=True)
    subprocess.run([sys.executable, str(ROOT / "src" / script)], cwd=ROOT, check=True)
    print(f"--- {script} done in {time.time() - start:.0f} s", flush=True)


def main() -> None:
    """Run every step in order."""
    total = time.time()
    for script in STEPS:
        run_step(script)
    print(f"\nAll steps finished in {(time.time() - total) / 60:.1f} min. Results in outputs/.")


if __name__ == "__main__":
    main()
