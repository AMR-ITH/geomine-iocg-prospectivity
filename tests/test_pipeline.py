"""Tests that would catch real mistakes: leakage, wrong distances, broken explanations, bad labels.

Run:  uv run pytest
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
import model  # noqa: E402

OUT = ROOT / "outputs"
FORBIDDEN = ("ga_", "iocg_", "dist", "deposit", "density", "final", "potential")


def toy_table(n: int = 40, seed: int = 0) -> pd.DataFrame:
    """A 200 x 200 km grid of 5 km cells (metres, like EPSG:3577) with a few clustered positives."""
    rng = np.random.default_rng(seed)
    xx, yy = np.meshgrid(np.arange(n) * 5_000 + 2_500, np.arange(n) * 5_000 + 2_500)
    table = pd.DataFrame({"x": xx.ravel(), "y": yy.ravel()})
    for name in model.FEATURE_NAMES:
        table[name] = rng.random(len(table))
    table["label"] = 0
    table.loc[rng.choice(len(table), 25, replace=False), "label"] = 1
    table["block_id"] = model.block_ids(table, model.BLOCK_SIZE)
    return table


# ---------------------------------------------------------------- leakage
def test_spatial_folds_keep_blocks_whole_and_buffer():
    """No block in both train and test, and no training cell within the buffer of a test cell."""
    table = toy_table()
    folds = model.block_folds(table)
    report = model.check_folds(table, folds)          # asserts inside
    assert (report["min_train_test_km"] * 1000 > model.BUFFER).all()


def test_check_folds_catches_missing_buffer():
    """The leakage check must fail if the buffer is forgotten (neighbouring blocks touch)."""
    table = toy_table()
    with pytest.raises(AssertionError):
        model.check_folds(table, model.block_folds(table, buffer=0))


def test_blocks_are_in_metres_not_degrees():
    """50 km blocks on a metre grid hold 10 x 10 cells; degree coordinates would give one giant block."""
    table = toy_table()
    assert table["block_id"].nunique() == 16
    assert table.groupby("block_id").size().eq(100).all()


def test_no_forbidden_features():
    """No feature may come from GA potential maps or deposit locations."""
    for name in model.FEATURE_NAMES:
        assert not any(word in name.lower() for word in FORBIDDEN), name


# ---------------------------------------------------------------- metrics
def test_capture_and_area_found():
    """Hand-checked: 10 cells, positives ranked 1st and 3rd."""
    score = np.array([0.9, 0.8, 0.7, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.05])
    label = np.array([1, 0, 1, 0, 0, 0, 0, 0, 0, 0])
    assert model.capture(score, label, 0.10) == 0.5
    assert model.capture(score, label, 0.30) == 1.0
    assert np.allclose(np.sort(model.area_found(score, label)), [0.1, 0.3])


# ---------------------------------------------------------------- explanations
def test_baseline_decomposition_sums_to_score():
    """Exact decomposition: sum of 1/4 * log(component + eps) equals log(baseline)."""
    rng = np.random.default_rng(1)
    comps = pd.DataFrame(rng.random((50, 4)), columns=model.COMPONENTS)
    comps["baseline"] = np.exp(np.log(comps[model.COMPONENTS] + model.EPS).mean(axis=1))
    model.baseline_decomposition(comps)               # asserts inside
    comps.loc[0, "baseline"] *= 2                     # a wrong score must be caught
    with pytest.raises(AssertionError):
        model.baseline_decomposition(comps)


def test_shap_sums_to_raw_score():
    """SHAP contributions plus the base value equal LightGBM's log-odds score."""
    table = toy_table()
    X = table[model.FEATURE_NAMES]
    booster = model.fit_lgbm(X.to_numpy(), table["label"].to_numpy())
    contrib = model.shap_explain(booster, X)          # asserts inside
    assert contrib.shape == X.shape


# ---------------------------------------------------------------- targets
def test_targets_far_from_deposits_and_spread_apart():
    """Targets are >= 10 km from every deposit and >= 25 km from each other."""
    table = toy_table()
    table["score"] = np.random.default_rng(2).random(len(table))
    deposits = table.loc[table["label"] == 1, ["x", "y"]]
    targets = model.pick_targets(table, deposits, "score")
    assert len(targets) == model.N_TARGETS
    assert (targets["nearest_deposit_km"] >= model.MIN_FROM_DEPOSIT / 1000).all()
    xy = targets[["x", "y"]].to_numpy()
    gaps = np.hypot(*(xy[:, None, :] - xy[None, :, :]).transpose(2, 0, 1))
    assert gaps[~np.eye(len(xy), dtype=bool)].min() >= model.MIN_BETWEEN_TARGETS


# ---------------------------------------------------------------- real outputs (skipped until the pipeline has run)
needs_outputs = pytest.mark.skipif(not (OUT / "labels.parquet").exists(), reason="run run_all.py first")


@needs_outputs
def test_one_positive_per_cell():
    """One large deposit (or two deposits in one cell) must not become several positives."""
    labels = pd.read_parquet(OUT / "labels.parquet")
    assert labels["cell_id"].is_unique
    assert set(labels["label"].unique()) <= {0, 1}


@needs_outputs
def test_features_complete_and_in_range():
    """QC: every feature present, no missing values, all within 0-1."""
    features = pd.read_parquet(OUT / "features.parquet")[model.FEATURE_NAMES]
    assert not features.isna().any().any()
    assert features.min().min() >= 0 and features.max().max() <= 1
