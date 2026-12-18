"""Validate, compare and explain the IOCG prospectivity models; pick targets.

Reads the tables made by grid.py, features.py, baseline.py, labels.py and
ga_benchmark.py from outputs/, then writes metrics, curves, explanations,
targets and failure tables back to outputs/.

Run:  uv run python src/model.py
"""
from __future__ import annotations

from pathlib import Path

import geopandas as gpd
import lightgbm as lgb
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import shap  # noqa: E402
from scipy.spatial import cKDTree  # noqa: E402
from sklearn.metrics import average_precision_score, roc_auc_score  # noqa: E402
from sklearn.model_selection import StratifiedGroupKFold, StratifiedKFold  # noqa: E402

# ---------------------------------------------------------------- settings
ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "outputs"
SEED = 42
CRS_METRIC = "EPSG:3577"          # metres, equal area
SRC_CRS = "EPSG:4283"             # GDA94 lon/lat, for the target table
BLOCK_SIZE = 50_000               # spatial CV blocks (brief: >= 50 km)
BUFFER = 10_000                   # drop training cells within 10 km of any test cell
N_FOLDS = 5
AREA_SHARES = (0.05, 0.10, 0.20)
N_BOOT = 2000
N_TARGETS = 20
MIN_FROM_DEPOSIT = 10_000         # brief: targets >= 10 km from any known deposit
MIN_BETWEEN_TARGETS = 25_000      # targets spread apart, not neighbouring cells
EPS = 0.01                        # same epsilon as the committed baseline formula
COMPONENTS = ["source", "energy", "pathway", "trap"]
ATTRIBUTION = "Contains data from Geoscience Australia, licensed under CC BY 4.0."

FEATURE_NAMES = ["src_granite", "src_mafic", "src_mantle_conductor", "eng_felsic_heat", "eng_mafic_heat",
                 "eng_deep_underplate", "path_faults", "path_crustal_boundary", "path_litho_boundary",
                 "path_crustal_conductor", "trap_magnetite", "trap_hematite", "trap_redox_gradient"]
SMOOTH_FEATURES = {"eng_deep_underplate", "path_litho_boundary", "path_crustal_boundary"}

# Fixed in advance, not tuned: with 27 positives, tuning on the CV score would inflate it.
LGB_PARAMS = dict(n_estimators=300, learning_rate=0.03, num_leaves=7, min_child_samples=10,
                  subsample=0.8, subsample_freq=1, colsample_bytree=0.8, reg_lambda=1.0,
                  is_unbalance=True, random_state=SEED, verbose=-1)

COMPONENT_WORDS = {
    "source": "granite, mafic or mantle-conductor source rocks",
    "energy": "magmatic or deep-underplating heat",
    "pathway": "faults and crustal/lithospheric boundaries",
    "trap": "magnetite/hematite or redox trap",
}


# ---------------------------------------------------------------- data and folds
def load_table() -> pd.DataFrame:
    """Join features, labels, baseline, GA scores and the GA-boundary flag (one row per cell).

    Returns:
        Cell table with the 13 features, label, baseline and its components, GA scores, block id.
    """
    table = (pd.read_parquet(OUT / "features.parquet")
             .merge(pd.read_parquet(OUT / "labels.parquet")[["cell_id", "label"]], on="cell_id")
             .merge(pd.read_csv(OUT / "baseline_scores.csv")[["cell_id", "baseline", *COMPONENTS]], on="cell_id")
             .merge(pd.read_parquet(OUT / "ga_scores.parquet"), on="cell_id")
             .merge(gpd.read_file(OUT / "grid.gpkg")[["cell_id", "in_ga_boundary"]], on="cell_id"))
    table["in_ga_boundary"] = table["in_ga_boundary"].astype(bool)
    table["block_id"] = block_ids(table, BLOCK_SIZE)
    return table


def block_ids(table: pd.DataFrame, block: int, shift: int = 0) -> pd.Series:
    """Block label per cell, e.g. '4_-43', from cell centres in metres.

    Args:
        table: cell table with x, y in EPSG:3577 metres.
        block: block size in metres.
        shift: shift of the block boundaries in metres.
    Returns:
        One block label per cell.
    """
    bx = ((table["x"] + shift) // block).astype(int).astype(str)
    by = ((table["y"] + shift) // block).astype(int).astype(str)
    return bx + "_" + by


def apply_buffer(xy: np.ndarray, train: np.ndarray, test: np.ndarray, buffer: float) -> np.ndarray:
    """Remove training cells closer than `buffer` metres to any test cell."""
    if buffer <= 0:
        return train
    distance, _ = cKDTree(xy[test]).query(xy[train])
    return train[distance > buffer]


def block_folds(table: pd.DataFrame, block: int = BLOCK_SIZE, shift: int = 0,
                buffer: float = BUFFER) -> list[tuple[np.ndarray, np.ndarray]]:
    """Spatial block folds: whole blocks go to test, nearby training cells are dropped.

    Args:
        table: cell table.
        block: block size in metres.
        shift: shift of block boundaries in metres.
        buffer: buffer distance in metres.
    Returns:
        List of (train indices, test indices).
    """
    xy = table[["x", "y"]].to_numpy()
    splitter = StratifiedGroupKFold(n_splits=N_FOLDS, shuffle=True, random_state=SEED)
    groups = block_ids(table, block, shift)
    return [(apply_buffer(xy, tr, te, buffer), te) for tr, te in splitter.split(xy, table["label"], groups=groups)]


def district_folds(table: pd.DataFrame) -> list[tuple[np.ndarray, np.ndarray]]:
    """Two folds: inside GA's boundary predicts outside, and the reverse (district transfer)."""
    xy, inside = table[["x", "y"]].to_numpy(), table["in_ga_boundary"].to_numpy()
    return [(apply_buffer(xy, np.where(~m)[0], np.where(m)[0], BUFFER), np.where(m)[0]) for m in (inside, ~inside)]


def check_folds(table: pd.DataFrame, folds: list) -> pd.DataFrame:
    """Leakage checks per fold; raises if a block is shared or a training cell is too close.

    Returns:
        One row per fold with cell and deposit counts and the minimum train-test distance.
    """
    xy, rows = table[["x", "y"]].to_numpy(), []
    for k, (train, test) in enumerate(folds):
        shared = set(table["block_id"].iloc[train]) & set(table["block_id"].iloc[test])
        distance, _ = cKDTree(xy[test]).query(xy[train])
        assert not shared, f"fold {k}: blocks in both train and test"
        assert distance.min() > BUFFER, f"fold {k}: training cell within the buffer"
        rows.append({"fold": k, "test_cells": len(test), "test_positive_cells": int(table["label"].iloc[test].sum()),
                     "train_cells": len(train), "train_positive_cells": int(table["label"].iloc[train].sum()),
                     "min_train_test_km": round(distance.min() / 1000, 1)})
    return pd.DataFrame(rows)


# ---------------------------------------------------------------- model and metrics
def fit_lgbm(X: np.ndarray, y: np.ndarray) -> lgb.Booster:
    """Fit LightGBM with the fixed settings and return its booster."""
    return lgb.LGBMClassifier(**LGB_PARAMS).fit(X, y).booster_


def raw_score(booster: lgb.Booster, X: np.ndarray) -> np.ndarray:
    """Log-odds score. Used for ranking because class weighting saturates probabilities at 1.0 (ties)."""
    return booster.predict(X, raw_score=True)


def out_of_fold(table: pd.DataFrame, folds: list) -> np.ndarray:
    """Pooled out-of-fold LightGBM scores: each test fold is scored by a model trained without it.

    Returns:
        One log-odds score per cell.
    """
    X, y = table[FEATURE_NAMES].to_numpy(), table["label"].to_numpy()
    scores = np.full(len(table), np.nan)
    for train, test in folds:
        scores[test] = raw_score(fit_lgbm(X[train], y[train]), X[test])
    assert not np.isnan(scores).any(), "some cells were never in a test fold"
    return scores


def capture(score: np.ndarray, label: np.ndarray, share: float) -> float:
    """Share of positive cells inside the top-scoring `share` of cells (cells are equal area)."""
    top = np.argsort(-score, kind="stable")[: int(round(share * len(score)))]
    return float(label[top].sum() / label.sum())


def area_found(score: np.ndarray, label: np.ndarray) -> np.ndarray:
    """For each positive cell, the share of area searched (highest first) when it is reached."""
    rank = np.empty(len(score))
    rank[np.argsort(-score, kind="stable")] = np.arange(1, len(score) + 1)
    return rank[label == 1] / len(score)


def bootstrap_blocks(label: np.ndarray, blocks: np.ndarray, n_boot: int = N_BOOT) -> list[np.ndarray]:
    """Resampled positive-cell indices, drawing whole blocks with replacement (deposits cluster)."""
    rng = np.random.default_rng(SEED)
    pos_blocks = pd.Series(blocks[label == 1])
    groups = [np.flatnonzero(pos_blocks.to_numpy() == b) for b in pos_blocks.unique()]
    return [np.concatenate([groups[i] for i in rng.integers(0, len(groups), len(groups))]) for _ in range(n_boot)]


def evaluate(name: str, score: np.ndarray, label: np.ndarray, draws: list[np.ndarray]) -> dict:
    """AUC, PR-AUC, capture at 5/10/20 % of area and a block-bootstrap 95 % interval for capture at 10 %."""
    found = area_found(score, label)
    boot = [np.mean(found[d] <= 0.10) for d in draws]
    row = {"model": name, "roc_auc": roc_auc_score(label, score),
           "pr_auc": average_precision_score(label, score), "pr_auc_random": label.mean()}
    for share in AREA_SHARES:
        row[f"capture_{int(share * 100)}pct"] = capture(score, label, share)
    row["capture_10pct_ci_low"], row["capture_10pct_ci_high"] = np.percentile(boot, [2.5, 97.5])
    return row


def plot_success_curves(scores: dict, label: np.ndarray, draws: list[np.ndarray], banded: set) -> None:
    """Success-rate curves with 95 % block-bootstrap bands for the models in `banded`."""
    fig, ax = plt.subplots(figsize=(6.5, 5.5))
    grid = np.linspace(0, 1, 401)
    for name, score in scores.items():
        found = np.sort(area_found(score, label))
        line, = ax.step(grid, np.searchsorted(found, grid, side="right") / len(found), where="post", label=name)
        if name in banded:
            curves = np.array([np.searchsorted(np.sort(found_d), grid, side="right") / len(found_d)
                               for found_d in (area_found(score, label)[d] for d in draws[:500])])
            low, high = np.percentile(curves, [2.5, 97.5], axis=0)
            ax.fill_between(grid, low, high, step="post", alpha=0.15, color=line.get_color())
    ax.plot([0, 1], [0, 1], "k--", lw=0.8, label="random")
    for share in AREA_SHARES:
        ax.axvline(share, color="grey", lw=0.5, ls=":")
    ax.set(xlabel="Share of study area (highest scores first)", ylabel="Share of IOCG positive cells captured",
           title="Success-rate curves (out-of-fold, 50 km blocks)\nshaded: 95 % block-bootstrap band",
           xlim=(0, 1), ylim=(0, 1))
    ax.legend(loc="lower right", fontsize=8)
    fig.text(0.01, 0.005, ATTRIBUTION, fontsize=7)
    fig.savefig(OUT / "success_rate_curve.png", dpi=150, bbox_inches="tight")
    plt.close(fig)


# ---------------------------------------------------------------- explanations
def shap_explain(booster: lgb.Booster, X: pd.DataFrame) -> pd.DataFrame:
    """Per-cell SHAP contributions (log-odds); asserts they sum to the model's raw score."""
    explainer = shap.TreeExplainer(booster)
    values = explainer.shap_values(X)
    values = values[1] if isinstance(values, list) else values
    base = float(np.ravel(explainer.expected_value)[-1])
    gap = np.abs(values.sum(axis=1) + base - raw_score(booster, X.to_numpy())).max()
    assert gap < 1e-4, f"SHAP contributions do not sum to the score (max gap {gap})"
    print(f"SHAP sum-to-score test passed (max gap {gap:.2e})")
    return pd.DataFrame(values, columns=X.columns, index=X.index)


def baseline_decomposition(table: pd.DataFrame) -> pd.DataFrame:
    """Exact per-cell contributions of the baseline: log score = sum of 0.25 * log(component + EPS).

    Returns:
        One column per component: its log contribution minus the study-area mean (0 = average cell).
    """
    log_part = np.log(table[COMPONENTS] + EPS) / len(COMPONENTS)
    gap = np.abs(log_part.sum(axis=1) - np.log(table["baseline"])).max()
    assert gap < 1e-6, f"baseline contributions do not sum to log(baseline) (max gap {gap})"
    print(f"Baseline sum-to-score test passed (max gap {gap:.2e})")
    return log_part - log_part.mean()


def top_contributors(row: pd.Series, k: int = 3, sign: int = 1) -> str:
    """Names and values of the k largest positive (sign=1) or negative (sign=-1) contributions."""
    picked = (row * sign).sort_values(ascending=False).head(k)
    return "; ".join(f"{name} ({row[name]:+.2f})" for name in picked.index if row[name] * sign > 0)


def baseline_reason(row: pd.Series) -> str:
    """One-line geological reason from the two strongest baseline components."""
    first, second = row.sort_values(ascending=False).index[:2]
    return f"Strong {first} ({COMPONENT_WORDS[first]}) and {second} ({COMPONENT_WORDS[second]})"


def coverage_caveat(cell: pd.Series, drivers: list[str]) -> str:
    """Plain-language data-coverage caveats for one target."""
    notes = []
    if not cell["in_ga_boundary"]:
        notes.append("outside GA's investigation boundary: some proxies thinly mapped here")
    if SMOOTH_FEATURES & set(drivers):
        notes.append("driven partly by coarse regional-scale layers")
    if cell["trap_magnetite"] == 0 and cell["trap_hematite"] == 0:
        notes.append("no magnetite/hematite trap signal in the cell")
    return "; ".join(notes) or "consistent data coverage"


# ---------------------------------------------------------------- targets, failures, maps
def pick_targets(table: pd.DataFrame, deposits: pd.DataFrame, score_col: str) -> pd.DataFrame:
    """Highest-scoring cells >= MIN_FROM_DEPOSIT from deposits and >= MIN_BETWEEN_TARGETS apart.

    Returns:
        The N_TARGETS chosen cells, best first, with 'nearest_deposit_km'.
    """
    distance, _ = cKDTree(deposits[["x", "y"]].to_numpy()).query(table[["x", "y"]].to_numpy())
    pool = table.assign(nearest_deposit_km=distance / 1000)
    pool = pool[distance >= MIN_FROM_DEPOSIT].sort_values(score_col, ascending=False, kind="stable")
    chosen: list[int] = []
    for idx, row in pool.iterrows():
        if all(np.hypot(row.x - pool.at[c, "x"], row.y - pool.at[c, "y"]) >= MIN_BETWEEN_TARGETS for c in chosen):
            chosen.append(idx)
        if len(chosen) == N_TARGETS:
            break
    return pool.loc[chosen]


def target_table(targets: pd.DataFrame, contrib: pd.DataFrame, pct_col: str, baseline: bool) -> pd.DataFrame:
    """Target table: location, percentile, distance to deposits, drivers, reason and caveat."""
    lonlat = gpd.GeoSeries(gpd.points_from_xy(targets.x, targets.y), crs=CRS_METRIC).to_crs(SRC_CRS)
    rows = []
    for i, (idx, cell) in enumerate(targets.iterrows(), start=1):
        c = contrib.loc[idx]
        drivers = list(c.sort_values(ascending=False).index[:3])
        feature_drivers = (list(cell[FEATURE_NAMES].astype(float).sort_values(ascending=False).index[:3])
                           if baseline else drivers)
        rows.append({"target": f"T{i}", "cell_id": int(cell.cell_id),
                     "longitude": round(lonlat.x.iloc[i - 1], 4), "latitude": round(lonlat.y.iloc[i - 1], 4),
                     "score_percentile": round(cell[pct_col], 4),
                     "nearest_deposit_km": round(cell.nearest_deposit_km, 1),
                     "top_drivers": top_contributors(c),
                     "reason": baseline_reason(c) if baseline else "High " + ", ".join(drivers),
                     "coverage_caveat": coverage_caveat(cell, feature_drivers)})
    return pd.DataFrame(rows)


def failure_table(table: pd.DataFrame, deposits: pd.DataFrame, score: np.ndarray,
                  contrib: pd.DataFrame) -> pd.DataFrame:
    """Known deposit cells sorted from lowest score percentile, with what pulled each one down."""
    pct = pd.Series(score, index=table.index).rank(pct=True)
    names = deposits.groupby("cell_id")["Deposit"].apply("; ".join)
    pos = table.index[table["label"] == 1]
    return pd.DataFrame({
        "deposits": names.reindex(table.loc[pos, "cell_id"]).to_numpy(),
        "score_percentile": pct[pos].round(3).to_numpy(),
        "in_ga_boundary": table.loc[pos, "in_ga_boundary"].to_numpy(),
        "pulling_score_down": [top_contributors(contrib.loc[i], sign=-1) for i in pos],
    }).sort_values("score_percentile")


def plot_map(table: pd.DataFrame, deposits: pd.DataFrame, targets: pd.DataFrame,
             pct_col: str, title: str, path: Path) -> None:
    """Score-percentile map with known deposits, the 10 targets and the attribution line."""
    fig, ax = plt.subplots(figsize=(9, 7.5))
    sc = ax.scatter(table.x / 1000, table.y / 1000, c=table[pct_col], s=3, marker="s", cmap="viridis")
    fig.colorbar(sc, ax=ax, shrink=0.7, label="Score percentile (relative rank, not probability)")
    ax.scatter(deposits.x / 1000, deposits.y / 1000, marker="*", s=70, c="white", edgecolors="black",
               linewidths=0.6, label="Known IOCG deposits")
    ax.scatter(targets.x / 1000, targets.y / 1000, marker="o", s=90, facecolors="none", edgecolors="red",
               linewidths=1.5, label="Top 10 greenfield targets")
    for i, (_, t) in enumerate(targets.iterrows(), start=1):
        ax.annotate(f"T{i}", (t.x / 1000, t.y / 1000), xytext=(5, 5), textcoords="offset points",
                    color="red", fontsize=9, fontweight="bold")
    ax.set(xlabel="Easting (km, EPSG:3577)", ylabel="Northing (km, EPSG:3577)", title=title)
    ax.set_aspect("equal")
    ax.legend(loc="lower left", fontsize=8)
    fig.text(0.01, 0.005, ATTRIBUTION, fontsize=7)
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)


# ---------------------------------------------------------------- pipeline
def main() -> None:
    """Run validation, comparison, explanation, targets and failure analysis; write outputs/."""
    table = load_table()
    label, X = table["label"].to_numpy(), table[FEATURE_NAMES]
    print(f"{len(table):,} cells | {label.sum()} positive cells ({label.mean():.3%}) | "
          f"{table.block_id.nunique()} blocks")

    # 1. Headline folds and leakage checks
    folds = block_folds(table)
    fold_table = check_folds(table, folds)
    print(fold_table.to_string(index=False))

    # 2. Out-of-fold scores (spatial headline + random contrast)
    table["lgbm_oof"] = out_of_fold(table, folds)
    random_folds = list(StratifiedKFold(N_FOLDS, shuffle=True, random_state=SEED).split(X, label))
    table["lgbm_random_oof"] = out_of_fold(table, random_folds)

    # 3. Metrics on the same cells and positives; GA maps for comparison only
    draws = bootstrap_blocks(label, table["block_id"].to_numpy())
    scores = {"Baseline (GA weights, blind)": table["baseline"].to_numpy(),
              "LightGBM (spatial CV)": table["lgbm_oof"].to_numpy(),
              "GA final map (comparison only)": table["ga_final"].to_numpy(),
              "GA coverage map (comparison only)": table["ga_coverage"].to_numpy()}
    rows = [evaluate(n, s, label, draws) for n, s in scores.items()]
    rows.append(evaluate("LightGBM (random split, contrast only)", table["lgbm_random_oof"].to_numpy(), label, draws))
    metrics = pd.DataFrame(rows).round(3)
    print(metrics.to_string(index=False))
    plot_success_curves(scores, label, draws, banded={"Baseline (GA weights, blind)", "LightGBM (spatial CV)"})

    # 4. Sensitivity: same model, only the split changes
    methods = {"Random 5-fold (contrast only)": random_folds,
               "50 km blocks, no buffer": block_folds(table, buffer=0),
               "50 km blocks, 10 km buffer (HEADLINE)": folds,
               "50 km blocks, 25 km buffer": block_folds(table, buffer=25_000),
               "50 km blocks shifted 25 km": block_folds(table, shift=25_000),
               "100 km blocks": block_folds(table, block=100_000),
               "District transfer (inside <-> outside GA boundary)": district_folds(table)}
    sens = []
    for name, f in methods.items():
        row = evaluate(name, out_of_fold(table, f), label, draws)
        row["test/train positives per fold"] = ", ".join(f"{int(label[te].sum())}/{int(label[tr].sum())}"
                                                         for tr, te in f)
        sens.append(row)
    comparison = pd.DataFrame(sens).drop(columns="pr_auc_random").round(3)
    print(comparison.to_string(index=False))

    # 5. Final LightGBM on all cells + overfitting check (seen vs unseen)
    booster = fit_lgbm(X.to_numpy(), label)
    table["final_score"] = raw_score(booster, X.to_numpy())
    table["final_pct"] = table["final_score"].rank(pct=True)
    table["baseline_pct"] = table["baseline"].rank(pct=True)
    overfit = pd.DataFrame([evaluate("In-sample (final model, seen cells)", table["final_score"].to_numpy(),
                                     label, draws),
                            evaluate("Out-of-fold (spatial CV, unseen areas)", table["lgbm_oof"].to_numpy(),
                                     label, draws)]).round(3)
    print(overfit[["model", "roc_auc", "pr_auc", "capture_10pct"]].to_string(index=False))

    # 6. Explanations with sum-to-score tests
    contrib = shap_explain(booster, X)
    importance = contrib.abs().mean().sort_values(ascending=False).rename("mean_abs_shap")
    ax = importance[::-1].plot.barh(figsize=(6, 5), title="LightGBM mean |SHAP| per feature (log-odds)")
    ax.figure.text(0.01, 0.005, ATTRIBUTION, fontsize=7)
    ax.figure.savefig(OUT / "shap_importance.png", dpi=150, bbox_inches="tight")
    plt.close(ax.figure)
    base_contrib = baseline_decomposition(table)

    # 7. Targets: baseline (recommended, best validated) and LightGBM (comparison)
    deposits = pd.read_csv(OUT / "deposits_used.csv")
    base_targets = pick_targets(table, deposits, "baseline")
    lgbm_targets = pick_targets(table, deposits, "final_score")
    targets_baseline = target_table(base_targets, base_contrib, "baseline_pct", baseline=True)
    targets_lgbm = target_table(lgbm_targets, contrib, "final_pct", baseline=False)
    print(targets_baseline.to_string(index=False))
    plot_map(table, deposits, base_targets, "baseline_pct",
             "IOCG prospectivity (blind baseline) with top 10 greenfield targets", OUT / "targets_map_baseline.png")
    plot_map(table, deposits, lgbm_targets, "final_pct",
             "IOCG prospectivity (final LightGBM, comparison) with targets", OUT / "targets_map_lgbm.png")

    # 8. Failure analysis (out-of-fold for LightGBM; the baseline never saw labels)
    failures_lgbm = failure_table(table, deposits, table["lgbm_oof"].to_numpy(), contrib)
    failures_baseline = failure_table(table, deposits, table["baseline"].to_numpy(), base_contrib)

    # 9. Save
    fold_table.to_csv(OUT / "folds.csv", index=False)
    metrics.to_csv(OUT / "metrics.csv", index=False)
    comparison.to_csv(OUT / "validation_comparison.csv", index=False)
    overfit.to_csv(OUT / "overfit_check.csv", index=False)
    importance.to_csv(OUT / "feature_importance.csv")
    targets_baseline.to_csv(OUT / "targets_baseline.csv", index=False)
    targets_lgbm.to_csv(OUT / "targets_lgbm.csv", index=False)
    failures_baseline.to_csv(OUT / "failures_baseline.csv", index=False)
    failures_lgbm.to_csv(OUT / "failures_lgbm.csv", index=False)
    table[["cell_id", "baseline", "baseline_pct", "lgbm_oof", "lgbm_random_oof", "final_score", "final_pct"]] \
        .to_parquet(OUT / "scores.parquet", index=False)
    booster.save_model(str(OUT / "final_model.txt"))
    print("Saved results to", OUT)


if __name__ == "__main__":
    main()
