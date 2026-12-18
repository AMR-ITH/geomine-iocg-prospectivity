"""Nested Optuna tuning of LightGBM under spatial CV (honest), plus hard transfer tests.

For each outer fold, Optuna tunes on an inner spatial CV built only from the outer training cells;
the outer test cells only score the chosen settings. A non-nested run (tuned on the outer folds)
is reported as a contrast to measure selection optimism.

Finally trains the tuned model on all cells: full-dataset vs out-of-fold check, SHAP, top 10 targets, map.

Run:  uv run python src/tune.py   (after model.py; ~5-10 min)
"""
from __future__ import annotations

import lightgbm as lgb
import numpy as np
import optuna
import pandas as pd
from sklearn.metrics import roc_auc_score

import model as m

N_TRIALS = 30
REGIONAL = ["path_crustal_boundary", "path_litho_boundary", "eng_deep_underplate"]
FEATURE_SETS = {"all_13": m.FEATURE_NAMES, "no_regional": [f for f in m.FEATURE_NAMES if f not in REGIONAL]}
optuna.logging.set_verbosity(optuna.logging.WARNING)


def suggest_params(trial: optuna.Trial) -> tuple[dict, str]:
    """Search space: tree size, learning, regularisation, monotone constraints and feature set.

    Returns:
        (LightGBM parameters, feature-set name).
    """
    feature_set = trial.suggest_categorical("feature_set", list(FEATURE_SETS))
    params = dict(
        n_estimators=trial.suggest_int("n_estimators", 50, 500, step=50),
        learning_rate=trial.suggest_float("learning_rate", 0.01, 0.2, log=True),
        num_leaves=trial.suggest_int("num_leaves", 2, 15),
        min_child_samples=trial.suggest_int("min_child_samples", 5, 100, log=True),
        subsample=trial.suggest_float("subsample", 0.5, 1.0), subsample_freq=1,
        colsample_bytree=trial.suggest_float("colsample_bytree", 0.4, 1.0),
        reg_lambda=trial.suggest_float("reg_lambda", 1e-3, 50.0, log=True),
        is_unbalance=True, random_state=m.SEED, verbose=-1,
    )
    if trial.suggest_categorical("monotone", [False, True]):   # ingredients may only raise prospectivity
        params["monotone_constraints"] = [1] * len(FEATURE_SETS[feature_set])
    return params, feature_set


def oof_scores(table: pd.DataFrame, folds: list, params: dict, features: list[str]) -> np.ndarray:
    """Pooled out-of-fold log-odds scores for one set of parameters."""
    X, y = table[features].to_numpy(), table["label"].to_numpy()
    scores = np.full(len(table), np.nan)
    for train, test in folds:
        booster = lgb.LGBMClassifier(**params).fit(X[train], y[train]).booster_
        scores[test] = booster.predict(X[test], raw_score=True)
    return scores


def tune(table: pd.DataFrame, folds: list) -> optuna.Study:
    """Seeded TPE search maximising pooled out-of-fold AUC on the given folds."""
    def objective(trial: optuna.Trial) -> float:
        params, fset = suggest_params(trial)
        return roc_auc_score(table["label"], oof_scores(table, folds, params, FEATURE_SETS[fset]))

    study = optuna.create_study(direction="maximize", sampler=optuna.samplers.TPESampler(seed=m.SEED))
    study.optimize(objective, n_trials=N_TRIALS, show_progress_bar=False)
    return study


def best_params(study: optuna.Study) -> tuple[dict, str]:
    """Rebuild the LightGBM parameters and feature set of the best trial."""
    return suggest_params(optuna.trial.FixedTrial(study.best_params))


def nested_optuna(table: pd.DataFrame, outer_folds: list) -> tuple[np.ndarray, pd.DataFrame]:
    """Tune inside each outer training set (inner 50 km block CV); score the untouched outer test cells.

    Returns:
        (outer out-of-fold scores, chosen settings per outer fold).
    """
    label = table["label"].to_numpy()
    scores, chosen = np.full(len(table), np.nan), []
    for k, (train, test) in enumerate(outer_folds):
        inner = table.iloc[train].reset_index(drop=True)
        study = tune(inner, m.block_folds(inner))
        params, fset = best_params(study)
        X = table[FEATURE_SETS[fset]].to_numpy()
        booster = lgb.LGBMClassifier(**params).fit(X[train], label[train]).booster_
        scores[test] = booster.predict(X[test], raw_score=True)
        chosen.append({"outer_fold": k, "inner_auc": round(study.best_value, 3), **study.best_params})
        print(f"  outer fold {k}: inner AUC {study.best_value:.3f}", flush=True)
    return scores, pd.DataFrame(chosen)


def main() -> None:
    """Nested tuning on the headline folds, non-nested contrast, and nested hard tests; write CSVs."""
    table = m.load_table()
    label = table["label"].to_numpy()
    folds = m.block_folds(table)
    m.check_folds(table, folds)
    draws = m.bootstrap_blocks(label, table["block_id"].to_numpy())

    print("Nested Optuna, headline folds", flush=True)
    nested, chosen = nested_optuna(table, folds)
    print("Non-nested Optuna (contrast)", flush=True)
    study_outer = tune(table, folds)
    params_outer, fset_outer = best_params(study_outer)
    results = pd.DataFrame([
        m.evaluate("Baseline, blind (reference)", table["baseline"].to_numpy(), label, draws),
        m.evaluate("LightGBM fixed settings", oof_scores(table, folds, m.LGB_PARAMS, m.FEATURE_NAMES), label, draws),
        m.evaluate("LightGBM + Optuna, NESTED (honest)", nested, label, draws),
        m.evaluate("LightGBM + Optuna, non-nested (contrast, optimistic)",
                   oof_scores(table, folds, params_outer, FEATURE_SETS[fset_outer]), label, draws),
    ]).drop(columns="pr_auc_random").round(3)
    print(results.to_string(index=False))

    # Success-rate curves for every model and GA's map, each with a 95 % block-bootstrap band
    curves = {"LightGBM, nested Optuna (headline)": nested,
              "Baseline (GA weights, blind)": table["baseline"].to_numpy(),
              "LightGBM, fixed settings": oof_scores(table, folds, m.LGB_PARAMS, m.FEATURE_NAMES),
              "GA final map (comparison only)": table["ga_final"].to_numpy()}
    m.plot_success_curves(curves, label, draws, banded=set(curves))
    pd.DataFrame({"cell_id": table["cell_id"], "lgbm_tuned_oof": nested}).to_parquet(
        m.OUT / "tuned_oof_scores.parquet", index=False)

    print("Hard tests (nested)", flush=True)
    district = m.district_folds(table)
    hard = pd.DataFrame([
        m.evaluate("District transfer, fixed settings",
                   oof_scores(table, district, m.LGB_PARAMS, m.FEATURE_NAMES), label, draws),
        m.evaluate("District transfer, nested Optuna", nested_optuna(table, district)[0], label, draws),
        m.evaluate("25 km buffer, nested Optuna",
                   nested_optuna(table, m.block_folds(table, buffer=25_000))[0], label, draws),
    ]).drop(columns="pr_auc_random").round(3)
    print(hard.to_string(index=False))

    results.to_csv(m.OUT / "optuna_results.csv", index=False)
    chosen.to_csv(m.OUT / "optuna_chosen_per_fold.csv", index=False)
    hard.to_csv(m.OUT / "optuna_hard_tests.csv", index=False)
    print("Saved optuna_results.csv, optuna_chosen_per_fold.csv, optuna_hard_tests.csv")

    final_tuned_model(table, label, folds, draws, params_outer, fset_outer, nested,
                      results.loc[3, "roc_auc"], study_outer.best_params)


def final_tuned_model(table: pd.DataFrame, label: np.ndarray, folds: list, draws: list,
                      params: dict, fset: str, nested: np.ndarray, non_nested_auc: float,
                      best: dict) -> None:
    """Final tuned LightGBM on all cells: overfitting check, SHAP, top 10 targets and map.

    Args:
        table: cell table from model.load_table().
        label: 0/1 labels.
        folds: headline spatial folds.
        draws: block-bootstrap draws.
        params: LightGBM settings chosen by non-nested Optuna on all cells.
        fset: chosen feature-set name.
        nested: nested out-of-fold scores (honest).
        non_nested_auc: out-of-fold AUC of exactly these settings (optimistic).
        best: Optuna's best_params, saved for the record.
    """
    features = FEATURE_SETS[fset]
    X = table[features]
    booster = lgb.LGBMClassifier(**params).fit(X.to_numpy(), label).booster_
    table["tuned_score"] = m.raw_score(booster, X.to_numpy())
    table["tuned_pct"] = table["tuned_score"].rank(pct=True)

    # Overfitting check: full dataset (seen cells) vs spatial CV out-of-fold (unseen areas)
    X_fixed = table[m.FEATURE_NAMES].to_numpy()
    fixed_full = m.raw_score(m.fit_lgbm(X_fixed, label), X_fixed)
    fit_check = pd.DataFrame([
        m.evaluate("Fixed LightGBM, full dataset (seen)", fixed_full, label, draws),
        m.evaluate("Fixed LightGBM, spatial CV OOF (unseen)",
                   oof_scores(table, folds, m.LGB_PARAMS, m.FEATURE_NAMES), label, draws),
        m.evaluate("Tuned LightGBM, full dataset (seen)", table["tuned_score"].to_numpy(), label, draws),
        m.evaluate("Tuned LightGBM, spatial CV OOF, nested (unseen, honest)", nested, label, draws),
    ]).drop(columns="pr_auc_random").round(3)
    fit_check["note"] = ["", "", "", f"same settings, non-nested OOF AUC {non_nested_auc:.3f} (optimistic)"]
    print(fit_check[["model", "roc_auc", "pr_auc", "capture_10pct"]].to_string(index=False))
    print(f"AUC gap seen - unseen: fixed {fit_check.roc_auc[0] - fit_check.roc_auc[1]:+.3f}, "
          f"tuned {fit_check.roc_auc[2] - fit_check.roc_auc[3]:+.3f}")

    # SHAP (with sum-to-score test), targets, map
    contrib = m.shap_explain(booster, X)
    deposits = pd.read_csv(m.OUT / "deposits_used.csv")
    targets = m.pick_targets(table, deposits, "tuned_score")
    targets_tuned = m.target_table(targets, contrib, "tuned_pct", baseline=False)
    print(targets_tuned.to_string(index=False))
    m.plot_map(table, deposits, targets, "tuned_pct",
               "IOCG prospectivity (tuned LightGBM) with targets", m.OUT / "targets_map_tuned.png")

    fit_check.to_csv(m.OUT / "fit_check_fixed_vs_tuned.csv", index=False)
    targets_tuned.to_csv(m.OUT / "targets_tuned.csv", index=False)

    contrib.abs().mean().sort_values(ascending=False).rename("mean_abs_shap").to_csv(
        m.OUT / "feature_importance_tuned.csv")
    pd.Series(best).to_csv(m.OUT / "tuned_final_settings.csv", header=["value"])
    print("Saved fit_check_fixed_vs_tuned.csv, targets_tuned.csv, targets_map_tuned.png, "
          "feature_importance_tuned.csv, tuned_final_settings.csv")


if __name__ == "__main__":
    main()