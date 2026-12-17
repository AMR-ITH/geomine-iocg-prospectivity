"""Step 4 (blind step): transparent baseline score from GA's published weights.

Uses no deposit data. Must be committed to Git BEFORE Appendix A is opened.
Output: outputs/baseline_scores.csv
"""
import numpy as np
import pandas as pd

from config import LAYERS, OUT

COMPONENTS = ["source", "energy", "pathway", "trap"]
EPSILON = 0.01   # 1% of each component's maximum: a missing ingredient gives a low, not tied-at-zero, score


def component_scores(raw: pd.DataFrame) -> pd.DataFrame:
    """GA-weighted average of each component's layers, scaled so the top cell = 1.

    Args:
        raw: per-cell layer means (outputs/raw_layers.parquet), values 0-1.
    Returns:
        One row per cell: cell_id and one 0-1 score per component.
    """
    scores = pd.DataFrame({"cell_id": raw["cell_id"]})
    for component in COMPONENTS:
        codes = [code for code, (comp, _) in LAYERS.items() if comp == component]
        weights = np.array([LAYERS[code][1] for code in codes])
        score = raw[codes].to_numpy() @ weights / weights.sum()
        scores[component] = score / score.max()
    return scores


def baseline_score(components: pd.DataFrame) -> np.ndarray:
    """Geometric mean of the four component scores (multiplicative: all ingredients needed).

    Args:
        components: output of component_scores.
    Returns:
        One baseline score per cell.
    """
    values = components[COMPONENTS].to_numpy() + EPSILON
    return np.exp(np.log(values).mean(axis=1))


def main() -> None:
    """Score every cell with the baseline and save the result."""
    raw = pd.read_parquet(OUT / "raw_layers.parquet")
    scores = component_scores(raw)
    scores["baseline"] = baseline_score(scores)
    scores["baseline_pct"] = scores["baseline"].rank(pct=True).round(4)   # percentile 0-1
    scores.to_csv(OUT / "baseline_scores.csv", index=False)

    print(scores[COMPONENTS + ["baseline"]].describe().round(3).to_string())
    print(f"\nCells with trap = 0: {(scores['trap'] == 0).mean():.1%}")
    print("Saved", OUT / "baseline_scores.csv")


if __name__ == "__main__":
    main()