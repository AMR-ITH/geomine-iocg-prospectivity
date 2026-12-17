"""Step 5: build labels from Appendix A, using Appendix C to decide which types count as IOCG.

Every filter is recorded with the count left after it. One positive per 5 km cell.
Outputs: outputs/labels.parquet, outputs/deposits_used.csv, outputs/label_counts.csv
"""
import geopandas as gpd
import numpy as np
import pandas as pd

from config import APPENDIX_A, APPENDIX_C, CELL_SIZE, CRS_METRIC, OUT, SRC_CRS
from grid import load_study_area

IOCG_GROUPS = ["Iron oxide copper-gold", "Iron oxide apatite"]   # Appendix C groups 801 and 802


def iocg_types(path) -> list[str]:
    """Deposit types that belong to the IOCG family, read from Appendix C.

    Args:
        path: Appendix C workbook.
    Returns:
        Deposit type names in groups 801 (IOCG) and 802 (iron oxide-apatite).
    """
    classes = pd.read_excel(path)
    return classes.loc[classes["Deposit_Group"].isin(IOCG_GROUPS), "Deposit_Type"].tolist()


def decimals(value: float) -> int:
    """Number of decimal places in a coordinate as stored (a proxy for its precision)."""
    text = repr(float(value))
    return len(text.split(".")[1].rstrip("0")) if "." in text else 0


def select_iocg(deposits: pd.DataFrame, types: list[str], counts: list) -> pd.DataFrame:
    """Keep deposits whose principal type, or primary (type 1) type, is in the IOCG family.

    Type 1 catches deposits whose principal entry is the supergene cap of an IOCG deposit.

    Args:
        deposits: Appendix A 'Australia' sheet.
        types: output of iocg_types.
        counts: list that receives (step, count) records.
    Returns:
        IOCG deposits, with an 'iocg_basis' column saying which type matched.
    """
    counts.append(("All deposits in Appendix A", len(deposits)))
    deposits = deposits.dropna(subset=["Longitude", "Latitude"])
    counts.append(("With coordinates", len(deposits)))

    principal = deposits["Principal deposit type"].isin(types)
    primary = deposits["Deposit type 1"].isin(types)
    iocg = deposits[principal | primary].copy()
    iocg["iocg_basis"] = np.where(principal[iocg.index], "principal type", "type 1 (principal = supergene)")
    counts.append(("IOCG family type (Appendix C 801/802), principal or type 1", len(iocg)))
    return iocg


def snap_to_cells(iocg: pd.DataFrame, cells: gpd.GeoDataFrame, counts: list) -> gpd.GeoDataFrame:
    """Keep deposits inside the study area and attach the 5 km cell each one falls in.

    Args:
        iocg: output of select_iocg.
        cells: the 5 km grid.
        counts: list that receives (step, count) records.
    Returns:
        One row per deposit inside the study area, with its cell_id.
    """
    points = gpd.GeoDataFrame(iocg, geometry=gpd.points_from_xy(iocg["Longitude"], iocg["Latitude"]),
                              crs=SRC_CRS).to_crs(CRS_METRIC)
    points = points[points.within(load_study_area().union_all())]
    counts.append(("Inside the study area", len(points)))

    # Nearest cell (within one cell width): a deposit near the study-area edge whose own cell
    # centre falls just outside the area is assigned to the adjacent cell instead of being lost.
    joined = gpd.sjoin_nearest(points, cells[["cell_id", "in_ga_boundary", "geometry"]],
                               how="inner", max_distance=CELL_SIZE, distance_col="snap_distance_m")
    joined = joined[~joined.index.duplicated(keep="first")]      # a point on a cell edge counts once
    counts.append(("Snapped to a 5 km cell", len(joined)))
    return joined


def build_labels(deposits: gpd.GeoDataFrame, cells: gpd.GeoDataFrame, counts: list) -> pd.DataFrame:
    """One row per cell: label 1 if any IOCG deposit falls in it, else 0 (unlabelled).

    Args:
        deposits: output of snap_to_cells.
        cells: the 5 km grid.
        counts: list that receives (step, count) records.
    Returns:
        cell_id, label, n_deposits, deposit names.
    """
    per_cell = deposits.groupby("cell_id").agg(n_deposits=("Deposit", "size"),
                                                deposits=("Deposit", lambda s: "; ".join(s)))
    labels = cells[["cell_id"]].merge(per_cell, on="cell_id", how="left")
    labels["n_deposits"] = labels["n_deposits"].fillna(0).astype(int)
    labels["label"] = (labels["n_deposits"] > 0).astype(int)
    counts.append(("Positive cells (one per cell, duplicates merged)", int(labels["label"].sum())))
    return labels[["cell_id", "label", "n_deposits", "deposits"]]


def main() -> None:
    """Filter Appendix A to IOCG deposits in the study area, snap to cells, save labels and counts."""
    counts: list[tuple[str, int]] = []
    cells = gpd.read_file(OUT / "grid.gpkg")
    appendix_a = pd.read_excel(APPENDIX_A, sheet_name="Australia")

    iocg = select_iocg(appendix_a, iocg_types(APPENDIX_C), counts)
    deposits = snap_to_cells(iocg, cells, counts)
    labels = build_labels(deposits, cells, counts)

    dp = pd.concat([deposits["Longitude"].map(decimals), deposits["Latitude"].map(decimals)], axis=1).min(axis=1)
    worst_km = 0.5 * 10.0 ** (-dp.min()) * 111
    print(f"Coordinate precision: {dp.min()}-{dp.max()} decimals; worst case about ±{worst_km:.2f} km "
          f"(cell = 5 km)")

    n_pos, n_all = int(labels["label"].sum()), len(labels)
    print(f"Class balance: {n_pos} positive cells of {n_all:,} ({n_pos / n_all:.3%}); "
          f"{n_all - n_pos:,} unlabelled (not confirmed negatives)")
    inside = deposits.groupby("in_ga_boundary").size().to_dict()
    print("Deposits inside / outside GA investigation boundary:", inside)

    table = pd.DataFrame(counts, columns=["step", "count"])
    print("\n" + table.to_string(index=False))
    print("\nCells with more than one deposit:")
    print(labels[labels["n_deposits"] > 1][["cell_id", "n_deposits", "deposits"]].to_string(index=False))

    table.to_csv(OUT / "label_counts.csv", index=False)
    labels.to_parquet(OUT / "labels.parquet", index=False)
    deposits.drop(columns="geometry").assign(x=deposits.geometry.x, y=deposits.geometry.y)[
        ["Deposit", "Principal deposit type", "Deposit type 1", "iocg_basis", "District",
         "Longitude", "Latitude", "x", "y", "cell_id", "snap_distance_m", "in_ga_boundary"]
    ].to_csv(OUT / "deposits_used.csv", index=False)
    print("\nSaved labels.parquet, deposits_used.csv, label_counts.csv")


if __name__ == "__main__":
    main()