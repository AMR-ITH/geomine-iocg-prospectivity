"""Step 3: average every GA input layer into the 5 km grid and build the feature table.

Outputs: outputs/raw_layers.parquet, outputs/features.parquet,
         outputs/data_dictionary.csv, outputs/features_qc.csv
"""
import time
import warnings
from pathlib import Path

import geopandas as gpd
import numpy as np
import pandas as pd
import rasterio
from rasterio.errors import NotGeoreferencedWarning
from rasterio.transform import Affine, from_origin
from rasterio.warp import Resampling, reproject
from grid import grid_origin, load_study_area
from config import (BOUNDARY_SHP, CELL_SIZE, COVERAGE_LAYERS, CRS_METRIC, FEATURES,
                    GRADED_LAYERS, INPUT_GDB, LAYERS, OUT, SRC_CRS)
from grid import grid_origin, load_study_area

warnings.filterwarnings("ignore", category=NotGeoreferencedWarning)


def layer_paths(gdb_path: Path) -> dict[str, str]:
    """Map each layer code (e.g. 'P1') to its full path inside the .gdb.

    Args:
        gdb_path: path to the input .gdb.
    Returns:
        {layer code: full GDAL layer path}.
    """
    with rasterio.open(gdb_path) as gdb:
        return {p.split(":")[-1].replace("_norm_int", ""): p for p in gdb.subdatasets}


def grid_spec() -> tuple[Affine, tuple[int, int]]:
    """Return the 5 km grid as a raster definition (same rows/cols as grid.gpkg).

    Returns:
        (transform of the 5 km grid in CRS_METRIC, (number of rows, number of columns)).
    """
    xmin, ymax, ncols, nrows = grid_origin(load_study_area(), CELL_SIZE)
    return from_origin(xmin, ymax, CELL_SIZE, CELL_SIZE), (nrows, ncols)


def layer_to_grid(layer_path: str, transform: Affine, shape: tuple[int, int]) -> np.ndarray:
    """Reproject one layer from degrees onto the 5 km grid, averaging pixels per cell.

    Args:
        layer_path: full path of one raster layer.
        transform: 5 km grid transform (metres).
        shape: (rows, cols) of the 5 km grid.
    Returns:
        2-D array (rows, cols), values scaled 0-1 (layer value / 1000).
    """
    out = np.full(shape, np.nan, dtype="float32")
    with rasterio.open(layer_path) as src:
        reproject(source=rasterio.band(src, 1), destination=out,
                  src_transform=src.transform, src_crs=SRC_CRS,
                  dst_transform=transform, dst_crs=CRS_METRIC, dst_nodata=np.nan,
                  resampling=Resampling.average, num_threads=2)
    return out / 1000.0


def build_raw_table(cells: gpd.GeoDataFrame) -> pd.DataFrame:
    """Average all 31 GA layers into the grid cells.

    Args:
        cells: the 5 km grid (needs 'row' and 'col').
    Returns:
        One row per cell, one column per layer code, values 0-1.
    """
    paths = layer_paths(INPUT_GDB)
    transform, shape = grid_spec()
    rows, cols = cells["row"].to_numpy(), cells["col"].to_numpy()
    raw = pd.DataFrame({"cell_id": cells["cell_id"].to_numpy()})
    for code in LAYERS:
        start = time.time()
        raw[code] = layer_to_grid(paths[code], transform, shape)[rows, cols]
        print(f"  {code:5s} done in {time.time() - start:5.1f} s")
    return raw


def combine_features(raw: pd.DataFrame) -> pd.DataFrame:
    """Combine layers into model features: GA-weighted sum divided by the family's largest weight.

    Classes within a family are mutually exclusive (checked: their sum is at most 1 in every cell),
    so 1.0 = the whole cell lies in the strongest class; the result is capped at 1.

    Args:
        raw: output of build_raw_table.
    Returns:
        One row per cell, one column per feature in FEATURES, values 0-1.
    """
    features = pd.DataFrame({"cell_id": raw["cell_id"]})
    for name, codes in FEATURES.items():
        weights = np.array([LAYERS[c][1] for c in codes])
        features[name] = np.clip(raw[codes].to_numpy() @ weights / weights.max(), 0, 1)
    return features


def data_dictionary() -> pd.DataFrame:
    """Describe every feature: source layers, component, transformation, units.

    Returns:
        One row per feature.
    """
    rows = []
    for name, codes in FEATURES.items():
        graded = any(c in GRADED_LAYERS for c in codes)
        rows.append({
            "feature": name,
            "component": LAYERS[codes[0]][0],
            "source_layers": ", ".join(f"{c}_norm_int" for c in codes),
            "transformation": ("mean of layer value in 5 km cell / 1000" if len(codes) == 1
                               else "GA-weighted sum of per-layer cell means / largest weight, capped at 1"),
            "units": ("normalised score 0-1" if graded
                      else "fraction of cell meeting the criterion, 0-1"),
            "cover_robust": all(c in COVERAGE_LAYERS for c in codes),
        })
    return pd.DataFrame(rows)


def quality_check(features: pd.DataFrame) -> pd.DataFrame:
    """Summarise each feature and stop if any value is missing or outside 0-1.

    Args:
        features: output of combine_features.
    Returns:
        One row per feature: min, max, mean, missing count, share of cells > 0.
    """
    values = features.drop(columns="cell_id")
    qc = pd.DataFrame({
        "min": values.min(), "max": values.max(), "mean": values.mean(),
        "missing": values.isna().sum(), "share_nonzero": (values > 0).mean(),
    }).round(3)
    assert qc["missing"].sum() == 0, "Missing values found in features"
    assert (qc["min"] >= 0).all() and (qc["max"] <= 1.0001).all(), "Feature outside 0-1"
    return qc


def coverage_by_zone(features: pd.DataFrame, cells: gpd.GeoDataFrame) -> pd.DataFrame:
    """Share of cells with a non-zero value, inside vs outside GA's investigation boundary.

    A feature that is ~0 outside but common inside would mean GA's layer has no data there.

    Args:
        features: output of combine_features.
        cells: the grid, with the in_ga_boundary flag.
    Returns:
        One row per feature: share non-zero outside and inside GA's boundary.
    """
    zone = cells[["cell_id", "in_ga_boundary"]].merge(features, on="cell_id")
    cover = zone.drop(columns="cell_id").groupby("in_ga_boundary").agg(lambda s: (s > 0).mean()).T
    cover.columns = ["outside_GA_boundary", "inside_GA_boundary"]
    return cover.round(3)

def main() -> None:
    """Build raw layers and features for every grid cell, then save them with QC and dictionary."""
    cells = gpd.read_file(OUT / "grid.gpkg")
    print(f"Averaging {len(LAYERS)} layers into {len(cells):,} cells ...")
    raw = build_raw_table(cells)
    features = combine_features(raw)

    info = cells[["cell_id", "row", "col", "x", "y"]]
    raw.to_parquet(OUT / "raw_layers.parquet", index=False)
    info.merge(features, on="cell_id").to_parquet(OUT / "features.parquet", index=False)
    data_dictionary().to_csv(OUT / "data_dictionary.csv", index=False)

    qc = quality_check(features)
    qc.to_csv(OUT / "features_qc.csv")
    print(qc.to_string())
    print(f"\nSaved {features.shape[1] - 1} features for {len(features):,} cells.")

    cover = coverage_by_zone(features, cells)
    cover.to_csv(OUT / "coverage_by_zone.csv")
    print("\nShare of cells non-zero, outside vs inside GA boundary:")
    print(cover.to_string())


if __name__ == "__main__":
    main()