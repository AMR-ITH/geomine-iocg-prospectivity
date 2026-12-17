"""GA's own maps averaged into the 5 km grid - for COMPARISON ONLY (never a feature or label).

Output: outputs/ga_scores.parquet (cell_id, ga_final, ga_coverage)
"""
import warnings
from pathlib import Path

import geopandas as gpd
import numpy as np
import pandas as pd
import rasterio
from rasterio.errors import NotGeoreferencedWarning
from rasterio.transform import Affine
from rasterio.warp import Resampling, reproject

from config import CRS_METRIC, OUT, PROSPECTIVITY_GDB, SRC_CRS
from features import grid_spec

warnings.filterwarnings("ignore", category=NotGeoreferencedWarning)
GA_LAYERS = {"ga_final": "IOCG_Final", "ga_coverage": "IOCG_C"}   # Comprehensive and Coverage final maps


def ga_layer_to_grid(gdb_path: Path, layer: str, transform: Affine, shape: tuple[int, int]) -> np.ndarray:
    """Average one GA map into the 5 km grid, ignoring its NoData value.

    Args:
        gdb_path: path to IOCG_Prospectivity.gdb.
        layer: raster name, e.g. "IOCG_Final".
        transform: 5 km grid transform (metres).
        shape: (rows, cols) of the 5 km grid.
    Returns:
        2-D array of GA scores per cell (GA's own scale, not rescaled).
    """
    with rasterio.open(gdb_path) as gdb:
        path = next(p for p in gdb.subdatasets if p.endswith(":" + layer))
    out = np.full(shape, np.nan, dtype="float32")
    with rasterio.open(path) as src:
        reproject(source=rasterio.band(src, 1), destination=out, src_transform=src.transform,
                  src_crs=SRC_CRS, src_nodata=src.nodata, dst_transform=transform, dst_crs=CRS_METRIC,
                  dst_nodata=np.nan, resampling=Resampling.average, num_threads=2)
    return out


def main() -> None:
    """Average both GA final maps into the grid cells and save them."""
    cells = gpd.read_file(OUT / "grid.gpkg")
    transform, shape = grid_spec()
    rows, cols = cells["row"].to_numpy(), cells["col"].to_numpy()
    scores = pd.DataFrame({"cell_id": cells["cell_id"].to_numpy()})
    for column, layer in GA_LAYERS.items():
        scores[column] = ga_layer_to_grid(PROSPECTIVITY_GDB, layer, transform, shape)[rows, cols]
    assert scores.notna().all().all(), "GA scores missing for some cells"
    scores.to_parquet(OUT / "ga_scores.parquet", index=False)
    print(scores.describe().round(4).to_string())
    print("Saved", OUT / "ga_scores.parquet")


if __name__ == "__main__":
    main()
