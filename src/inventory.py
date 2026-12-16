"""Step 1: inventory every layer in both geodatabases (rasters and vectors).

Reads layer headers only - no pixels or geometries are loaded.
Outputs: outputs/inventory.csv (rasters) and outputs/inventory_vectors.csv (vectors).
"""
import warnings
from pathlib import Path

import pandas as pd
import pyogrio
import pyogrio.errors
import rasterio
from rasterio.errors import NotGeoreferencedWarning

from config import INPUT_GDB, PROSPECTIVITY_GDB, OUT

# Opening the .gdb container itself (not a layer) has no map position; this warning is harmless.
warnings.filterwarnings("ignore", category=NotGeoreferencedWarning)


def list_raster_layers(gdb_path: Path) -> list[str]:
    """List the raster layers stored in a geodatabase.

    Args:
        gdb_path: path to a .gdb folder.
    Returns:
        Full GDAL path of each raster layer, e.g. 'OpenFileGDB:"...gdb":P1_norm_int'.
    """
    with rasterio.open(gdb_path) as gdb:
        return list(gdb.subdatasets)


def describe_raster(layer_path: str) -> dict:
    """Read one raster layer's header (not its pixels).

    Args:
        layer_path: full GDAL path of one raster layer.
    Returns:
        Layer facts: name, size, pixel size, CRS, bounds, NoData value and data type.
    """
    with rasterio.open(layer_path) as r:
        return {
            "layer": layer_path.split(":")[-1],
            "width": r.width,
            "height": r.height,
            "pixel_size": r.res[0],
            "crs": str(r.crs),
            "left": r.bounds.left,
            "right": r.bounds.right,
            "bottom": r.bounds.bottom,
            "top": r.bounds.top,
            "nodata": r.nodata,
            "dtype": r.dtypes[0],
        }


def raster_inventory(gdb_path: Path) -> pd.DataFrame:
    """Describe every raster layer in one geodatabase.

    Args:
        gdb_path: path to a .gdb folder.
    Returns:
        One row per raster layer, with the database name in the first column.
    """
    rows = [describe_raster(layer) for layer in list_raster_layers(gdb_path)]
    table = pd.DataFrame(rows)
    table.insert(0, "database", gdb_path.name)
    return table


def vector_inventory(gdb_path: Path) -> pd.DataFrame:
    """Describe every vector layer in one geodatabase (header only, no geometries).

    Args:
        gdb_path: path to a .gdb folder.
    Returns:
        One row per vector layer: name, geometry type, feature count, CRS and columns.
        Empty table if the database has no vector layers or cannot be opened as vector.
    """
    try:
        layers = pyogrio.list_layers(gdb_path)
    except pyogrio.errors.DataSourceError as error:
        print(f"No vector layers read from {gdb_path.name}: {error}")
        return pd.DataFrame()

    rows = []
    for name, geometry_type in layers:
        info = pyogrio.read_info(gdb_path, layer=name)
        rows.append({
            "database": gdb_path.name,
            "layer": name,
            "geometry": geometry_type,
            "n_features": info["features"],
            "crs": info["crs"],
            "columns": ", ".join(info["fields"]),
        })
    return pd.DataFrame(rows)


def main() -> None:
    """Inventory both geodatabases and save the raster and vector tables as CSV."""
    print("GDAL version:", rasterio.__gdal_version__)
    OUT.mkdir(exist_ok=True)

    rasters = pd.concat([raster_inventory(INPUT_GDB), raster_inventory(PROSPECTIVITY_GDB)])
    rasters.to_csv(OUT / "inventory.csv", index=False)
    print(f"{len(rasters)} raster layers -> {OUT / 'inventory.csv'}")

    vectors = pd.concat([vector_inventory(INPUT_GDB), vector_inventory(PROSPECTIVITY_GDB)])
    vectors.to_csv(OUT / "inventory_vectors.csv", index=False)
    print(f"\n{len(vectors)} vector layers -> {OUT / 'inventory_vectors.csv'}")
    print(vectors.to_string(index=False))


if __name__ == "__main__":
    main()