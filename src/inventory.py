"""Step 1: inventory every layer in both geodatabases (rasters and vectors).

Reads layer headers only - no pixels or geometries are loaded.
Outputs: outputs/inventory.csv (all layers: kind, geometry, fields, extent, resolution, CRS)
and outputs/inventory_vectors.csv (vector rows only, incl. the GA investigation-boundary shapefile).
"""
import warnings
from pathlib import Path

import pandas as pd
import pyogrio
import pyogrio.errors
import rasterio
from rasterio.errors import NotGeoreferencedWarning

from config import BOUNDARY_SHP, INPUT_GDB, PROSPECTIVITY_GDB, OUT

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
            "kind": "raster",
            "geometry": "grid (pixels)",
            "fields": f"single band, {r.dtypes[0]}",
            "resolution": f"{r.res[0]:.6f} deg (~{r.res[0] * 111.32e3 * 0.95:.0f} m at 18 S)",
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


def describe_vector(path: Path, layer: str | None = None) -> dict:
    """Read one vector layer's header (not its geometries).

    Args:
        path: a .gdb folder or a vector file such as a shapefile.
        layer: layer name inside a geodatabase; None for single-layer files.
    Returns:
        Layer facts in the same columns as describe_raster where they apply.
    """
    info = pyogrio.read_info(path, layer=layer, force_total_bounds=True)
    left, bottom, right, top = info["total_bounds"]
    return {
        "database": path.name,
        "layer": layer or path.stem,
        "kind": "vector",
        "geometry": info["geometry_type"],
        "fields": ", ".join(info["fields"]),
        "resolution": "n/a (vector)",
        "n_features": info["features"],
        "crs": info["crs"],
        "left": left, "right": right, "bottom": bottom, "top": top,
    }


def vector_inventory(gdb_path: Path) -> pd.DataFrame:
    """Describe every vector layer in one geodatabase (header only, no geometries).

    Args:
        gdb_path: path to a .gdb folder.
    Returns:
        One row per vector layer. Empty table if the database has no vector layers.
    """
    try:
        layers = pyogrio.list_layers(gdb_path)
    except pyogrio.errors.DataSourceError as error:
        # Recorded, not skipped (brief: "if a layer will not open, record it"). In IOCG_Prospectivity.gdb
        # the vector layer TISA_Investigation_Area uses Esri's compressed CDF format, which GDAL's
        # open-source OpenFileGDB driver cannot read; the same boundary ships as a shapefile (used instead).
        print(f"No vector layers read from {gdb_path.name}: {error}")
        return pd.DataFrame([{
            "database": gdb_path.name, "layer": "(vector layers)", "kind": "vector - not readable",
            "fields": f"pyogrio/OpenFileGDB (GDAL {pyogrio.__gdal_version_string__}) failed: {error}. "
                      "Boundary taken from TISA_Investigation_Area.shp instead.",
        }])
    return pd.DataFrame([describe_vector(gdb_path, name) for name, _ in layers])


def main() -> None:
    """Inventory both geodatabases and save the raster and vector tables as CSV."""
    print("GDAL version:", rasterio.__gdal_version__)
    OUT.mkdir(exist_ok=True)

    rasters = pd.concat([raster_inventory(INPUT_GDB), raster_inventory(PROSPECTIVITY_GDB)])
    vectors = pd.concat([vector_inventory(INPUT_GDB), vector_inventory(PROSPECTIVITY_GDB),
                         pd.DataFrame([describe_vector(BOUNDARY_SHP)])])   # GA investigation boundary
    vectors.to_csv(OUT / "inventory_vectors.csv", index=False)

    inventory = pd.concat([rasters, vectors], ignore_index=True)   # one table: rasters and vectors
    inventory.to_csv(OUT / "inventory.csv", index=False)
    print(f"{len(rasters)} raster + {len(vectors)} vector layers -> {OUT / 'inventory.csv'}")
    print(vectors.to_string(index=False))


if __name__ == "__main__":
    main()