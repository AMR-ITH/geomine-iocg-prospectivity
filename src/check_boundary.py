"""Step 1d: inspect the study-area boundary and draw it over one raster layer."""
import warnings

import geopandas as gpd
import matplotlib.pyplot as plt
import numpy as np
import rasterio
from rasterio.enums import Resampling
from rasterio.errors import NotGeoreferencedWarning

from config import BOUNDARY_SHP, INPUT_GDB, OUT

warnings.filterwarnings("ignore", category=NotGeoreferencedWarning)
SHRINK = 10                      # read the raster at 1/10 size for a quick picture
LAYER = "P1_norm_int"            # faults: only on land, so the coastline shows up


def describe_boundary(boundary: gpd.GeoDataFrame) -> None:
    """Print the boundary's CRS, extent, number of shapes and points, and area.

    Args:
        boundary: the study-area polygon(s) as read from the shapefile.
    """
    n_points = sum(len(geom.exterior.coords) for geom in boundary.explode().geometry)
    area_km2 = boundary.to_crs("EPSG:3577").area.sum() / 1e6
    print("CRS:", boundary.crs)
    print("Bounds (minx, miny, maxx, maxy):", np.round(boundary.total_bounds, 3))
    print("Shapes:", len(boundary), "| corner points:", n_points)
    print(f"Area: {area_km2:,.0f} km2")
    print("Columns:", list(boundary.columns))


def read_small_layer(gdb_path, layer: str) -> tuple[np.ndarray, tuple]:
    """Read one raster layer at 1/SHRINK size.

    Args:
        gdb_path: path to the input .gdb.
        layer: raster layer name, e.g. "P1_norm_int".
    Returns:
        (2-D array of values, extent as (left, right, bottom, top) for plotting).
    """
    with rasterio.open(gdb_path) as gdb:
        path = next(p for p in gdb.subdatasets if p.endswith(layer))
        print(p for p in gdb.subdatasets if p.endswith(layer))
    with rasterio.open(path) as r:
        values = r.read(1, out_shape=(r.height // SHRINK, r.width // SHRINK),
                        resampling=Resampling.nearest)
        extent = (r.bounds.left, r.bounds.right, r.bounds.bottom, r.bounds.top)
    return values, extent


def plot_boundary(boundary: gpd.GeoDataFrame, values: np.ndarray, extent: tuple) -> None:
    """Draw the raster with the boundary outline on top and save it as a PNG.

    Args:
        boundary: study-area polygon(s).
        values: raster values from read_small_layer.
        extent: raster extent (left, right, bottom, top).
    """
    fig, ax = plt.subplots(figsize=(9, 8))
    ax.imshow(values, extent=extent, cmap="Greys")
    boundary.to_crs("EPSG:4283").boundary.plot(ax=ax, color="red", linewidth=1.5)
    ax.set(title=f"Study boundary (red) over {LAYER}", xlabel="Longitude", ylabel="Latitude")
    fig.savefig(OUT / "boundary_check.png", dpi=120, bbox_inches="tight")
    print("Saved", OUT / "boundary_check.png")


def main() -> None:
    """Describe the boundary and save a picture of it over the faults layer."""
    boundary = gpd.read_file(BOUNDARY_SHP)
    describe_boundary(boundary)
    values, extent = read_small_layer(INPUT_GDB, LAYER)
    plot_boundary(boundary, values, extent)


if __name__ == "__main__":
    main()