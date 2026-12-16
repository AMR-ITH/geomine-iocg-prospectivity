"""QC figure: several input layers side by side, masked to the study boundary."""
import warnings

import geopandas as gpd
import matplotlib.pyplot as plt
import numpy as np
import rasterio
from affine import Affine
from rasterio.enums import Resampling
from rasterio.errors import NotGeoreferencedWarning
from rasterio.features import geometry_mask

from config import BOUNDARY_SHP, INPUT_GDB, OUT

warnings.filterwarnings("ignore", category=NotGeoreferencedWarning)
SHRINK = 10
LAYERS = ["P1_norm_int", "S2_norm_int", "T1b1_norm_int",
          "T2_norm_int", "S6_norm_int", "P3_norm_int"]


def layer_path(gdb_path, layer: str) -> str:
    """Return the full GDAL path of one layer inside the .gdb.

    Args:
        gdb_path: path to the input .gdb.
        layer: layer name, e.g. "P1_norm_int".
    Returns:
        Full GDAL path of that layer.
    """
    with rasterio.open(gdb_path) as gdb:
        return next(p for p in gdb.subdatasets if p.endswith(layer))


def read_small(path: str) -> tuple[np.ndarray, Affine, tuple]:
    """Read a layer at 1/SHRINK size.

    Args:
        path: full GDAL path of one layer.
    Returns:
        (values as float array, transform of the small grid, extent (left, right, bottom, top)).
    """
    with rasterio.open(path) as r:
        h, w = r.height // SHRINK, r.width // SHRINK
        values = r.read(1, out_shape=(h, w), resampling=Resampling.nearest).astype(float)
        small_transform = r.transform * Affine.scale(r.width / w, r.height / h)
        extent = (r.bounds.left, r.bounds.right, r.bounds.bottom, r.bounds.top)
    return values, small_transform, extent


def mask_outside(values: np.ndarray, transform: Affine, boundary: gpd.GeoDataFrame) -> np.ndarray:
    """Set pixels outside the study boundary to NaN (they plot as white).

    Args:
        values: raster values.
        transform: transform of that raster grid.
        boundary: study-area polygon, in the raster's CRS.
    Returns:
        Copy of values with outside pixels set to NaN.
    """
    inside = geometry_mask(boundary.geometry, out_shape=values.shape,
                           transform=transform, invert=True)
    return np.where(inside, values, np.nan)


def main() -> None:
    """Plot each layer in LAYERS, masked to the boundary, and save the figure."""
    boundary = gpd.read_file(BOUNDARY_SHP).to_crs("EPSG:4283")
    fig, axes = plt.subplots(2, 3, figsize=(15, 9), constrained_layout=True)

    for ax, layer in zip(axes.flatten(), LAYERS):
        values, transform, extent = read_small(layer_path(INPUT_GDB, layer))
        values = mask_outside(values, transform, boundary)
        im = ax.imshow(values, extent=extent, cmap="viridis",
                       vmin=np.nanpercentile(values, 5), vmax=np.nanpercentile(values, 95))
        boundary.boundary.plot(ax=ax, color="red", linewidth=0.8)
        ax.set(title=layer.replace("_norm_int", ""), xlabel="Longitude", ylabel="Latitude")
        fig.colorbar(im, ax=ax, shrink=0.7)

    fig.savefig(OUT / "layers_qc.png", dpi=120)
    print("Saved", OUT / "layers_qc.png")


if __name__ == "__main__":
    main()