"""Step 1e: check whether GA's final map marks the sea as NoData (footprint only, not its values)."""
import warnings

import geopandas as gpd
import matplotlib.pyplot as plt
import numpy as np
import rasterio
from rasterio.enums import Resampling
from rasterio.errors import NotGeoreferencedWarning

from config import BOUNDARY_SHP, PROSPECTIVITY_GDB, OUT

warnings.filterwarnings("ignore", category=NotGeoreferencedWarning)
SHRINK = 10
LAYER = "IOCG_Final"


def read_nodata_mask(gdb_path, layer: str) -> tuple[np.ndarray, tuple]:
    """Read a layer at 1/SHRINK size and return where it has no data.

    Args:
        gdb_path: path to the .gdb.
        layer: raster layer name.
    Returns:
        (True/False array: True = NoData, extent as (left, right, bottom, top)).
    """
    with rasterio.open(gdb_path) as gdb:
        path = next(p for p in gdb.subdatasets if p.endswith(":" + layer))
    with rasterio.open(path) as r:
        values = r.read(1, out_shape=(r.height // SHRINK, r.width // SHRINK),
                        resampling=Resampling.nearest)
        extent = (r.bounds.left, r.bounds.right, r.bounds.bottom, r.bounds.top)
        nodata = values >= r.nodata * 0.99
        print(f"{layer}: min={values.min():.4f}, max={values.max():.4f}, "
              f"declared NoData={r.nodata}")                              # ← new line
    return nodata, extent


def main() -> None:
    """Print how much of GA's map is NoData and save a picture of the footprint."""
    nodata, extent = read_nodata_mask(PROSPECTIVITY_GDB, LAYER)
    print(f"{LAYER}: {nodata.mean() * 100:.1f}% of the rectangle is NoData")

    boundary = gpd.read_file(BOUNDARY_SHP).to_crs("EPSG:4283")
    fig, ax = plt.subplots(figsize=(9, 8))
    ax.imshow(nodata, extent=extent, cmap="Blues")      # dark blue = NoData
    boundary.boundary.plot(ax=ax, color="red", linewidth=1.5)
    ax.set(title=f"{LAYER}: NoData (dark) vs data (light)", xlabel="Longitude", ylabel="Latitude")
    fig.savefig(OUT / "ga_footprint_check.png", dpi=120, bbox_inches="tight")
    print("Saved", OUT / "ga_footprint_check.png")


if __name__ == "__main__":
    main()