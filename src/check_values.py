"""Step 1b: look at the values inside a few layers, read at reduced resolution."""
from pathlib import Path

import numpy as np
import rasterio
from rasterio.enums import Resampling

from config import INPUT_GDB

LAYERS_TO_CHECK = ["Blank_raster", "P1_norm_int", "S2_norm_int",
                   "T1b1_norm_int", "S6_norm_int", "P3_norm_int"]
SHRINK = 10   # read every 10th pixel to save memory


def layer_paths(gdb_path: Path) -> dict[str, str]:
    """Map each layer name to its full path inside the .gdb.

    Args:
        gdb_path: path to a .gdb folder.
    Returns:
        {layer name: full layer path}, e.g. {"P1_norm_int": 'OpenFileGDB:"...gdb":P1_norm_int'}
    """
    with rasterio.open(gdb_path) as gdb:
        return {path.split(":")[-1]: path for path in gdb.subdatasets}


def read_small(layer_path: str) -> np.ndarray:
    """Read one layer shrunk by SHRINK, keeping original values (nearest neighbour).

    Args:
        layer_path: full path of one layer inside the .gdb.
    Returns:
        2-D array of the layer's values, shape (height // SHRINK, width // SHRINK).
    """
    with rasterio.open(layer_path) as r:
        shape = (r.height // SHRINK, r.width // SHRINK)
        return r.read(1, out_shape=shape, resampling=Resampling.nearest)


def summarise(name: str, values: np.ndarray) -> None:
    """Print the distinct values in a layer and the % of pixels with each.

    Args:
        name: layer name, used as the heading.
        values: 2-D array returned by read_small.
    """
    unique, counts = np.unique(values, return_counts=True)
    share = counts / counts.sum() * 100
    print(f"\n{name}: {len(unique)} distinct values, min={unique.min()}, max={unique.max()}")
    for v, s in list(zip(unique, share))[:12]:          # first 12 values only
        print(f"   value {v:>12}: {s:6.2f}% of pixels")


def main() -> None:
    """Check the values of each layer in LAYERS_TO_CHECK."""
    paths = layer_paths(INPUT_GDB)
    for name in LAYERS_TO_CHECK:
        summarise(name, read_small(paths[name]))


if __name__ == "__main__":
    main()