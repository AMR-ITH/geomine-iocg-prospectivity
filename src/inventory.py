"""Step 1: list every raster layer in a geodatabase and record its basic facts."""
import pandas as pd
import rasterio

from config import INPUT_GDB, PROSPECTIVITY_GDB, OUT


def list_raster_layers(gdb_path):
    """Return the full names of all raster layers stored in a .gdb."""
    with rasterio.open(gdb_path) as gdb:
        return gdb.subdatasets


def describe_raster(layer_path):
    """Read one layer's header (not its pixels) and return its facts as a dict."""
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


def inventory(gdb_path):
    """Describe every raster in one geodatabase as a table."""
    rows = [describe_raster(layer) for layer in list_raster_layers(gdb_path)]
    table = pd.DataFrame(rows)
    table.insert(0, "database", gdb_path.name)
    return table


def main():
    print("GDAL version:", rasterio.__gdal_version__)
    OUT.mkdir(exist_ok=True)
    table = pd.concat([inventory(INPUT_GDB), inventory(PROSPECTIVITY_GDB)])
    table.to_csv(OUT / "inventory.csv", index=False)
    print(table.to_string(index=False))


if __name__ == "__main__":
    main()