"""Step 2: build the 5 km analysis grid in EPSG:3577 inside the study boundary."""
from pathlib import Path

import geopandas as gpd
import numpy as np
from shapely.geometry import box

from config import BOUNDARY_SHP, CELL_SIZE, CRS_METRIC, OUT


def load_boundary(path: Path) -> gpd.GeoDataFrame:
    """Read the study-area boundary and convert it to metres.

    Args:
        path: path to the boundary shapefile.
    Returns:
        Boundary polygon(s) in CRS_METRIC.
    """
    return gpd.read_file(path).to_crs(CRS_METRIC)


def grid_origin(boundary: gpd.GeoDataFrame, cell: float) -> tuple[float, float, int, int]:
    """Work out a grid that covers the boundary, with corners on multiples of the cell size.

    Args:
        boundary: boundary polygon(s) in metres.
        cell: cell size in metres.
    Returns:
        (x of left edge, y of top edge, number of columns, number of rows).
    """
    minx, miny, maxx, maxy = boundary.total_bounds
    xmin = np.floor(minx / cell) * cell
    ymax = np.ceil(maxy / cell) * cell
    ncols = int(np.ceil((maxx - xmin) / cell))
    nrows = int(np.ceil((ymax - miny) / cell))
    return xmin, ymax, ncols, nrows


def build_cells(boundary: gpd.GeoDataFrame, cell: float) -> gpd.GeoDataFrame:
    """Create square cells and keep those whose centre is inside the boundary.

    Args:
        boundary: boundary polygon(s) in metres.
        cell: cell size in metres.
    Returns:
        One row per cell: cell_id, row, col, centre x and y, and the square polygon.
    """
    xmin, ymax, ncols, nrows = grid_origin(boundary, cell)
    rows, cols = np.mgrid[0:nrows, 0:ncols]
    x = xmin + (cols.ravel() + 0.5) * cell            # centre of each cell
    y = ymax - (rows.ravel() + 0.5) * cell

    centres = gpd.GeoDataFrame({"row": rows.ravel(), "col": cols.ravel(), "x": x, "y": y},
                               geometry=gpd.points_from_xy(x, y), crs=CRS_METRIC)
    cells = centres[centres.within(boundary.union_all())].copy()

    half = cell / 2
    cells["geometry"] = [box(cx - half, cy - half, cx + half, cy + half)
                         for cx, cy in zip(cells.x, cells.y)]
    cells.insert(0, "cell_id", np.arange(len(cells)))
    return cells.reset_index(drop=True)


def main() -> None:
    """Build the grid, print sanity checks and save it as a GeoPackage."""
    boundary = load_boundary(BOUNDARY_SHP)
    print("*"*8)
    print(boundary.bounds)

    cells = build_cells(boundary, CELL_SIZE)

    print(f"Cells: {len(cells):,}")
    print(f"Area per cell: {cells.area.iloc[0] / 1e6:.1f} km2")
    print(f"Grid area: {cells.area.sum() / 1e6:,.0f} km2 | boundary area: {boundary.area.sum() / 1e6:,.0f} km2")
    print("Grid origin (xmin, ymax, ncols, nrows):", grid_origin(boundary, CELL_SIZE))

    cells.to_file(OUT / "grid.gpkg", driver="GPKG")
    print("Saved", OUT / "grid.gpkg")


if __name__ == "__main__":
    main()