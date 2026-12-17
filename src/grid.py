"""Step 2: build the 5 km analysis grid in EPSG:3577 over the study area.

Study area = the brief's extent clipped to the data rectangle, keeping GA's northern edge.
Each cell is also flagged for whether its centre lies inside GA's investigation boundary.
Output: outputs/grid.gpkg
"""
from pathlib import Path

import geopandas as gpd
import numpy as np
from shapely.geometry import Polygon, box

from config import BOUNDARY_SHP, CELL_SIZE, CRS_METRIC, OUT, SRC_CRS, STUDY_AREA_LONLAT

DENSIFY_DEG = 0.05   # add a vertex every 0.05° so edges follow lines of latitude/longitude in metres


def load_study_area() -> gpd.GeoDataFrame:
    """Build the study-area polygon from its corners and convert it to metres.

    Returns:
        Study area as one polygon in CRS_METRIC.
    """
    area = gpd.GeoSeries([Polygon(STUDY_AREA_LONLAT)], crs=SRC_CRS).segmentize(DENSIFY_DEG)
    return gpd.GeoDataFrame(geometry=area).to_crs(CRS_METRIC)


def load_ga_boundary(path: Path) -> gpd.GeoDataFrame:
    """Read GA's investigation boundary (used only to flag cells) and convert it to metres.

    Args:
        path: path to TISA_Investigation_Area.shp.
    Returns:
        GA boundary in CRS_METRIC.
    """
    ga = gpd.read_file(path)
    return gpd.GeoDataFrame(geometry=ga.geometry.segmentize(DENSIFY_DEG)).to_crs(CRS_METRIC)


def grid_origin(area: gpd.GeoDataFrame, cell: float) -> tuple[float, float, int, int]:
    """Work out a grid covering the area, with corners on multiples of the cell size.

    Args:
        area: polygon(s) in metres.
        cell: cell size in metres.
    Returns:
        (x of left edge, y of top edge, number of columns, number of rows).
    """
    minx, miny, maxx, maxy = area.total_bounds
    xmin = np.floor(minx / cell) * cell
    ymax = np.ceil(maxy / cell) * cell
    ncols = int(np.ceil((maxx - xmin) / cell))
    nrows = int(np.ceil((ymax - miny) / cell))
    return xmin, ymax, ncols, nrows


def build_cells(area: gpd.GeoDataFrame, cell: float) -> gpd.GeoDataFrame:
    """Create square cells and keep those whose centre is inside the area.

    Args:
        area: polygon(s) in metres.
        cell: cell size in metres.
    Returns:
        One row per cell: cell_id, row, col, centre x and y, and the square polygon.
    """
    xmin, ymax, ncols, nrows = grid_origin(area, cell)
    rows, cols = np.mgrid[0:nrows, 0:ncols]
    x = xmin + (cols.ravel() + 0.5) * cell
    y = ymax - (rows.ravel() + 0.5) * cell

    centres = gpd.GeoDataFrame({"row": rows.ravel(), "col": cols.ravel(), "x": x, "y": y},
                               geometry=gpd.points_from_xy(x, y), crs=CRS_METRIC)
    cells = centres[centres.within(area.union_all())].copy()

    half = cell / 2
    cells["geometry"] = [box(cx - half, cy - half, cx + half, cy + half)
                         for cx, cy in zip(cells.x, cells.y)]
    cells.insert(0, "cell_id", np.arange(len(cells)))
    return cells.reset_index(drop=True)


def main() -> None:
    """Build the grid, flag cells inside GA's boundary, print checks and save."""
    area = load_study_area()
    cells = build_cells(area, CELL_SIZE)
    ga = load_ga_boundary(BOUNDARY_SHP)
    centres = gpd.GeoSeries(gpd.points_from_xy(cells.x, cells.y), crs=CRS_METRIC)
    cells["in_ga_boundary"] = centres.within(ga.union_all()).to_numpy()

    print(f"Cells: {len(cells):,}  (inside GA boundary: {cells['in_ga_boundary'].sum():,})")
    print(f"Area per cell: {cells.area.iloc[0] / 1e6:.1f} km2")
    print(f"Grid area: {cells.area.sum() / 1e6:,.0f} km2 | study area: {area.area.sum() / 1e6:,.0f} km2")
    print("Grid origin (xmin, ymax, ncols, nrows):", grid_origin(area, CELL_SIZE))

    cells.to_file(OUT / "grid.gpkg", driver="GPKG")
    print("Saved", OUT / "grid.gpkg")


if __name__ == "__main__":
    main()