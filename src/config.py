"""Project configuration."""

from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]      # the project folder (geomine/)
RAW = ROOT / "data" / "raw"                     # downloaded GA files
OUT = ROOT / "outputs"                          # everything we produce

INPUT_GDB = RAW /"TISA_IOCG_Prospectivity"/ "IOCG_Input_Data.gdb"
PROSPECTIVITY_GDB = RAW /"TISA_IOCG_Prospectivity"/"IOCG_Prospectivity.gdb"
BOUNDARY_SHP = RAW / "TISA_IOCG_Prospectivity" / "IOCG_Prospectivity" / "TISA_Investigation_Area" / "TISA_Investigation_Area.shp"