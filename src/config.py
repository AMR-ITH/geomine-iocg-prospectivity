"""Project configuration."""

from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]      # the project folder (geomine/)
RAW = ROOT / "data" / "raw"                     # downloaded GA files
OUT = ROOT / "outputs"                          # everything we produce
CRS_METRIC = "EPSG:3577"                        # GDA94 / Australian Albers: metres, equal-area
CELL_SIZE = 5_000                               # grid cell size in metres (5 km)
SRC_CRS = "EPSG:4283"        # all GA layers are GDA94 (P3 is mislabelled 4326; metadata says GDA94)
SEED = 42

INPUT_GDB = RAW /"TISA_IOCG_Prospectivity"/ "IOCG_Input_Data.gdb"
PROSPECTIVITY_GDB = RAW /"TISA_IOCG_Prospectivity"/"IOCG_Prospectivity.gdb"
BOUNDARY_SHP = RAW / "TISA_IOCG_Prospectivity" / "IOCG_Prospectivity" / "TISA_Investigation_Area" / "TISA_Investigation_Area.shp"

# Study area (option B): the brief's extent clipped to the data rectangle,
# keeping GA's northern edge (15°S west of 137°E, 16°S east of it) to exclude the open Gulf.
STUDY_AREA_LONLAT = [(132.795, -15.0), (137.0, -15.0), (137.0, -16.0),
                     (141.515, -16.0), (141.515, -21.69), (132.795, -21.69)]


# GA criteria table: layer code -> (mineral-system component, GA weight = Importance x Applicability x Confidence)
LAYERS = {
    "S1b": ("source", 0.256), "S2": ("source", 0.192), "S3a": ("source", 0.384),
    "S3b": ("source", 0.128), "S4": ("source", 0.336), "S5": ("source", 0.315),
    "S6": ("source", 0.105),
    "D1a": ("energy", 0.192), "D1b": ("energy", 0.128), "D1c": ("energy", 0.064),
    "D2a": ("energy", 0.384), "D2b": ("energy", 0.128), "D2c": ("energy", 0.256),
    "D2d": ("energy", 0.064), "D3": ("energy", 0.060),
    "P1": ("pathway", 0.280), "P2a": ("pathway", 0.320), "P2b": ("pathway", 0.120),
    "P3": ("pathway", 0.160), "P4": ("pathway", 0.105),
    "T1a": ("trap", 0.120), "T1b1": ("trap", 0.300), "T1b2": ("trap", 0.250),
    "T1b3": ("trap", 0.200), "T1b4": ("trap", 0.150), "T1c1": ("trap", 0.400),
    "T1c2": ("trap", 0.350), "T1c3": ("trap", 0.300), "T1c4": ("trap", 0.250),
    "T2": ("trap", 0.450), "T3": ("trap", 0.315),
}

# Model features: each is a GA-weighted average of one or more layers (a "family")
FEATURES = {
    "src_granite": ["S2"],
    "src_mafic": ["S3a", "S3b"],
    "src_mantle_conductor": ["S6"],
    "eng_felsic_heat": ["D1a", "D1b", "D1c"],
    "eng_mafic_heat": ["D2a", "D2b", "D2c", "D2d"],
    "eng_deep_underplate": ["D3"],
    "path_faults": ["P1"],
    "path_crustal_boundary": ["P2a", "P2b"],
    "path_litho_boundary": ["P3"],
    "path_crustal_conductor": ["P4"],
    "trap_magnetite": ["T1b1", "T1b2", "T1b3", "T1b4"],
    "trap_hematite": ["T1c1", "T1c2", "T1c3", "T1c4"],
    "trap_redox_gradient": ["T2"],
}

# Layers GA judged to have consistent coverage (its "Coverage" model): cover-robust
COVERAGE_LAYERS = {"S6", "D3", "P2a", "P2b", "P3", "P4", "T1b1", "T1b2", "T1b3", "T1b4",
                   "T1c1", "T1c2", "T1c3", "T1c4", "T2"}
GRADED_LAYERS = {"S6", "D3", "P3", "P4"}      # not yes/no: graded or continuous values

# lables
APPENDIX_A = RAW / "149917_01_1.xlsx"     # Appendix A, sheet "Australia"
APPENDIX_C = RAW / "149917_03_0.xlsx"     # Appendix C, deposit classification




