"""Legacy Gmsh/OpenFOAM mesh configuration for the CST flying-wing baseline."""

CHORD_M = 1.0
DZ_M = 0.1

# Near-wall boundary-layer settings
BL_FIRST_LAYER = 0.008
BL_RATIO = 1.3
BL_THICKNESS = 0.05

# 2D spanwise boundary type applied to frontAndBack
FRONT_AND_BACK_BC_TYPE = "patch"
