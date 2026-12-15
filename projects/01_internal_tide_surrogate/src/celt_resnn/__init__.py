"""
celt_resnn: nonlinear residual correction for the linear CELT internal-tide model.

The package implements a hybrid "linear base + learned residual" paradigm:
CELT supplies a physically consistent linear velocity field, and a neural
network learns the residual that restores nonlinear effects (wave steepening,
higher harmonics, mode-to-mode energy transfer).
"""

__version__ = "0.1.0"
