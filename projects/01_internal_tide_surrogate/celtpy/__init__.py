"""celtpy -- CELT (Coupling Equations for Linear Tides) in Python.

A port of S. M. Kelly's ``CELT.m`` (Kelly, Jones & Nash 2013) with one
substantive extension: the vertical viscosity ``nu`` may vary in x and an
observation-based attenuation rate ``alpha(x)`` can be prescribed, so the
model can be damped with the along-slope decay measured in HRET14 /
mooring data instead of a single global constant.

Quick start
-----------
>>> from celtpy import celt
>>> sol = celt(H, X, A0, B0, N2, omega, f=0.0, nu=1e-2, x=x_out, z=z_out)
>>> sol.u.shape
(1024, 800)

Public API
----------
``celt``              : solve the coupling equations
``vertical_modes``    : vertical eigenmodes for one stratification profile
``precompute_modes``  : modes on all flats (used by ``celt``)
``modal_flux`` etc.   : energy-flux and reflection diagnostics
"""

from .modes import vertical_modes
from .solver import celt, precompute_modes, CeltSolution
from .diagnostics import (modal_flux, net_flux, conservation_error,
                          reflection_transmission)

__all__ = [
    "celt", "vertical_modes", "precompute_modes", "CeltSolution",
    "modal_flux", "net_flux", "conservation_error",
    "reflection_transmission",
]
__version__ = "0.1.0"
