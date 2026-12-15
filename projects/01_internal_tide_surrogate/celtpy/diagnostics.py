"""Diagnostics for CELT solutions: modal energy flux and reflection.

The solver returns

    flux_net[n, i] = 0.5 * c_n * (|A_n|^2 - |B_n|^2) * H_i        [W/m]

per unit width (multiply by rho0 for real units).  This is the depth integral
of ``0.5 Re(u p*)`` for the separated right/left-going waves, and it is the
quantity that is conserved along a lossless section -- which makes it the
right thing for checking a run and for computing R / T / S.

Why *net* and not the total: in a lossless region the total
``0.5 c (|A|^2 + |B|^2) H`` changes as reflection redistributes energy between
the two directions, while the net flux is invariant.  Comparing totals across
sections produces a spurious "drift", which is an easy mistake to make.
"""

from __future__ import annotations

import numpy as np

RHO0 = 1025.0

__all__ = ["modal_flux", "net_flux", "conservation_error",
           "reflection_transmission"]


def modal_flux(sol, rho0=RHO0):
    """Separate right- and left-going modal fluxes, kW/m, shape (Nm, nsec).

    Returns a dict with ``right`` and ``left``.
    """
    c, A, B, H = sol["c"], sol["A"], sol["B"], sol["H"]
    k = rho0 / 1000.0
    right = 0.5 * k * c * np.abs(A) ** 2 * H[None, :]
    left = 0.5 * k * c * np.abs(B) ** 2 * H[None, :]
    return {"right": right, "left": left}


def net_flux(sol, rho0=RHO0):
    """Net flux summed over modes, kW/m, shape (nsec,)."""
    return sol["flux_net"].sum(axis=0) * rho0 / 1000.0


def conservation_error(sol, rho0=RHO0):
    """Relative change of the net flux across the domain, in percent.

    Zero for a lossless run.  A damped run is expected to be negative
    (energy lost); compare against the lossless case before reading it as a
    numerical error.
    """
    tot = net_flux(sol, rho0)
    if tot[0] == 0:
        return np.nan
    return float((tot[-1] / tot[0] - 1.0) * 100.0)


def reflection_transmission(sol, rho0=RHO0):
    """R, T and the scattered fraction of the incident mode-1 flux.

    Incident wave comes from the deep (right) side: the incident flux is the
    left-going flux on the last section, the reflection is the right-going
    flux returned to that section, the transmission is the left-going flux
    that reaches the shallow (first) section, and everything else has been
    scattered into modes n > 1.
    """
    f = modal_flux(sol, rho0)
    inc_deep = f["left"][:, -1].sum()      # wave entering from the right
    inc_shallow = f["right"][:, 0].sum()   # wave entering from the left

    if inc_deep > 0:                       # incident from the deep ocean
        inc, refl, trans = inc_deep, f["right"][:, -1].sum(), f["left"][:, 0].sum()
        refl1, trans1 = f["right"][1, -1], f["left"][1, 0]
    elif inc_shallow > 0:                  # incident from the shallow side
        inc, refl, trans = inc_shallow, f["left"][:, 0].sum(), f["right"][:, -1].sum()
        refl1, trans1 = f["left"][1, 0], f["right"][1, -1]
    else:
        return dict(incident=0.0, R=np.nan, T=np.nan, S=np.nan,
                    R_mode1=np.nan, T_mode1=np.nan)

    scatter = trans + refl - trans1 - refl1
    return dict(incident=float(inc),
                R=float(refl / inc), T=float(trans / inc),
                S=float(scatter / inc),
                R_mode1=float(refl1 / inc), T_mode1=float(trans1 / inc))
