"""Vertical normal modes for the CELT solver.

Faithful Python port of the ``MODES`` sub-function in Kelly's ``CELT.m``
(Kelly, Jones & Nash 2013, JPO 43, 1780-1797).

Physics
-------
Solve the non-hydrostatic vertical eigenvalue problem

    d^2 phi / dz^2 = -k_n^2 (N^2(z) - omega^2) phi / ...        (rigid lid, flat bottom)

which in the discrete form used by CELT is the generalised problem

    D2 phi = lambda * A phi ,   A = diag(-(N^2 - omega^2))

with ``lambda = k^2`` and eigenspeed ``C = 1 / sqrt(lambda)``.
The returned ``phi`` are the *velocity* structure functions
(``phi = -d(streamfunction)/dz``), normalised so that
``int phi_n^2 dz = H``.

Differences from the MATLAB original (documented, not silent)
-------------------------------------------------------------
* The generalised eigenproblem is symmetrised analytically
  (``A = -D`` with ``D`` diagonal positive) and solved with
  ``scipy.linalg.eigh_tridiagonal``.  This is exact, not an
  approximation, and is ~10x faster than calling ``eig(D2, A)``
  on a dense 799x799 matrix for every one of 1000+ sections.
* Eigenvalues are still sorted by descending eigenspeed and the
  same cut-offs are applied (``k^2 < 0 -> C = 0``, ``C > 1000 -> 0``).
"""

from __future__ import annotations

import numpy as np
from scipy.linalg import eigh_tridiagonal

__all__ = ["vertical_modes"]


def vertical_modes(dz: float, N2: np.ndarray, omega: float,
                   c_max: float = 1000.0):
    """Compute vertical modes for arbitrary stratification.

    Parameters
    ----------
    dz : float
        Uniform vertical grid spacing [m], positive.
    N2 : (nz,) array
        Buoyancy frequency squared, ordered **from the bottom upwards**.
    omega : float
        Wave frequency [rad/s].
    c_max : float
        Modes with eigenspeed above this value are discarded (m/s),
        matching the ``C(C>1000)=0`` line in ``CELT.m``.

    Returns
    -------
    phi : (nz, nmodes) array
        Velocity structure functions, ``int phi^2 dz = H``, ordered
        **bottom -> surface** (``phi[-1]`` is the surface, and the sign
        convention makes that value positive).
    C : (nmodes,) array
        Eigenspeeds [m/s]; ``C[0] = 1`` is the barotropic placeholder
        that ``CELT`` later replaces with ``sqrt(g*H)``.
    """
    N2 = np.asarray(N2, dtype=float).ravel()
    n = N2.size
    H = dz * n
    if n < 3:
        raise ValueError("need at least 3 vertical levels")

    m = n - 1  # number of unknowns (rigid lid + flat bottom)

    # Second derivative operator, 2nd order, one-sided at both ends.
    d2_diag = np.full(m, -2.0 / dz**2)
    d2_off = np.full(m - 1, 1.0 / dz**2)

    # Stratification at the (n-1) interior levels.
    N2_mid = 0.5 * (N2[:-1] + N2[1:])
    D = N2_mid - omega**2          # = -A, positive where N > omega
    if np.any(D <= 0):
        # Physically this means the water is not stratified enough for
        # this frequency; MATLAB would divide by zero here.
        raise ValueError(
            "N^2 <= omega^2 somewhere in the column: no propagating "
            "internal mode at this frequency"
        )

    # Symmetrise:  D2 v = lambda (-D) v  ->  M w = mu w,  mu = -lambda,
    # w = sqrt(D) v,  M = D^{-1/2} D2 D^{-1/2}  (still tridiagonal).
    sd = np.sqrt(D)
    diag = d2_diag / D
    off = d2_off / (sd[:-1] * sd[1:])

    mu, w = eigh_tridiagonal(diag, off)
    lam = -mu                                    # lambda = k^2
    C = np.where(lam > 0, 1.0 / np.sqrt(np.abs(lam)), 0.0)
    C[C > c_max] = 0.0                           # discard unphysical fast modes

    # Back-transform the eigenvectors.
    v = w / sd[:, None]

    order = np.argsort(-C)                       # descending eigenspeed
    C = C[order]
    v = v[:, order]

    # Add boundary rows, then differentiate: phi = -d(psi)/dz.
    padded = np.zeros((n + 1, m))
    padded[1:n, :] = v
    phi = -(np.diff(padded, axis=0)) / dz        # (n, m)

    # Prepend the barotropic (surface) mode.
    phi = np.concatenate([np.ones((n, 1)), phi], axis=1)
    C = np.concatenate([[1.0], C])

    # Normalise so that int phi^2 dz = H.
    norm = np.sqrt(np.sum(phi**2, axis=0) * dz / H)
    norm[norm == 0] = np.inf
    phi = phi / norm

    # Fix the arbitrary sign: make the near-surface value positive.
    # NOTE the array is ordered bottom -> surface, so phi[-1] is the
    # *surface* (index 0 is the bottom).  The original MATLAB comment
    # said "bottom value positive", which is misleading; it does not
    # change |phi| or the modal amplitudes but it does set the phase
    # convention of every mode.
    flip = phi[-1, :] < 0
    phi[:, flip] = -phi[:, flip]

    return phi, C
