"""CELT in Python: the Coupling Equations for Linear Tides.

Port of ``CELT.m`` (S. M. Kelly, 21 Aug 2015, smkelly@d.umn.edu), which
implements the model of

    S. M. Kelly, N. L. Jones and J. D. Nash (2013),
    "A coupled model for Laplace's tidal equations in a fluid with one
    horizontal dimension and variable depth", J. Phys. Oceanogr., 43,
    1780-1797.

Method
------
The bathymetry is split into ``Nx+1`` flat sections separated by ``Nx``
steps.  On every flat the vertical modes are computed
(:func:`celtpy.modes.vertical_modes`); at every step the pressure and
velocity fields are matched by projecting the modes of one side onto the
modes of the other.  Inverting that one large matrix gives the complex
amplitudes ``A[n, i]`` (right-going) and ``B[n, i]`` (left-going).

Two differences from the MATLAB original, both deliberate
----------------------------------------------------------
1. **Solver.**  ``CELT.m`` builds one ``2 Nm Nx`` square system and calls
   ``sparse(G)\\F``.  That system is numerically ill conditioned and gets
   worse as the horizontal grid is refined: tested on a perfectly *flat*
   bottom, where the exact answer is ``A = A0, B = 0`` everywhere, the
   global solve already loses accuracy between 100 and 150 sections and
   collapses to ~1e-30 by 200 sections.  The stored MATLAB solution for
   the TJ-A1 section (1024 sections, 244 m) carries a net energy-flux
   drift of 30% across the domain for the same reason.

   Here the default ``method="march"`` propagates the state
   ``X_i = [A_i ; B_i]`` from section to section,

       X_{i+1} = M_i^{-1} R_i X_i,

   treating the unknown left-going amplitude at the deep boundary, ``B0``,
   as the single unknown vector (a shooting problem with ``Nm`` complex
   unknowns, solved once).  Every local solve is a well-behaved 2Nm x 2Nm
   matrix, so accuracy no longer degrades with the number of sections.
   ``method="global"`` reproduces the MATLAB algorithm exactly, for
   comparison.

2. **Damping.**  ``nu`` may be a scalar *or* a function of x, and an extra
   attenuation rate ``alpha`` [1/m] can be prescribed mode by mode.  With
   a scalar ``nu`` and no ``alpha`` this reproduces the MATLAB damping
   factor ``exp(-nu (N^2-omega^2) dx / c^2)``.  With a varying ``nu`` or an
   ``alpha(x)`` profile the exponent becomes the path integral

       u_n(x) ~ exp( - integral alpha_n(x') dx' ),

   which is the hook for observation-based, space-varying dissipation.

Conventions (identical to MATLAB)
---------------------------------
* ``x``, ``z`` in metres, ``z`` positive downwards.
* ``H`` = heights of the flats ``0..Nx``; ``X`` = step locations ``0..Nx-1``.
* Mode index 0 is barotropic and is excluded from the ``u``, ``p`` fields
  (MATLAB's field loop starts at ``n = 2``); it is kept in ``A``, ``B``.
"""

from __future__ import annotations

import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla

from .modes import vertical_modes

G_EARTH = 9.81

__all__ = ["celt", "precompute_modes", "CeltSolution"]


class CeltSolution(dict):
    """Dictionary with attribute access, mirroring the MATLAB outputs."""

    def __getattr__(self, k):
        try:
            return self[k]
        except KeyError as exc:  # pragma: no cover
            raise AttributeError(k) from exc


def _as_sections(v, nsec):
    """Broadcast a scalar or an x-sampled array to per-section values."""
    v = np.asarray(v, dtype=float)
    if v.ndim == 0:
        return np.full(nsec, float(v))
    v = v.ravel()
    if v.size == nsec:
        return v
    raise ValueError(f"expected a scalar or {nsec} values, got {v.size}")


def _section_masks(x, X):
    """Boolean mask per flat, matching MATLAB's ind.x logic."""
    nsec = X.size + 1
    masks = []
    for i in range(nsec):
        if i == 0:
            m = x < X[0]
        elif i == nsec - 1:
            m = x >= X[-1]
        else:
            m = (x >= X[i - 1]) & (x < X[i])
        masks.append(m)
    return masks


def precompute_modes(H, N2b, Z, dz, omega, f, Nm, cn_max=1000.0,
                     verbose=True):
    """Vertical modes, group speeds and wavenumbers on every flat."""
    nsec = H.size
    Nz = Z.size
    phi = [None] * nsec
    c = np.zeros((Nm, nsec))
    k = np.zeros((Nm, nsec))
    s2 = np.sqrt(1.0 - (f / omega) ** 2)

    if verbose:
        print("computing vertical modes")

    for i in range(nsec):
        if H[i] == 0:
            phi[i] = np.zeros((Nm, Nz))
            continue
        ib = int(np.abs(Z + H[i]).argmin())
        ncol = Nz - ib
        if ncol < 4:
            phi[i] = np.zeros((Nm, Nz))
            continue
        p_sub, C_sub = vertical_modes(dz, N2b[ib:, i], omega, c_max=cn_max)
        p_sub = p_sub[:, :Nm].T
        C_sub = C_sub[:Nm].copy()
        p_sub = np.concatenate([np.zeros((Nm, ib)), p_sub], axis=1)
        phi[i] = p_sub
        c[:, i] = s2 * C_sub
        c[0, i] = s2 * np.sqrt(G_EARTH * H[i])
        k[:, i] = (1.0 - (f / omega) ** 2) * omega / c[:, i]
        if verbose and (i + 1) % max(1, nsec // 10) == 0:
            print(f"  {i + 1}/{nsec}")

    return phi, c, k


def _step_blocks(i, H, X, phi, c, k, rL, rR, dz, Nm, ii):
    """The eight Nm x Nm matching blocks at step ``i`` (MATLAB lines 125-220)."""
    ci, ci1 = c[:, i], c[:, i + 1]
    ki, ki1 = k[:, i], k[:, i + 1]
    pa, pb = phi[i], phi[i + 1]
    exi = np.exp(ii * X[i] * ki)
    exi1 = np.exp(ii * X[i] * ki1)
    exm = np.exp(-ii * X[i] * ki)
    exm1 = np.exp(-ii * X[i] * ki1)

    if H[i] > H[i + 1]:                                   # getting shallower
        u1 = np.diag(rL * exi)
        u2 = np.diag(exm)
        if H[i + 1] == 0:                                  # vertical wall
            u3 = np.zeros((Nm, Nm), dtype=complex)
            u4 = np.zeros((Nm, Nm), dtype=complex)
            p1 = np.diag(rL * ci * exi)
            p2 = np.diag(ci * exm)
            p3 = -np.diag(ci * exi)
            p4 = -np.diag(rL * ci * exm)
        else:
            Mu = (pa @ pb.T) * dz / H[i]
            u3 = Mu * exi1[None, :]       # right-multiply by diag(exi1)
            u4 = Mu * (rR * exm1)[None, :]
            Pp = (pb @ pa.T) * dz / H[i + 1]
            p1 = Pp * (ci * rL * exi)[None, :]
            p2 = Pp * (ci * exm)[None, :]
            p3 = np.diag(ci1 * exi1)
            p4 = np.diag(rR * ci1 * exm1)
    else:                                                 # getting deeper
        if H[i] == 0:                                      # vertical wall
            u1 = np.zeros((Nm, Nm), dtype=complex)
            u2 = np.zeros((Nm, Nm), dtype=complex)
            p1 = -np.diag(rR * ci1 * exi1)
            p2 = -np.diag(ci1 * exm1)
            p3 = np.diag(ci1 * exi1)
            p4 = np.diag(rR * ci1 * exm1)
        else:
            Mu = (pb @ pa.T) * dz / H[i + 1]
            u1 = Mu * (rL * exi)[None, :]
            u2 = Mu * exm[None, :]
            p1 = np.diag(rL * ci * exi)
            p2 = np.diag(ci * exm)
            Pp = (pa @ pb.T) * dz / H[i]
            p3 = Pp * (ci1 * exi1)[None, :]
            p4 = Pp * (rR * ci1 * exm1)[None, :]
        u3 = np.diag(exi1)
        u4 = np.diag(rR * exm1)

    return u1, u2, u3, u4, p1, p2, p3, p4


def _q_source(H, X, phi, Z, dz, Nm, Q):
    """Barotropic-flux forcing per step, CELT_Q.m velocity rows (m/s).

    With the barotropic transport Q prescribed (m^2/s per unit width), the
    modal projection of the barotropic flow that must be absorbed at each
    step is a fixed source term.  Ported from CELT_Q.m (Sam Kelly / modified
    for generation by G. Geoffroy 2024), keeping its sign convention:
    positive when the section gets shallower.

    ``Q`` may be a scalar (the original CELT_Q assumption: the same flux on
    every flat) or a per-flat array ``Q(x)``, used when the barotropic tide
    is taken from a numerical model instead of a single conserved value.
    """
    nb = [int(np.abs(Z + h).argmin()) if h != 0 else None for h in H]
    s = np.zeros((Nm, len(X)), dtype=complex)
    qx = (np.full(len(X), complex(Q)) if np.isscalar(Q)
          else np.asarray(Q, dtype=complex).ravel())
    if qx.size != len(X):
        raise ValueError(f"Q must be a scalar or {len(X)} values, got {qx.size}")
    for i in range(len(X)):
        if qx[i] == 0 or H[i] == 0:
            continue
        if H[i] > H[i + 1]:                      # getting shallower
            col = phi[i][:, nb[i + 1]:]
            s[:, i] = qx[i] / H[i] * np.nansum(col, axis=1) * dz / H[i + 1]
        else:                                    # getting deeper
            col = phi[i + 1][:, nb[i]:]
            s[:, i] = -qx[i] / H[i + 1] * np.nansum(col, axis=1) * dz / H[i]
    return s


def celt(H, X, A0, B0, N2, omega, f, nu, x, z,
         nmodes=None, alpha_extra=None, damp_scale=1.0,
         cn_max=1000.0, method="march", verbose=True, check_flux=False,
         Q=None, r_end=None):
    """Solve the coupling equations for linear tides.

    Parameters
    ----------
    H : (Nx+1,) heights of the flats [m], positive
    X : (Nx,) step locations [m]
    A0, B0 : (Nm,) complex incident amplitudes from the left / right
    N2 : (Nx+1, Nz) buoyancy frequency squared; rows = sections,
        columns = vertical levels (surface first, bottom last)
    omega, f : wave / inertial frequency [rad/s]
    nu : float or (Nx+1,) vertical viscosity [m^2/s]
    x : (nx,) output x coordinates [m]
    z : (nz,) output z coordinates [m], positive downwards
    alpha_extra : (Nm, Nx+1) array or callable(x), optional
        extra amplitude attenuation rate [1/m]
    damp_scale : multiplier on the viscous part (sensitivity tests)
    method : ``"march"`` (default, stable) or ``"global"`` (MATLAB-like)
    r_end : (Nm,) complex, optional
        Partial-reflection coefficient at the **last (shallow) section**.
        Instead of imposing ``B = B0`` there, the linear Robin condition

            B_{Nx, n} = r_end[n] * A_{Nx, n}

        is applied mode by mode.  ``r_end = 0`` reproduces the old
        perfectly-radiating boundary; a vertical wall at x = L has
        ``r_end[n] = -exp(2i k_n L)``; a wall with reflection magnitude R
        is ``r_end[n] = -R exp(2i k_n L)``.  When given, ``B0`` is ignored.

    Returns
    -------
    CeltSolution with ``u, p, h, A, B, c, k, uA, uB, pA, pB, alpha,
    N2sec`` plus ``flux_net`` (Nm, Nx+1) when ``check_flux=True``.
    """
    H = np.asarray(H, dtype=float).ravel()
    X = np.asarray(X, dtype=float).ravel()
    N2 = np.asarray(N2, dtype=float)
    A0 = np.asarray(A0, dtype=complex).ravel()
    B0 = np.asarray(B0, dtype=complex).ravel()
    x = np.asarray(x, dtype=float).ravel()
    z = np.asarray(z, dtype=float).ravel()

    Nm = len(A0) if nmodes is None else int(nmodes)
    # with Q forcing the returned basis is baroclinic-only, so the eigen
    # problem must be solved for one extra (the barotropic) mode
    Nm_pre = Nm + 1 if Q is not None else Nm
    Nz = N2.shape[1]
    Nx = len(X)
    nsec = Nx + 1
    nx, nz = x.size, z.size

    if H.size != nsec:
        raise ValueError(f"H must have Nx+1={nsec} entries, got {H.size}")
    if N2.shape[0] != nsec:
        raise ValueError(f"N2 must have Nx+1={nsec} rows, got {N2.shape[0]}")

    ii = 1j

    # ---- vertical grid -------------------------------------------------
    Z = np.linspace(-np.nanmax(H), 0.0, Nz + 1)
    Z = 0.5 * (Z[1:] + Z[:-1])
    dz = float(np.nanmean(np.diff(Z)))

    deepest = np.nanmin(H[H != 0])
    ind_deep = int(np.abs(Z + deepest).argmin())
    if Nm_pre > Nz - ind_deep - 1:
        raise ValueError(
            f"not enough vertical resolution: {Nm_pre} modes requested, "
            f"only {Nz - ind_deep - 1} available on the shallowest flat")

    N2b = np.flipud(N2.T)                        # (Nz, nsec), bottom first

    phi, c, k = precompute_modes(H, N2b, Z, dz, omega, f, Nm_pre,
                                 cn_max=cn_max, verbose=verbose)

    # ---- optional: baroclinic-only basis with barotropic-flux forcing ----
    # CELT_Q.m semantics: the barotropic tide is *prescribed* as a volume
    # flux Q (m^2/s per unit width, conserved over every step) rather than
    # solved as a wave.  The barotropic mode is therefore dropped from the
    # basis, and A0 / B0 then refer to baroclinic modes 1..Nm.  This is what
    # Geoffroy et al. (2025) use: no barotropic boundary condition needed
    # and no spurious barotropic reflection off every step.
    src = None
    n_start = 1
    if Q is not None:
        phi = [p_[1:] for p_ in phi]
        c, k = c[1:], k[1:]
        Nm, n_start = c.shape[0], 0
        src = _q_source(H, X, phi, Z, dz, Nm, Q)

    # ---- attenuation rate alpha(x) -------------------------------------
    nu_sec = _as_sections(nu, nsec)
    N2sec = np.array([np.nanmean(N2b[:, i]) for i in range(nsec)])
    coef = (1.0 - (f / omega) ** 2) * (N2sec - omega**2) / c**2
    alpha = damp_scale * coef * nu_sec[None, :]

    if alpha_extra is None:
        a_extra = np.zeros_like(alpha)
    elif callable(alpha_extra):
        a_x = np.asarray(alpha_extra(x), dtype=float).ravel()
        a_extra = np.zeros_like(alpha)
        for i, m in enumerate(_section_masks(x, X)):
            if m.any():
                a_extra[:, i] = a_x[m].mean()
    else:
        a_extra = np.broadcast_to(np.asarray(alpha_extra, dtype=float),
                                  alpha.shape).copy()
    alpha = alpha + a_extra

    # ---- per-step attenuation factors ----------------------------------
    rL_all = np.ones((Nm, Nx), dtype=complex)
    rR_all = np.ones((Nm, Nx), dtype=complex)
    for i in range(Nx - 1):
        rL_all[:, i + 1] = np.exp(-alpha[:, i + 1] * (X[i + 1] - X[i]))
        rR_all[:, i] = np.exp(-alpha[:, i + 1] * (X[i + 1] - X[i]))

    # ---- solve ----------------------------------------------------------
    Xmat = np.zeros((2 * Nm, nsec), dtype=complex)   # column i = [A_i ; B_i]
    Xmat[:Nm, 0] = A0

    if method == "march":
        if verbose:
            print("marching through sections")
        # state = q + P @ B0
        q = np.zeros(2 * Nm, dtype=complex)
        q[:Nm] = A0
        P = np.zeros((2 * Nm, Nm), dtype=complex)
        P[Nm:, :] = np.eye(Nm)
        for i in range(Nx):
            blk = _step_blocks(i, H, X, phi, c, k, rL_all[:, i], rR_all[:, i],
                               dz, Nm, ii)
            u1, u2, u3, u4, p1, p2, p3, p4 = blk
            M = np.block([[u3, u4], [p3, -p4]])
            R = np.block([[u1, u2], [p1, -p2]])
            T = np.linalg.solve(M, R)            # local transfer matrix
            q = T @ q
            if src is not None:
                # global rows read  R x_in - M x_out = s , so the march
                # carries the source with the opposite sign
                q[:] -= np.linalg.solve(M, np.concatenate([src[:, i],
                                                           np.zeros(Nm)]))
            P = T @ P
        # Impose the boundary condition at the last section and solve for
        # the single unknown vector, the left-going amplitude B_0.
        #   r_end is None : B_{Nx} = B0           (old behaviour)
        #   r_end given   : B_{Nx} = r_end * A_{Nx} (partial reflection)
        if r_end is None:
            beta = np.linalg.solve(P[Nm:, :], B0 - q[Nm:])
        else:
            r = np.asarray(r_end, dtype=complex).ravel()
            if r.size != Nm:
                raise ValueError(f"r_end must have {Nm} entries, got {r.size}")
            PA, PB = P[:Nm, :], P[Nm:, :]
            lhs = PB - np.diag(r) @ PA
            beta = np.linalg.solve(lhs, np.diag(r) @ q[:Nm] - q[Nm:])

        # second pass: store the state on every flat
        q = np.zeros(2 * Nm, dtype=complex)
        q[:Nm] = A0
        P = np.zeros((2 * Nm, Nm), dtype=complex)
        P[Nm:, :] = np.eye(Nm)
        Xmat[:, 0] = q + P @ beta
        for i in range(Nx):
            blk = _step_blocks(i, H, X, phi, c, k, rL_all[:, i], rR_all[:, i],
                               dz, Nm, ii)
            u1, u2, u3, u4, p1, p2, p3, p4 = blk
            M = np.block([[u3, u4], [p3, -p4]])
            R = np.block([[u1, u2], [p1, -p2]])
            T = np.linalg.solve(M, R)
            q = T @ q
            if src is not None:
                # global rows read  R x_in - M x_out = s , so the march
                # carries the source with the opposite sign
                q[:] -= np.linalg.solve(M, np.concatenate([src[:, i],
                                                           np.zeros(Nm)]))
            P = T @ P
            Xmat[:, i + 1] = q + P @ beta
    else:
        if r_end is not None:
            raise NotImplementedError(
                "r_end is only implemented for method='march'")
        if verbose:
            print("assembling global matrix")
        G = sp.lil_matrix((2 * Nm * Nx, 2 * Nm * nsec), dtype=complex)
        F = np.zeros(2 * Nm * Nx, dtype=complex)
        for i in range(Nx):
            blk = _step_blocks(i, H, X, phi, c, k, rL_all[:, i], rR_all[:, i],
                               dz, Nm, ii)
            u1, u2, u3, u4, p1, p2, p3, p4 = blk
            r0, c0 = 2 * Nm * i, 2 * Nm * i
            G[r0:r0 + Nm, c0:c0 + Nm] = u1
            G[r0:r0 + Nm, c0 + Nm:c0 + 2 * Nm] = u2
            G[r0:r0 + Nm, c0 + 2 * Nm:c0 + 3 * Nm] = -u3
            G[r0:r0 + Nm, c0 + 3 * Nm:c0 + 4 * Nm] = -u4
            G[r0 + Nm:r0 + 2 * Nm, c0:c0 + Nm] = p1
            G[r0 + Nm:r0 + 2 * Nm, c0 + Nm:c0 + 2 * Nm] = -p2
            G[r0 + Nm:r0 + 2 * Nm, c0 + 2 * Nm:c0 + 3 * Nm] = -p3
            G[r0 + Nm:r0 + 2 * Nm, c0 + 3 * Nm:c0 + 4 * Nm] = p4
            if i == 0:
                F[0:2 * Nm] = np.concatenate([-u1 @ A0, -p1 @ A0])
            if i == Nx - 1:
                F[-2 * Nm:] += np.concatenate([u4 @ B0, -p4 @ B0])
            # the flux source goes in last: the boundary assignment above
            # would otherwise erase it on the first step (CELT_Q.m order)
            if src is not None:
                F[r0:r0 + Nm] += src[:, i]
        G = G[:, Nm:2 * Nm * nsec - Nm].tocsc()
        if verbose:
            print(f"inverting {G.shape[0]} x {G.shape[1]} matrix")
        ab = spla.splu(G).solve(F)
        ab = np.concatenate([A0, ab, B0]).reshape(nsec, 2 * Nm).T
        Xmat = ab

    A = Xmat[:Nm, :]
    B = Xmat[Nm:, :]

    # ---- fields ---------------------------------------------------------
    if verbose:
        print("constructing fields")
    masks = _section_masks(x, X)
    h = np.zeros(nx)
    u = np.zeros((nx, nz), dtype=complex)
    p = np.zeros((nx, nz), dtype=complex)
    uA = np.zeros((nx, nz), dtype=complex)
    uB = np.zeros((nx, nz), dtype=complex)
    pA = np.zeros((nx, nz), dtype=complex)
    pB = np.zeros((nx, nz), dtype=complex)

    phi0 = []
    for i in range(nsec):
        qz = np.full((Nm, nz), np.nan)
        for n in range(Nm):
            qz[n, :] = np.interp(-z, Z, phi[i][n, :], left=np.nan, right=np.nan)
        phi0.append(qz)

    for i in range(nsec):
        m = masks[i]
        if not m.any():
            continue
        h[m] = H[i]
        xs = x[m]
        dl = xs - (xs[0] if i == 0 else X[i - 1])
        dr = np.zeros_like(xs) if i == nsec - 1 else X[i] - xs

        ua = np.zeros((xs.size, nz), dtype=complex)
        ub = np.zeros((xs.size, nz), dtype=complex)
        pa = np.zeros((xs.size, nz), dtype=complex)
        pb = np.zeros((xs.size, nz), dtype=complex)
        for n in range(n_start, Nm):
            Aeps = (np.ones_like(xs, dtype=complex) if i == 0
                    else np.exp(-alpha[n, i] * dl))
            Beps = (np.ones_like(xs, dtype=complex) if i == nsec - 1
                    else np.exp(-alpha[n, i] * dr))
            ph = phi0[i][n, :]
            ua += np.outer(A[n, i] * Aeps * np.exp(ii * xs * k[n, i]), ph)
            ub += np.outer(B[n, i] * Beps * np.exp(-ii * xs * k[n, i]), ph)
            pa += np.outer(c[n, i] * A[n, i] * Aeps * np.exp(ii * xs * k[n, i]), ph)
            pb -= np.outer(c[n, i] * B[n, i] * Beps * np.exp(-ii * xs * k[n, i]), ph)
        uA[m, :] = ua
        uB[m, :] = ub
        pA[m, :] = pa
        pB[m, :] = pb
        u[m, :] = ua + ub
        p[m, :] = pa + pb

    flux_net = 0.5 * c * (np.abs(A) ** 2 - np.abs(B) ** 2) * H[None, :]

    return CeltSolution(u=u, p=p, h=h, A=A, B=B, c=c, k=k, H=H,
                        uA=uA, uB=uB, pA=pA, pB=pB,
                        alpha=alpha, N2sec=N2sec, flux_net=flux_net)
