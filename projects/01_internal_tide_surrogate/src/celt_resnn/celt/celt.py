"""
Pure-Python implementation of the CELT coupled-mode linear internal-tide model.

Ported from the MATLAB reference (Kelly, Jones & Nash, 2013) and the notebook
implementation in this repository. It depends only on NumPy/SciPy, so the
linear physical base can be generated without MATLAB or a supercomputer.

The output velocity ``u`` is a *complex amplitude* on the output grid; an
instantaneous field is obtained as ``Re(u * exp(i*omega*t))``.
"""
from __future__ import annotations

import numpy as np
import scipy.linalg as la
import scipy.sparse as sp
import scipy.sparse.linalg as spla
from scipy.interpolate import interp1d
import warnings

warnings.filterwarnings("ignore", category=RuntimeWarning)
warnings.filterwarnings("ignore", category=UserWarning)


# ---------------------------------------------------------------------------
# Vertical modes
# ---------------------------------------------------------------------------
def modes_strict(dz, N2_profile, omega, f, g=9.81):
    """Compute vertical modes, replicating the MATLAB normalisation logic."""
    Nz = len(N2_profile)
    H = dz * Nz

    d2_diag = -2 * np.ones(Nz - 1) / dz ** 2
    d2_off = np.ones(Nz - 2) / dz ** 2
    D2 = np.diag(d2_diag, 0) + np.diag(d2_off, 1) + np.diag(d2_off, -1)

    N2_mid = (N2_profile[:-1] + N2_profile[1:]) / 2
    A = np.diag(-(N2_mid - omega ** 2))

    vals, vecs = la.eig(D2, A)
    k2 = np.real(vals)
    with np.errstate(divide="ignore", invalid="ignore"):
        k2[k2 < 0] = np.inf
        C = 1.0 / np.sqrt(k2)
    C[np.isnan(C)] = 0
    C[C > 1000] = 0

    idx = np.argsort(C)[::-1]
    C = C[idx]
    phi = vecs[:, idx]

    zeros_row = np.zeros((1, phi.shape[1]))
    phi = np.vstack((zeros_row, phi, zeros_row))
    phi = -np.diff(phi, axis=0) / dz

    phi = np.hstack((np.ones((Nz, 1)), phi))  # barotropic mode 0

    norm_vals = np.nansum(phi ** 2 * dz, axis=0) / H
    norm_factor = np.sqrt(norm_vals)
    norm_factor[norm_factor == 0] = np.inf
    phi = phi / norm_factor[None, :]

    neg = phi[-1, :] < 0
    phi[:, neg] = -phi[:, neg]
    return phi, C


# ---------------------------------------------------------------------------
# Main model
# ---------------------------------------------------------------------------
def celt(H_flats, X_steps, A0, B0, N2_matrix, omega, f, nu, x_out, z_out):
    """
    Solve the coupled linear tide problem and reconstruct the fields.

    Returns ``(u, p, h_map, A_coeffs, B_coeffs, c_list, k_list)`` where ``u``
    and ``p`` have shape (nx, nz) and are complex.
    """
    Nm = len(A0)
    if N2_matrix.shape[0] == len(H_flats):
        N2_local = N2_matrix.T
    else:
        N2_local = N2_matrix

    Nx = len(X_steps)
    Nz = N2_local.shape[0]
    nx = len(x_out)
    nz = len(z_out)
    ii = 1j
    g = 9.81

    Z_edges = np.linspace(-np.max(H_flats), 0, Nz + 1)
    Z = (Z_edges[1:] + Z_edges[:-1]) / 2
    dz = np.abs(Z[1] - Z[0])

    # ---- Modes on each flat ----
    phi_list, c_list, k_list = [], [], []
    for i in range(Nx + 1):
        if H_flats[i] != 0:
            ind_b = np.argmin(np.abs(Z - (-H_flats[i])))
            curr_N2 = N2_local[ind_b:, i]
            phi_raw, c_raw = modes_strict(dz, curr_N2, omega, f, g)
            phi_curr = phi_raw[:, :Nm]
            c_curr = c_raw[:Nm]
            if ind_b > 0:
                phi_full = np.vstack((np.zeros((ind_b, Nm)), phi_curr))
            else:
                phi_full = phi_curr
            phi_list.append(phi_full.T)

            factor = np.sqrt(1 - f ** 2 / omega ** 2)
            c_curr = factor * c_curr
            c_curr[0] = factor * np.sqrt(g * H_flats[i])
            k_curr = (1 - f ** 2 / omega ** 2) * omega / c_curr
            c_list.append(c_curr)
            k_list.append(k_curr)
        else:
            phi_list.append(np.zeros((Nm, Nz)))
            c_list.append(np.zeros(Nm))
            k_list.append(np.zeros(Nm))

    # ---- Global coupling matrix ----
    total_dof = 2 * Nm * Nx
    G = sp.lil_matrix((total_dof, total_dof + 2 * Nm), dtype=complex)
    F = np.zeros((total_dof, 1), dtype=complex)

    for i in range(Nx):
        N20 = np.mean(N2_local[:, i])
        phi_L, phi_R = phi_list[i], phi_list[i + 1]
        k_L, k_R = k_list[i], k_list[i + 1]
        c_L, c_R = c_list[i], c_list[i + 1]
        H_L, H_R = H_flats[i], H_flats[i + 1]
        X = X_steps[i]

        if i == 0:
            rL = np.ones(Nm)
        else:
            dx = X_steps[i] - X_steps[i - 1]
            rL = np.exp(
                -(dx / c_L) * nu * (1 - f ** 2 / omega ** 2)
                * (N20 - omega ** 2) / c_L ** 2
            )
        if i == Nx - 1:
            rR = np.ones(Nm)
        else:
            dx = X_steps[i + 1] - X_steps[i]
            rR = np.exp(
                -(dx / c_R) * nu * (1 - f ** 2 / omega ** 2)
                * (N20 - omega ** 2) / c_R ** 2
            )

        if H_L > H_R:  # getting shallower
            M_u = (phi_L @ phi_R.T) * dz / H_L
            M_p = (phi_R @ (phi_L * c_L[:, None]).T) * dz / H_R
            u1 = np.diag(rL * np.exp(ii * X * k_L))
            u2 = np.diag(np.exp(-ii * X * k_L))
            u3 = M_u * np.exp(ii * X * k_R)[None, :]
            u4 = M_u * (rR * np.exp(-ii * X * k_R))[None, :]
            p1 = M_p * (rL * np.exp(ii * X * k_L))[None, :]
            p2 = M_p * np.exp(-ii * X * k_L)[None, :]
            p3 = np.diag(c_R * np.exp(ii * X * k_R))
            p4 = np.diag(rR * c_R * np.exp(-ii * X * k_R))
        else:  # getting deeper
            M_u = (phi_R @ phi_L.T) * dz / H_R
            M_p = (phi_L @ (phi_R * c_R[:, None]).T) * dz / H_L
            u1 = M_u * (rL * np.exp(ii * X * k_L))[None, :]
            u2 = M_u * np.exp(-ii * X * k_L)[None, :]
            u3 = np.diag(np.exp(ii * X * k_R))
            u4 = np.diag(rR * np.exp(-ii * X * k_R))
            p1 = np.diag(rL * c_L * np.exp(ii * X * k_L))
            p2 = np.diag(c_L * np.exp(-ii * X * k_L))
            p3 = M_p * np.exp(ii * X * k_R)[None, :]
            p4 = M_p * (rR * np.exp(-ii * X * k_R))[None, :]

        r_s, c_s = i * 2 * Nm, i * 2 * Nm
        G[r_s:r_s + Nm, c_s:c_s + Nm] = u1
        G[r_s:r_s + Nm, c_s + Nm:c_s + 2 * Nm] = u2
        G[r_s:r_s + Nm, c_s + 2 * Nm:c_s + 3 * Nm] = -u3
        G[r_s:r_s + Nm, c_s + 3 * Nm:c_s + 4 * Nm] = -u4
        G[r_s + Nm:r_s + 2 * Nm, c_s:c_s + Nm] = p1
        G[r_s + Nm:r_s + 2 * Nm, c_s + Nm:c_s + 2 * Nm] = -p2
        G[r_s + Nm:r_s + 2 * Nm, c_s + 2 * Nm:c_s + 3 * Nm] = -p3
        G[r_s + Nm:r_s + 2 * Nm, c_s + 3 * Nm:c_s + 4 * Nm] = p4

        if i == 0:
            F[0:Nm] += -u1 @ A0.reshape(-1, 1)
            F[Nm:2 * Nm] += -p1 @ A0.reshape(-1, 1)
        if i == Nx - 1:
            F[-2 * Nm:-Nm] += u4 @ B0.reshape(-1, 1)
            F[-Nm:] += -p4 @ B0.reshape(-1, 1)

    G_solve = G[:, Nm:-Nm].tocsc()
    AB = spla.spsolve(G_solve, F)
    AB_full = np.concatenate((A0, AB, B0))
    AB_matrix = AB_full.reshape((Nx + 1, 2 * Nm)).T
    A_coeffs = AB_matrix[:Nm, :]
    B_coeffs = AB_matrix[Nm:, :]

    # ---- Field reconstruction ----
    u = np.zeros((nx, nz), dtype=complex)
    p = np.zeros((nx, nz), dtype=complex)
    h_map = np.zeros(nx)

    phi0_list = []
    for i in range(Nx + 1):
        f_int = interp1d(Z, phi_list[i], axis=1, kind="linear",
                         bounds_error=False, fill_value=0.0)
        phi0_list.append(f_int(-z_out))

    for i in range(Nx + 1):
        if i == 0:
            ind_x = x_out < X_steps[0]
        elif i == Nx:
            ind_x = X_steps[Nx - 1] <= x_out
        else:
            ind_x = (X_steps[i - 1] <= x_out) & (x_out < X_steps[i])
        if not np.any(ind_x):
            continue
        h_map[ind_x] = H_flats[i]

        valid_modes = slice(1, Nm)  # baroclinic modes only
        k_vec = k_list[i][valid_modes]
        c_vec = c_list[i][valid_modes]
        phi_mat = phi0_list[i][valid_modes, :]
        A_vec = A_coeffs[valid_modes, i]
        B_vec = B_coeffs[valid_modes, i]
        x_c = x_out[ind_x]

        decay = nu * (1 - f ** 2 / omega ** 2) * (N20 - omega ** 2) / c_vec ** 3
        if i == 0:
            dist = X_steps[i] - x_c
            Ae, Be = 1.0, np.exp(-dist[None, :] * decay[:, None])
        elif i == Nx:
            dist = x_c - X_steps[i - 1]
            Ae, Be = np.exp(-dist[None, :] * decay[:, None]), 1.0
        else:
            d_A = x_c - X_steps[i - 1]
            d_B = X_steps[i] - x_c
            Ae = np.exp(-d_A[None, :] * decay[:, None])
            Be = np.exp(-d_B[None, :] * decay[:, None])

        Phase = np.exp(ii * x_c[None, :] * k_vec[:, None])
        Phase_conj = np.exp(-ii * x_c[None, :] * k_vec[:, None])
        W_A = (A_vec[:, None] * Ae) * Phase
        W_B = (B_vec[:, None] * Be) * Phase_conj
        u[ind_x, :] += (W_A + W_B).T @ phi_mat
        W_p = c_vec[:, None] * (W_A - W_B)
        p[ind_x, :] += W_p.T @ phi_mat

    return u, p, h_map, A_coeffs, B_coeffs, c_list, k_list
