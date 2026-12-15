#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""CELT (Coupled Equation for Linear Tides) 纯 Python 实现。

逐行翻译自 new/CELT.m (Sam Kelly, 2015)，参考：
  Kelly, Jones & Nash (2013), J. Phys. Oceanogr., 43, 1780-1797.
"""
import numpy as np
from scipy.linalg import eig as geig
from scipy.sparse import csc_matrix
from scipy.sparse.linalg import spsolve

G_ACC = 9.81


def modes(dz, N2, omega):
    N2 = np.asarray(N2, float).ravel()
    N = len(N2)
    H = dz * N
    D2 = np.zeros((N - 1, N - 1))
    idx = np.arange(1, N - 2)
    D2[idx, idx - 1] = 1.0 / dz**2
    D2[idx, idx] = -2.0 / dz**2
    D2[idx, idx + 1] = 1.0 / dz**2
    D2[0, 0] = -2.0 / dz**2
    D2[0, 1] = 1.0 / dz**2
    D2[N - 2, N - 2] = -2.0 / dz**2
    D2[N - 2, N - 3] = 1.0 / dz**2

    N2_tmp = 0.5 * (N2[:-1] + N2[1:])
    Amat = np.diag(-(N2_tmp - omega**2))

    k2, phi = geig(D2, Amat)
    k2 = np.real(k2)
    with np.errstate(divide="ignore", invalid="ignore"):
        C = 1.0 / np.sqrt(np.where(k2 > 0, k2, np.inf))
    C = np.where(np.isfinite(C) & (C <= 1000.0), C, 0.0)

    order = np.argsort(-C)
    C = C[order]
    phi = phi[:, order]

    phi = np.vstack([np.zeros((1, N - 1)), np.real(phi), np.zeros((1, N - 1))])
    phi = -np.diff(phi, axis=0) / dz
    phi = np.hstack([np.ones((N, 1)), phi])
    C = np.concatenate([[1.0], C])

    scale = np.sqrt(np.nansum(phi**2 * dz, axis=0) / H)
    scale[scale == 0] = np.inf
    phi = phi / scale
    flip = phi[N - 1, :] < 0
    phi[:, flip] = -phi[:, flip]
    return phi, C


def celt(H, X, A0, B0, N2, omega, f, nu, x, z):
    H = np.asarray(H, float).ravel()
    X = np.asarray(X, float).ravel()
    A0 = np.asarray(A0, complex).ravel()
    B0 = np.asarray(B0, complex).ravel()
    N2 = np.asarray(N2, float)
    x = np.asarray(x, float).ravel()
    z = np.asarray(z, float).ravel()

    Nm = len(A0)
    Nz = N2.shape[1]
    Nx = len(X)
    nx, nz = len(x), len(z)

    Z = np.linspace(-H.max(), 0, Nz + 1)
    Z = 0.5 * (Z[1:] + Z[:-1])
    dz = np.nanmean(np.diff(Z))

    hmin = np.min(H[H != 0]) if np.any(H != 0) else H.max()
    Nm0 = Nz - int(np.argmin(np.abs(Z - (-hmin))))
    if Nm > Nm0 - 1:
        raise ValueError("Not enough vertical resolution to match %d modes" % Nm)

    phi, cc, kk = [], [], []
    for i in range(Nx + 1):
        if H[i] != 0:
            ib = int(np.argmin(np.abs(Z - (-H[i]))))
            ph, cvec = modes(dz, N2[i, ib:], omega)
            ph = ph[:, :Nm].T
            cvec = cvec[:Nm]
            ph = np.hstack([np.zeros((Nm, ib)), ph])
            cvec = np.sqrt(1 - f**2 / omega**2) * cvec
            cvec[0] = np.sqrt(1 - f**2 / omega**2) * np.sqrt(G_ACC * H[i])
            kvec = (1 - f**2 / omega**2) * omega / cvec
            kvec[0] = (1 - f**2 / omega**2) * omega / cvec[0]
            phi.append(np.real(ph)); cc.append(cvec); kk.append(kvec)
        else:
            phi.append(np.zeros((Nm, Nz)))
            cc.append(np.zeros(Nm)); kk.append(np.zeros(Nm))

    G = np.zeros((Nm * Nx * 2, Nm * (Nx + 1) * 2), complex)
    F = np.zeros(Nm * Nx * 2, complex)

    for i in range(Nx):
        N20 = np.nanmean(N2[i, :])

        if i == 0:
            rL = np.ones(Nm)
        else:
            dx = X[i] - X[i - 1]
            rL = np.exp(-(dx / cc[i]) * nu * (1 - f**2 / omega**2)
                        * (N20 - omega**2) / cc[i]**2)
        if i == Nx - 1:
            rR = np.ones(Nm)
        else:
            dx = X[i + 1] - X[i]
            rR = np.exp(-(dx / cc[i + 1]) * nu * (1 - f**2 / omega**2)
                        * (N20 - omega**2) / cc[i + 1]**2)

        phL, phR = phi[i], phi[i + 1]
        kL, kR = kk[i], kk[i + 1]
        cL, cR = cc[i], cc[i + 1]
        eL = np.exp(1j * X[i] * kL)
        eR = np.exp(1j * X[i] * kR)

        OL = (phR[:, None, :] * phL[None, :, :]).sum(-1) * dz / H[i]
        OR = (phL[:, None, :] * phR[None, :, :]).sum(-1) * dz / H[i + 1]

        if H[i] > H[i + 1]:
            u1 = np.diag(rL * eL)
            u2 = np.diag(np.exp(-1j * X[i] * kL))
            if H[i + 1] == 0:
                u3 = np.zeros((Nm, Nm)); u4 = np.zeros((Nm, Nm))
            else:
                u3 = OL.T * eR
                u4 = OL.T * (rR * eR)
            if H[i + 1] == 0:
                p1 = np.diag(rL * cL * eL); p2 = np.diag(cL * np.exp(-1j * X[i] * kL))
                p3 = -np.diag(cL * eL); p4 = -np.diag(rL * cL * np.exp(-1j * X[i] * kL))
            else:
                p1 = OR * (cL * rL * eL)[None, :]
                p2 = OR * (cL * np.exp(-1j * X[i] * kL))[None, :]
                p3 = np.diag(cR * eR); p4 = np.diag(rR * cR * eR)
        else:
            if H[i] == 0:
                u1 = np.zeros((Nm, Nm)); u2 = np.zeros((Nm, Nm))
            else:
                u1 = OL * (rL * eL)[None, :]
                u2 = OL * (np.exp(-1j * X[i] * kL))[None, :]
            u3 = np.diag(eR); u4 = np.diag(rR * np.exp(-1j * X[i] * kR))
            if H[i] == 0:
                p1 = -np.diag(rR * cR * eR); p2 = -np.diag(cR * np.exp(-1j * X[i] * kR))
                p3 = np.diag(cR * eR); p4 = np.diag(rR * cR * eR)
            else:
                p1 = np.diag(rL * cL * eL); p2 = np.diag(cL * np.exp(-1j * X[i] * kL))
                p3 = OR.T * (cR * eR)[None, :]
                p4 = OR.T * (cR * rR * np.exp(-1j * X[i] * kR))[None, :]

        r0 = 2 * Nm * i
        G[r0:r0 + 2 * Nm, r0:r0 + 4 * Nm] = np.block([[u1, u2, -u3, -u4],
                                                     [p1, -p2, -p3, p4]])
        if i == 0:
            F[0:2 * Nm] += np.concatenate([-u1 @ A0, -p1 @ A0])
        if i == Nx - 1:
            F[-2 * Nm:] += np.concatenate([u4 @ B0, -p4 @ B0])

    G = G[:, Nm:-Nm]
    AB = spsolve(csc_matrix(G), F)
    AB = np.concatenate([A0, AB, B0])
    AB = AB.reshape(Nx + 1, 2 * Nm).T
    A = AB[:Nm, :]
    B = AB[Nm:, :]

    phi0 = np.zeros((Nx + 1, Nm, nz))
    for i in range(Nx + 1):
        for n in range(Nm):
            phi0[i, n] = np.interp(-z, Z, phi[i][n])
            if i in (0, 50, 100, 200) and n == 1:
                print('DBG', i, n, 'rowstd', round(float(np.std(phi[i][n])), 3),
                      'xrange', round(float((-z).min()), 1), round(float((-z).max()), 1),
                      'Zrange', round(float(Z[0]), 1), round(float(Z[-1]), 1),
                      'p0', np.round(phi0[i, n][:4], 5), 'fp', np.round(phi[i][n][:4], 5))

    h = np.zeros(nx)
    uA = np.zeros((nx, nz), complex)
    uB = np.zeros((nx, nz), complex)
    pA = np.zeros((nx, nz), complex)
    pB = np.zeros((nx, nz), complex)

    for i in range(Nx + 1):
        N20 = np.nanmean(N2[i, :])
        if i == 0:
            sel = x < X[0]
        elif i == Nx:
            sel = X[Nx - 1] <= x
        else:
            sel = (X[i - 1] <= x) & (x < X[i])
        if not np.any(sel):
            continue
        h[sel] = H[i]
        xi = x[sel]

        for n in range(1, Nm):
            alpha = nu * (1 - f**2 / omega**2) * (N20 - omega**2) / cc[i][n]**2
            if i == 0:
                Aeps = np.ones_like(xi)
                Beps = np.exp(-(X[0] - xi) / cc[i][n] * alpha)
            elif i == Nx:
                Aeps = np.exp(-(xi - X[Nx - 1]) / cc[i][n] * alpha)
                Beps = np.ones_like(xi)
            else:
                Aeps = np.exp(-(xi - X[i - 1]) / cc[i][n] * alpha)
                Beps = np.exp(-(X[i] - xi) / cc[i][n] * alpha)

            ea = A[n, i] * Aeps * np.exp(1j * xi * kk[i][n])
            eb = B[n, i] * Beps * np.exp(-1j * xi * kk[i][n])
            uA[sel] += ea[:, None] * phi0[i, n][None, :]
            uB[sel] += eb[:, None] * phi0[i, n][None, :]
            pA[sel] += (cc[i][n] * ea)[:, None] * phi0[i, n][None, :]
            pB[sel] += (-cc[i][n] * eb)[:, None] * phi0[i, n][None, :]

    return (uA + uB, pA + pB, h, A, B, np.array(cc), np.array(kk), uA, uB, pA, pB)
