#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""141_celt_py.py —— CELT (Coupled Equation for Linear Tides) 的纯 Python 实现。

逐行翻译自 new/CELT.m (Sam Kelly, 2015)，参考：
  Kelly, Jones & Nash (2013), J. Phys. Oceanogr., 43, 1780-1797.

MATLAB 在本机无法启动（license 5021），所以用 numpy/scipy 重写，
对外接口与 CELT.m 完全一致。

用法：
    from celt_py import celt
    u, p, h, A, B, c, k, uA, uB, pA, pB = celt(H, X, A0, B0, N2, omega, f, nu, x, z)
"""
import numpy as np
from scipy.linalg import eig as geig
from scipy.sparse import csc_matrix
from scipy.sparse.linalg import spsolve

G_ACC = 9.81


def modes(dz, N2, omega):
    """MODES 子函数：解垂向模态（广义特征值问题）。

    N2  : (Nz,) 层中心处的浮力频率平方
    返回 phi (Nz, Nz)（列 = 模态）和 C (Nz,)（特征速度）
    """
    N2 = np.asarray(N2, float).ravel()
    N = len(N2)
    H = dz * N

    # 二阶差分矩阵 (N-1)x(N-1)
    D2 = np.zeros((N - 1, N - 1))
    idx = np.arange(1, N - 2)
    D2[idx, idx - 1] = 1.0 / dz**2
    D2[idx, idx] = -2.0 / dz**2
    D2[idx, idx + 1] = 1.0 / dz**2
    # 上边界（刚盖）
    D2[0, 0] = -2.0 / dz**2
    D2[0, 1] = 1.0 / dz**2
    # 下边界（平底）
    D2[N - 2, N - 2] = -2.0 / dz**2
    D2[N - 2, N - 3] = 1.0 / dz**2

    N2_tmp = 0.5 * (N2[:-1] + N2[1:])
    Amat = np.diag(-(N2_tmp - omega**2))       # 非静力

    k2, phi = geig(D2, Amat)                   # 广义特征值
    k2 = np.real(k2)
    with np.errstate(divide="ignore", invalid="ignore"):
        C = 1.0 / np.sqrt(np.where(k2 > 0, k2, np.inf))
    C = np.where(np.isfinite(C) & (C <= 1000.0), C, 0.0)

    order = np.argsort(-C)                     # 按特征速度降序
    C = C[order]
    phi = phi[:, order]

    # 补边界值，差分得 U/P 结构
    phi = np.vstack([np.zeros((1, N - 1)), phi, np.zeros((1, N - 1))])
    phi = -np.diff(phi, axis=0) / dz

    # 加表面模态
    phi = np.hstack([np.ones((N, 1)), phi])
    C = np.concatenate([[1.0], C])

    # 归一化
    scale = np.sqrt(np.nansum(phi**2 * dz, axis=0) / H)
    scale[scale == 0] = np.inf
    phi = phi / scale
    flip = phi[N - 1, :] < 0
    phi[:, flip] = -phi[:, flip]
    return phi, C


def celt(H, X, A0, B0, N2, omega, f, nu, x, z):
    """CELT 主函数，接口与 CELT.m 一致。

    H  (Nx+1,)   台阶水深（正）
    X  (Nx,)     台阶位置
    A0 (Nm,)     从左入射的强迫
    B0 (Nm,)     从右入射的强迫
    N2 (Nx+1, Nz) 层结（浅→深）
    x  (nx,)     输出水平坐标（m）
    z  (nz,)     输出垂向坐标（正，距底高度）
    """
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

    # 垂向分辨率检查
    hmin = np.min(H[H != 0]) if np.any(H != 0) else H.max()
    Nm0 = Nz - int(np.argmin(np.abs(Z - (-hmin))))
    if Nm > Nm0 - 1:
        raise ValueError("Not enough vertical resolution to match %d modes" % Nm)

    # ---- 结构函数 ----
    phi, cc, kk = [], [], []
    for i in range(Nx + 1):
        if H[i] != 0:
            ib = int(np.argmin(np.abs(Z - (-H[i]))))
            ph, cvec = modes(dz, N2[i, ib:], omega)
            ph = ph[:, :Nm].T                  # (Nm, Nz-ib)
            cvec = cvec[:Nm]
            ph = np.hstack([np.zeros((Nm, ib)), ph])   # 海底以下补零
            cvec = np.sqrt(1 - f**2 / omega**2) * cvec
            cvec[0] = np.sqrt(1 - f**2 / omega**2) * np.sqrt(G_ACC * H[i])
            kvec = (1 - f**2 / omega**2) * omega / cvec
            kvec[0] = (1 - f**2 / omega**2) * omega / cvec[0]
            phi.append(ph); cc.append(cvec); kk.append(kvec)
        else:
            phi.append(np.zeros((Nm, Nz)))
            cc.append(np.zeros(Nm)); kk.append(np.zeros(Nm))

    # ---- 装配耦合矩阵 ----
    G = np.zeros((Nm * Nx * 2, Nm * (Nx + 1) * 2), complex)
    F = np.zeros(Nm * Nx * 2, complex)

    for i in range(Nx):
        N20 = np.nanmean(N2[i, :]) if N2.shape[0] > i else np.nanmean(N2[:, i])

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

        # 模态重叠积分 O_LR(n,m) = sum(phi_R(m) * phi_L(n)) / H * dz
        OL = (phR[:, None, :] * phL[None, :, :]).sum(-1) * dz / H[i]
        OR = (phL[:, None, :] * phR[None, :, :]).sum(-1) * dz / H[i + 1]

        if H[i] > H[i + 1]:          # 变浅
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
        else:                         # 变深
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

        r0, c0 = 2 * Nm * i, 2 * Nm * i
        G[r0:r0 + 2 * Nm, c0:c0 + 4 * Nm] = np.block([[u1, u2, -u3, -u4],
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

    # ---- 构造场 ----
    phi0 = np.zeros((Nx + 1, Nm, nz))
    for i in range(Nx + 1):
        for n in range(Nm):
            phi0[i, n] = np.interp(-z, Z, phi[i][n])

    h = np.zeros(nx)
    u = np.zeros((nx, nz), complex)
    uA = np.zeros((nx, nz), complex)
    uB = np.zeros((nx, nz), complex)
    p = np.zeros((nx, nz), complex)
    pA = np.zeros((nx, nz), complex)
    pB = np.zeros((nx, nz), complex)

    for i in range(Nx + 1):
        N20 = np.nanmean(N2[i, :]) if N2.shape[0] > i else np.nanmean(N2[:, i])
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

            ea = A(n, i) * Aeps * np.exp(1j * xi * kk[i][n])
            eb = B(n, i) * Beps * np.exp(-1j * xi * kk[i][n])
            uA[sel] += ea[:, None] * phi0[i, n][None, :]
            uB[sel] += eb[:, None] * phi0[i, n][None, :]
            pA[sel] += (cc[i][n] * ea)[:, None] * phi0[i, n][None, :]
            pB[sel] += (-cc[i][n] * eb)[:, None] * phi0[i, n][None, :]

    u = uA + uB
    p = pA + pB
    return u, p, h, A, B, np.array(cc), np.array(kk), uA, uB, pA, pB
