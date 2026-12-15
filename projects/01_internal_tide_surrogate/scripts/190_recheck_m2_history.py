# -*- coding: utf-8 -*-
"""190_recheck_m2_history.py —— 用高通估计器复核 docs/06 里的历史 M2 数字。

旧口径（185 的 fit_amp）：只拟合 {cos(M2), sin(M2)}，无常数项、不去趋势。
新口径（186 的 fit_amp_hp）：48 h 低通做高通 + 两端裁 48 h + 拟合 {cos, sin, 常数}。

输出：results/recheck_m2_history.csv
每行：断面、网格、M2 峰/中位（新）、M2 峰/中位（旧）、M4/M2 中位（新）、
      M2 断面水位中位、M2 斜压中位/峰。
"""
import os
import sys
import importlib.util
import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__)); PROJ = os.path.dirname(HERE)
ML = os.path.join(PROJ, "data", "ml"); RES = os.path.join(PROJ, "results")

spec = importlib.util.spec_from_file_location("m186", os.path.join(HERE, "186_m2_baroclinic.py"))
m186 = importlib.util.module_from_spec(spec); spec.loader.exec_module(m186)

M2, M4 = m186.M2, m186.M4

# docs/06 §9.10 表里的断面（按论文口径）
CASES = ["r09", "v1", "v3", "v4", "v5", "tja1", "msacs2", "msacs2_l15", "msacs2_e0"]


def fit_amp_old(u, t_h, freq, dt_h=1.5):
    """旧口径：只拟合 cos/sin，无常数项、不去趋势（复现 185 的行为）。"""
    w = 2 * np.pi * freq * t_h / 24.0
    D = np.stack([np.cos(w), np.sin(w)], 1)
    q = u.reshape(u.shape[0], -1)
    c = np.linalg.lstsq(D, q, rcond=None)[0]
    return np.hypot(c[0], c[1]).reshape(u.shape[1:])


def elev_amp(el, t_h, dt_h=1.5):
    """断面 M2 水位振幅（逐 x）。"""
    ker = np.ones(32) / 32
    idx = np.arange(el.shape[0])
    m = (idx >= 32) & (idx <= el.shape[0] - 1 - 32)
    w = 2 * np.pi * M2 * t_h / 24.0
    D = np.stack([np.cos(w)[m], np.sin(w)[m], np.ones(m.sum())], 1)
    out = np.empty(el.shape[1])
    for i in range(el.shape[1]):
        y = el[:, i] - np.convolve(el[:, i], ker, "same")
        c = np.linalg.lstsq(D, y[m], rcond=None)[0]
        out[i] = np.hypot(c[0], c[1])
    return out


def main():
    rows = []
    for case in CASES:
        p = os.path.join(ML, "schism_2dv_%s.npz" % case)
        if not os.path.exists(p):
            print("缺", case); continue
        d = np.load(p)
        u, z, t = d["u"].astype("f8"), d["z"].astype("f8"), d["t"] * 24.0
        nx, nz = u.shape[1], u.shape[2]

        A2 = m186.fit_amp_hp(u, t, M2)
        A4 = m186.fit_amp_hp(u, t, M4)
        ub = m186.barotropic(u, z)
        up = u - ub[..., None]
        A2p = m186.fit_amp_hp(up, t, M2)
        A2old = fit_amp_old(u, t, M2)

        em = elev_amp(d["elev"].astype("f8"), t)

        rows.append(dict(
            case=case, nx=nx, nz=nz, frames=u.shape[0],
            A2_peak_new=A2.max(), A2_med_new=np.median(A2),
            A2_peak_old=A2old.max(), A2_med_old=np.median(A2old),
            ratio_peak=A2old.max() / max(A2.max(), 1e-12),
            ratio_med=np.median(A2old) / max(np.median(A2), 1e-12),
            A2p_med_new=np.median(A2p), A2p_peak_new=A2p.max(),
            M4M2_med=np.nanmedian(A4 / np.maximum(A2, 1e-9)),
            elevM2_med=np.median(em), elevM2_max=em.max(),
        ))
        print("%-11s 新峰 %.3f 新中位 %.3f | 旧峰 %.3f 旧中位 %.3f | 放大 %.1f×/%.1f× | 斜压中位 %.3f | 水位中位 %.4f"
              % (case, A2.max(), np.median(A2), A2old.max(), np.median(A2old),
                 A2old.max() / max(A2.max(), 1e-12), np.median(A2old) / max(np.median(A2), 1e-12),
                 np.median(A2p), np.median(em)))

    df = pd.DataFrame(rows)
    out = os.path.join(RES, "recheck_m2_history.csv")
    df.to_csv(out, index=False)
    print("\n已写", out)


if __name__ == "__main__":
    main()
