# -*- coding: utf-8 -*-
"""22_compare_inputs.py —— SCHISM 与 CELT 两侧初始条件/输入的可视化对照。

输出：results/inputs_compare.png（2×3 面板）
    1 地形剖面对比（SCHISM hgrid vs CELT H_profile）
    2 层结 N² 对比（SCHISM ts.ic vs CELT N2_interpolated，浅/中/深三处）
    3 边界强迫（SCHISM 两端 M2 振幅 vs CELT A0/B0 模态振幅）
    4 CELT 各模态相速 c（前 4 阶，沿 x）
    5 垂向网格（SCHISM 61 层 vs CELT 1800 层，层厚分布）
    6 CELT 原始 |u| 场（展示量级）
"""
import os, numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.abspath(__file__)); PROJ = os.path.dirname(HERE)
UP = os.path.dirname(PROJ)
CASE = os.path.join(PROJ, "schism_2dv_r01_openbc")
NPZ = os.path.join(UP, "R_results", "R01_results.npz")

plt.rcParams["font.sans-serif"] = ["PingFang SC", "Arial Unicode MS"]
plt.rcParams["axes.unicode_minus"] = False
G = 9.81


# ---------- SCHISM ----------
def read_hgrid(cd):
    L = open(os.path.join(cd, "hgrid.gr3")).read().split("\n")
    nn = int(L[1].split()[1]); nx = nn // 2
    lon = np.array([float(L[2 + i].split()[1]) for i in range(nx)])
    lat = np.array([float(L[2 + i].split()[2]) for i in range(nx)])
    H = np.array([float(L[2 + i].split()[3]) for i in range(nx)])
    dl = np.diff(lon) * np.pi / 180 * np.cos(np.radians(.5 * (lat[1:] + lat[:-1]))) * 6371.
    dt = np.diff(lat) * np.pi / 180 * 6371.
    x = np.concatenate([[0], np.cumsum(np.hypot(dl, dt))])
    return x, H, lat.mean()


def read_vgrid(cd):
    L = [l.strip() for l in open(os.path.join(cd, "vgrid.in")) if l.strip()]
    nsig = int(L[1].split()[0])
    # 混合坐标：跳过 Z levels / S levels 的头，取 "i value" 形式的 sigma 值
    if any(w.startswith("S levels") for w in L):
        i0 = next(i for i, w in enumerate(L) if w.startswith("S levels"))
        body = L[i0 + 2:]                    # 跳过 theta_s/theta_b/hc 那一行
    else:
        body = L[2:]
    sig = []
    for l in body:
        p = l.split()
        if len(p) == 2 and p[0].isdigit():
            try:
                sig.append(float(p[1]))
            except ValueError:
                pass
    sig = np.array(sig[-nsig:])
    return sig


def read_ts(cd, lat0):
    rows = []
    for l in open(os.path.join(cd, "ts.ic")):
        p = l.split()
        if len(p) >= 4:
            try:
                rows.append([float(p[1]), float(p[2]), float(p[3])])
            except ValueError:
                pass
    a = np.array(rows)
    z, T, S = a[:, 0], a[:, 1], a[:, 2]
    o = np.argsort(z)
    z, T, S = z[o], T[o], S[o]
    try:
        import gsw
        p = gsw.p_from_z(z, lat0)
        SA = gsw.SA_from_SP(S, p, 118.0, lat0)
        CT = gsw.CT_from_t(SA, T, p)
        N2, pm = gsw.Nsquared(SA, CT, p, lat0)
        if len(N2) == len(z) - 1:            # N² 是层界面量，取中点深度
            z = 0.5 * (z[1:] + z[:-1])
        return z, N2
    except Exception:
        # 简化：线性 EOS
        rho = 1027 - 0.2 * (T - 20) + 0.75 * (S - 35)
        N2 = np.gradient(-G / 1027. * rho, z)
        return z, N2


def read_bctides(cd):
    txt = open(os.path.join(cd, "bctides.in")).read().split("\n")
    amp = []
    for i, l in enumerate(txt):
        if l.strip().startswith("2 3 4") or l.strip().startswith("2 2 4"):
            tag = l.split("!")[1].strip() if "!" in l else ""
            val = 0.0
            for j in range(i + 1, min(i + 4, len(txt))):
                s = txt[j].strip()
                if s and s[0].isdigit():
                    try:
                        val = float(s.split()[0]); break
                    except ValueError:
                        pass
            amp.append((tag, val))
    return amp


def main():
    x, H, lat0 = read_hgrid(CASE)
    sig = read_vgrid(CASE)
    z_ts, N2_ts = read_ts(CASE, lat0)
    bcs = read_bctides(CASE)

    d = np.load(NPZ)
    xc = d["x_out"] / 1000.0
    Hc = d["H_profile"]
    zc = d["z_out"]
    N2c = d["N2_interpolated_values"]      # (1800, 1024)
    cc = d["c"]; kk = d["k"]
    uc = d["u"]

    fig, ax = plt.subplots(2, 3, figsize=(17.5, 8.6))

    # ---- 1 地形 ----
    a = ax[0, 0]
    a.fill_between(x, 0, -H, color="0.75", step="mid", label="SCHISM hgrid")
    a.plot(xc, -Hc, "r-", lw=1.6, label="CELT H_profile")
    a.set_xlabel("x (km)"); a.set_ylabel("高程 (m)")
    a.set_title("① 地形：两侧是否同一条断面")
    a.legend(fontsize=8, loc="lower left"); a.grid(alpha=.3)
    a.set_ylim(-max(H) * 1.08, 120)

    # ---- 2 层结 ----
    a = ax[0, 1]
    a.plot(N2_ts, z_ts, "o-", ms=2.5, lw=1.2, label="SCHISM ts.ic")
    for frac, col in zip([0.1, 0.5, 0.9], ["#1f77b4", "#2ca02c", "#d62728"]):
        j = int(frac * (len(xc) - 1))
        a.plot(N2c[:, j], -zc, "-", lw=1.1, color=col, alpha=.85,
               label="CELT x=%.0f km" % xc[j])
    a.set_xlabel("N² (1/s²)"); a.set_ylabel("深度 (m)")
    a.set_title("② 层结：SCHISM ts.ic vs CELT 插值")
    a.legend(fontsize=7); a.grid(alpha=.3)
    a.set_ylim(-max(H) * 1.05, 30); a.set_xlim(-1e-6, 8e-4)

    # ---- 3 边界强迫 ----
    a = ax[0, 2]
    lbl, val = [], []
    for tag, v in bcs:
        lbl.append(tag.split(":")[0].replace("end", "").strip() or "bnd")
        val.append(v)
    lbl.append("CELT A0[1]"); val.append(0.05)
    lbl.append("CELT B0[1]"); val.append(0.0)
    cols = ["#4c72b0"] * len(bcs) + ["#dd8452", "#dd8452"]
    b = a.bar(range(len(val)), val, color=cols)
    a.set_xticks(range(len(val)))
    a.set_xticklabels([l.replace(" ", "\n") for l in lbl], fontsize=7)
    a.set_ylabel("振幅 (m 或 模态单位)")
    a.set_title("③ 边界强迫：SCHISM 两端 vs CELT 入射")
    for r, v in zip(b, val):
        a.text(r.get_x() + r.get_width() / 2, v + 0.01 * max(val),
               "%.3f" % v, ha="center", fontsize=7)
    a.grid(alpha=.3, axis="y")

    # ---- 4 模态相速 ----
    a = ax[1, 0]
    for n, col in zip(range(4), ["k", "#1f77b4", "#2ca02c", "#d62728"]):
        a.plot(xc, cc[n], "-", lw=1.4, color=col, label="模态 %d" % n)
    a.set_yscale("log"); a.set_xlabel("x (km)"); a.set_ylabel("相速 c (m/s)")
    a.set_title("④ CELT 各模态相速（模态0=正压）")
    a.legend(fontsize=8); a.grid(alpha=.3, which="both")

    # ---- 5 垂向网格 ----
    a = ax[1, 1]
    zsig = sig * max(H)                      # sigma × 最大水深 → 近似深度
    dz_s = np.diff(np.sort(-zsig))
    a.semilogy(-np.sort(zsig)[:-1], np.abs(dz_s), "o-", ms=3, lw=1.2, label="SCHISM 61 层")
    a.axhline(zc[1] - zc[0], color="r", ls="--", lw=1.2,
              label="CELT Δz=%.2f m (1800 层)" % (zc[1] - zc[0]))
    a.set_xlabel("深度 (m)"); a.set_ylabel("层厚 (m)")
    a.set_title("⑤ 垂向分辨率")
    a.legend(fontsize=8); a.grid(alpha=.3, which="both")

    # ---- 6 CELT |u| ----
    a = ax[1, 2]
    Um = np.abs(uc)
    pc = a.pcolormesh(xc, -zc, Um.T, cmap="magma", shading="auto")
    a.plot(xc, -Hc, "c-", lw=1)
    a.set_xlabel("x (km)"); a.set_ylabel("深度 (m)")
    a.set_title("⑥ CELT |u| 原始场（量级 %.0e）" % np.nanmax(Um))
    plt.colorbar(pc, ax=a, label="m/s")

    for a in ax.ravel():
        a.tick_params(labelsize=8)
    fig.tight_layout()
    os.makedirs(os.path.join(PROJ, "results"), exist_ok=True)
    out = os.path.join(PROJ, "results", "inputs_compare.png")
    fig.savefig(out, dpi=150)
    print("saved", out)
    print("SCHISM H %.0f~%.0f m, x %.0f km" % (H.min(), H.max(), x[-1]))
    print("CELT   H %.0f~%.0f m, x %.0f km" % (Hc.min(), Hc.max(), xc[-1]))
    print("SCHISM 边界:", bcs)
    print("CELT |u| max %.2e, 模态1 c=%.2f m/s" % (np.nanmax(np.abs(uc)), cc[1].mean()))


if __name__ == "__main__":
    main()
