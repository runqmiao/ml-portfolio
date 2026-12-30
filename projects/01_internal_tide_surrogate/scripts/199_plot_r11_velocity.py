# -*- coding: utf-8 -*-
"""199_plot_r11_velocity.py —— r11 速度场可视化（用户：“把速度给我可视化一下”）

输入：data/ml/schism_2dv_r11.npz（197 导出）、schism_2dv_r10/design.json（设计 mode-1 入射 A）
输出：results/schism_r11_速度_6_速度场.png（2×3）

(a) 瞬时总速度 u(x,z) @ t*=9.625 d（晚窗 rms(u′) 最大时刻）
(b) 同 (a)，上层 0–500 m 放大
(c) 时均流 ⟨u⟩ 上层 0–500 m（晚窗 t≥3 d 平均）
(d) 斜压 M2 速度振幅 |U′|(x,z)（`[cos,sin,1,t]` 最小二乘）
(e) x≈50 km 深度–时间（0–500 m）：u′ − ⟨u′⟩（M2 振荡）
(f) x≈50 km 垂向剖面：实测 |U′|(z) vs 设计 mode-1 形函数 A·c₁·|W′(z)|

符号约定：u>0 沿断面指向浅端（ux_hat,uy_hat = −0.5596, +0.8288）；深度 z>0 向下。
"""
import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

plt.rcParams["font.sans-serif"] = ["Arial Unicode MS", "Hiragino Sans GB", "PingFang HK", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False
plt.rcParams["figure.facecolor"] = "white"

HERE = os.path.dirname(os.path.abspath(__file__))
PROJ = os.path.dirname(HERE)
RES = os.path.join(PROJ, "results")
NEW = os.environ.get("CELT_DATA_ROOT",
                     "/Users/miaorunqiao/mrq/mrqq/haixing/Linear_Internal_Wave_model/new/celt-residual-nn")
M2 = 1.405189028e-4
LATE_T = 3.0


def load(name):
    d = np.load(os.path.join(NEW, "data", "ml", name + ".npz"))
    return dict(u=d["u"].astype(float), z=d["z"].astype(float), elev=d["elev"].astype(float),
                t=d["t"].astype(float), x_km=d["x_km"].astype(float), H=d["H"].astype(float),
                nx=int(d["nx"]), nz=int(d["nz"]))


def layer_w(z):
    dz = -np.diff(z, axis=-1)
    w = np.empty_like(z)
    w[..., 0] = 0.5 * dz[..., 0]
    w[..., 1:-1] = 0.5 * (dz[..., :-1] + dz[..., 1:])
    w[..., -1] = 0.5 * dz[..., -1]
    return np.maximum(w, 0)


def m2_complex(y, t, late):
    ts = t * 86400.0
    A = np.column_stack([np.cos(M2 * ts), np.sin(M2 * ts), np.ones_like(ts), ts / 86400.0])
    ns = int(np.asarray(late).sum())
    c = np.linalg.pinv(A[late]) @ y[late].reshape(ns, -1)
    return (c[0] + 1j * c[1]).reshape(y.shape[1:])


def design_phi():
    """复刻 195/198：用 192 的 ts.ic + 深端 H 解 mode-1 → (zg, Wp, c1, A)。"""
    import importlib.util, json
    spec = importlib.util.spec_from_file_location("mk10", os.path.join(HERE, "192_make_r10_case.py"))
    mk = importlib.util.module_from_spec(spec); spec.loader.exec_module(mk)
    src = os.path.join(NEW, "schism_2dv_r09")
    _, _, lon, lat, Hall = mk.read_hgrid(os.path.join(src, "hgrid.gr3"))
    dep_ic, T_ic, S_ic = mk.read_ts_ic(os.path.join(src, "ts.ic"))
    rho = mk.unesco_rho(T_ic, S_ic)
    zic = -dep_ic
    zmid = 0.5 * (zic[:-1] + zic[1:])
    N2m = -mk.G / mk.RHO0 * np.diff(rho) / np.diff(zic)
    o = np.argsort(zmid)
    zg, W, Wp, c1, iw2, c2 = mk.mode1(zmid[o], N2m[o], float(Hall[0]))
    dj = json.load(open(os.path.join(NEW, "schism_2dv_r10", "design.json")))
    return zg, Wp, float(c1), float(dj["A"])


def main():
    d = load("schism_2dv_r11")
    u, z, t, x, H = d["u"], d["z"], d["t"], d["x_km"], d["H"]
    nx, nz = d["nx"], d["nz"]

    w = layer_w(z)
    ws = w.sum(-1)
    ubt = (u * w).sum(-1) / ws
    up = u - ubt[..., None]

    late = t >= LATE_T
    zm = z[late].mean(0)
    um = u[late].mean(0)
    upm = up[late].mean(0)
    fluc = up - upm

    Uup = m2_complex(up, t, late)
    amp_up = np.abs(Uup)
    ph_up = np.degrees(np.angle(Uup)) % 360

    rms_up = np.sqrt((up[late] ** 2 * w[late] / ws[late][..., None]).mean(axis=(1, 2)))
    i_star = int(np.where(late)[0][np.argmax(rms_up)])
    i_half = min(i_star + 12, len(t) - 1)  # 12 h ≈ M2 半周期
    j50 = int(np.argmin(np.abs(x - 50.0)))

    # 剖面统计
    a50 = amp_up[j50]
    p50 = ph_up[j50]
    z50 = zm[j50]
    ipk = int(np.argmax(a50))
    ph_ref = p50[-1]  # 表层相位
    # 与表层反相（相位差越过 90°）的深度：从表层往下找第一个 |Δph|=90° 的跨层并线性插值
    dph = (p50 - ph_ref + 180.0) % 360.0 - 180.0
    z_cross = float("nan")
    for k in range(nz - 1, 0, -1):
        if abs(dph[k]) < 90.0 and abs(dph[k - 1]) >= 90.0:
            f = (90.0 - abs(dph[k])) / (abs(dph[k - 1]) - abs(dph[k]))
            z_cross = float(z50[k] + f * (z50[k - 1] - z50[k]))
            break

    print("t* = %.3f d (rms_up max %.4f)" % (t[i_star], rms_up.max()))
    print("u snapshot range: %.3f .. %.3f" % (u[i_star].min(), u[i_star].max()))
    print("up snapshot range: %.3f .. %.3f" % (up[i_star].min(), up[i_star].max()))
    print("mean flow absmax: %.3f @ x=%.0f km, z=%.0f m" % (
        np.abs(um).max(), x[np.unravel_index(np.abs(um).argmax(), um.shape)[0]],
        zm[np.unravel_index(np.abs(um).argmax(), um.shape)]))
    print("M2 |U'| max = %.3f @ x=%.0f km, z=%.0f m" % (
        amp_up.max(), x[np.unravel_index(amp_up.argmax(), amp_up.shape)[0]],
        zm[np.unravel_index(amp_up.argmax(), amp_up.shape)]))
    print("x=50: |U'| peak %.3f @ z=%.0f m; surf %.3f; z-cross(>90deg from surf) %.0f m" % (
        a50[ipk], z50[ipk], a50[-1], z_cross))
    print("x=50: deep amp @z=%.0f: %.3f; phase surf %.0f vs deep %.0f" % (z50[0], a50[0], p50[-1], p50[0]))
    print("fluc range at x=50: %.3f .. %.3f" % (fluc[late, j50].min(), fluc[late, j50].max()))
    print("t_half = %.3f" % t[i_half])

    # 设计 mode-1 形函数
    zg, Wp, c1, A = design_phi()
    phi50 = np.interp(-z50, zg, Wp)
    des_amp = A * c1 * np.abs(phi50)
    print("design A*c1*max|phi| = %.3f ; obs at x=50 max %.3f" % (des_amp.max(), a50.max()))

    # ================= 图 6 · r11 速度场 =================
    fig, ax = plt.subplots(2, 3, figsize=(18, 11), layout="constrained")
    vm = 1.25

    def stamp(a, C, Z, title, cbl, vmin, vmax, cmap="RdBu_r", ymax=None):
        X2 = np.broadcast_to(x[:, None], (nx, nz))
        pc = a.pcolormesh(X2.T, Z, C, cmap=cmap, vmin=vmin, vmax=vmax, shading="nearest")
        fig.colorbar(pc, ax=a, pad=0.01).set_label(cbl, fontsize=8.5)
        a.fill_between(x, H, H.max() * 1.02, color="#d9d9d9", lw=0)
        a.plot(x, H, color="k", lw=0.8)
        a.set_ylim(ymax if ymax is not None else H.max() * 1.02, 0)
        a.set_xlim(0, x[-1])
        a.set_xlabel("x / km"); a.set_ylabel("深度 / m")
        a.set_title(title, fontsize=11)

    a = ax[0, 0]
    stamp(a, u[i_star].T, z[i_star].T,
          "(a) 瞬时总速度 u(x,z)，t=%.3f d（晚窗 rms(u′) 最大时刻）" % t[i_star], "u / (m/s)　+：向浅端", -vm, vm)
    a = ax[0, 1]
    stamp(a, u[i_star].T, z[i_star].T,
          "(b) 同 (a)，上层 0–500 m 放大（色标同 a）", "u / (m/s)　+：向浅端", -vm, vm, ymax=500)
    a = ax[0, 2]
    jmin = np.unravel_index(um.argmin(), um.shape)[0]
    stamp(a, um.T, zm.T,
          "(c) 时均流 $\\langle u\\rangle$ 上层 0–500 m（最 %.2f m/s @ x≈%.0f km）" % (um.min(), x[jmin]),
          "$\\langle u\\rangle$ / (m/s)　+：向浅端", -vm, vm, ymax=500)

    a = ax[1, 0]
    stamp(a, amp_up.T, zm.T, "(d) 斜压 M2 速度振幅 |U′|(x,z)（色标截到 0.25；深端边界层 0.90、脊 0.47）", "|U′| / (m/s)",
          0, 0.25, cmap="magma")

    a = ax[1, 1]
    sel = t >= 2.0
    vv = float(np.percentile(np.abs(fluc[sel, j50]), 99.5))
    pc = a.pcolormesh(t[sel], z50, fluc[sel, j50].T, cmap="RdBu_r", vmin=-vv, vmax=vv, shading="nearest")
    fig.colorbar(pc, ax=a, pad=0.01).set_label("u′ − $\\langle u'\\rangle$ / (m/s)", fontsize=8.5)
    a.fill_between(t[sel], H[j50], H.max() * 1.02, color="#d9d9d9", lw=0)
    a.set_ylim(500, 0)
    a.set_xlim(t[sel][0], t[sel][-1])
    a.axvline(t[i_star], color="k", ls="--", lw=0.8)
    a.set_xlabel("t / 天"); a.set_ylabel("深度 / m")
    a.set_title("(e) x≈%.0f km 深度–时间：u′−$\\langle u'\\rangle$（0–500 m 放大；M2 周期 12.42 h）" % x[j50], fontsize=11)

    a = ax[1, 2]
    a.plot(a50, z50, color="#1f4e79", lw=1.8, label="实测 |U′| M2")
    a.plot(des_amp, z50, color="k", ls="--", lw=1.3, label="设计 mode-1：A·c₁·|W′(z)|（A=%.1f m）" % A)
    a.axhline(z_cross, color="#999", ls=":", lw=0.8)
    a.annotate("与表层反相（Δφ=90°）≈ %.0f m" % z_cross, xy=(0.02, z_cross),
               xytext=(0.03 * a50.max(), z_cross + 260), fontsize=8.5, color="#555")
    a.set_ylim(H.max() * 1.02, 0); a.set_xlim(0, max(a50.max(), des_amp.max()) * 1.15)
    a.set_xlabel("|U′| / (m/s)"); a.set_ylabel("深度 / m")
    a.legend(fontsize=8, loc="lower right")
    a.set_title("(f) x≈%.0f km 垂向剖面：实测 vs 设计 mode-1 形函数" % x[j50], fontsize=11)

    fig.suptitle("r11 速度场（+：沿断面指向浅端）：上排 瞬时 u / 上层放大 / 时均流；下排 M2 振幅 / x≈50 km 深度–时间 / 垂向剖面", fontsize=14)
    fig.savefig(os.path.join(RES, "schism_r11_速度_6_速度场.png"), dpi=160)
    plt.close(fig)
    print("已写图：schism_r11_速度_6_速度场.png")


if __name__ == "__main__":
    main()