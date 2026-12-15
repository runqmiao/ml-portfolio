# -*- coding: utf-8 -*-
"""P2 闭环自洽检验：把预测当状态继续推进，看它会不会自己走歪。

三件事：
 1) 固定点：u_{k+1} = net(coarsen(u_k))，从真值粗场出发迭代 6 次，误差与步长是否收敛
 2) 闭环滚动：第 0 帧喂真值，之后只喂自己的预测（不再看观测），误差随预报时长怎么长
 3) 时间自洽：M2 相位推进速率、振幅包络漂移（物理上最该守恒的东西）

输出 results/closed_loop.json + closed_loop.png/.pdf
"""
import os, json, sys
import numpy as np
import torch
import torch.nn.functional as F
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.signal import hilbert

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import importlib.util
spec = importlib.util.spec_from_file_location("m120", os.path.join(os.path.dirname(os.path.abspath(__file__)), "120_band_metrics.py"))
m120 = importlib.util.module_from_spec(spec); spec.loader.exec_module(m120)
_spec97 = importlib.util.spec_from_file_location("m97", os.path.join(os.path.dirname(os.path.abspath(__file__)), "97_multi_case.py"))
m97 = importlib.util.module_from_spec(_spec97); _spec97.loader.exec_module(m97)
UNet2d = m97.UNet2d

from matplotlib import rcParams
rcParams["font.sans-serif"] = ["PingFang HK", "Hiragino Sans GB", "Arial Unicode MS", "DejaVu Sans"]
rcParams["axes.unicode_minus"] = False

NX, NZ = m120.NX, m120.NZ
DEV = "mps" if torch.backends.mps.is_available() else "cpu"
R = "results"
CASES = [("schism_2dv_nw8", 12.4206, 3), ("schism_2dv_r05", 12.4206, 4), ("schism_2dv_jmnw3", 12.4206, 5),
         ("schism_2dv_r01", 12.4206, 7), ("schism_2dv_r08", 12.4206, 8), ("schism_2dv_l13", 12.4206, 9)]


def wrel2(p, t, dz):
    w = dz / (dz.sum(axis=2, keepdims=True) + 1e-30)
    return float(np.sqrt((w * (p - t) ** 2).sum() / ((w * t ** 2).sum() + 1e-30)))


def load_net(dirname, ci):
    net = UNet2d(7, 1, base=24).to(DEV)
    sd = torch.load(os.path.join(dirname, "model_loo_t_%d.pt" % ci), map_location="cpu")
    net.load_state_dict(sd); net.eval()
    return net


def step(net, u_fine, H, ph, is_k1):
    """输入一个细网格场（会被内部粗化+归一化），返回模型输出的细场。"""
    with torch.no_grad():
        x, smp, up = m120.make_input(u_fine, H, ph, is_k1)
        pred = up + net(x[None].to(DEV))[0, 0].cpu()
    return pred.numpy() * smp


def dz_of(z):
    """(nt,nx,nz) 层厚：层中心差分，顶=0、底=-H。"""
    H = -z[:, :, -1]                                     # (nt,nx)
    ze = np.concatenate([np.zeros_like(z[:, :, :1]), z], axis=2)
    d = np.diff(ze, axis=2)
    return np.maximum(d, 1e-6)


def m2_phase_amp(series, dt_h, period_h):
    """复解调：取 M2 频带，返回 (相位, 振幅)。series: (nt, nx) 表层或某层。"""
    nt = series.shape[0]
    fr = np.fft.rfftfreq(nt, d=dt_h)
    f0 = 1.0 / period_h
    w = np.zeros_like(fr)
    band = (fr > f0 * 0.6) & (fr < f0 * 1.4)
    w[band] = 1.0
    ww = w.reshape((-1,) + (1,) * (np.ndim(series) - 1))
    z = np.fft.irfft(np.fft.rfft(series, axis=0) * ww, n=nt, axis=0)
    h = hilbert(z, axis=0)
    return np.angle(h), np.abs(h)


def main():
    out = {}
    fig_data = {}
    for case, ph_h, ci in CASES:
        mp = os.path.join(R, "models_base", "model_loo_t_%d.pt" % ci)
        if not os.path.exists(mp):
            print("跳过", case, "缺权重"); continue
        net = load_net(os.path.join(R, "models_base"), ci)
        ubc, z, H, t, elev, x_km = m120.load_case(case)
        sel = np.where(t >= m120.T_MIN)[0]
        is_k1 = ph_h > 18.0
        dz = dz_of(z[sel]); truth = ubc[sel]
        ph = 2 * np.pi * (t[sel] * 24.0 / ph_h)
        nt = len(sel)

        # 1) 开环：每帧喂真值粗场
        open_pred = np.stack([step(net, truth[i], H, ph[i], is_k1) for i in range(nt)])
        # 2) 闭环：第 0 帧真值，之后喂自己的上一帧预测
        clo = np.empty_like(open_pred)
        clo[0] = open_pred[0]
        for i in range(1, nt):
            clo[i] = step(net, clo[i - 1], H, ph[i], is_k1)
        # 3) 持续性基线：把上一帧真值当预测
        per = np.empty_like(truth); per[0] = truth[0]; per[1:] = truth[:-1]

        # 固定点：在中间帧迭代
        mid = nt // 2
        u = truth[mid].copy(); fx = [wrel2(u, truth[mid], dz[mid:mid + 1])]; fstep = []
        for k in range(6):
            u2 = step(net, u, H, ph[mid], is_k1)
            fstep.append(float(np.linalg.norm(u2 - u) / (np.linalg.norm(u) + 1e-30)))
            u = u2
            fx.append(wrel2(u, truth[mid], dz[mid:mid + 1]))

        e_open = np.array([wrel2(open_pred[i], truth[i], dz[i:i + 1]) for i in range(nt)])
        e_clo = np.array([wrel2(clo[i], truth[i], dz[i:i + 1]) for i in range(nt)])
        e_per = np.array([wrel2(per[i], truth[i], dz[i:i + 1]) for i in range(nt)])

        # 相位：只报"有没有漂"，不再沿 x 平均（多 x 的 unwrap 会绕圈造成假斜率）
        dt_h = float(np.median(np.diff(t[sel])) * 24.0)
        band = [i for i in range(NX) if 30 <= x_km[i] <= 180]
        php, _ = m2_phase_amp(open_pred[:, band, 0], dt_h, ph_h)
        pht, _ = m2_phase_amp(truth[:, band, 0], dt_h, ph_h)
        dphi = np.degrees(np.angle(np.exp(1j * (php - pht))))       # (nt, len(band))
        tt = t[sel] * 24.0

        # 单步放大：把自己第 0 帧的误差喂回去，看第 1 帧误差变成几倍（无随机、无假设）
        amp_factor = float(e_clo[1] / (e_open[1] + 1e-12))

        out[case] = {"e_open": e_open.tolist(), "e_clo": e_clo.tolist(), "e_per": e_per.tolist(),
                     "fixed": fx, "fstep": fstep, "amp_factor": amp_factor,
                     "dphi_first": dphi[:10].mean(0).tolist(), "dphi_last": dphi[-10:].mean(0).tolist(),
                     "amp_ratio_end": float(np.linalg.norm(clo[-1]) / np.linalg.norm(truth[-1])),
                     "nt": nt, "dt_h": dt_h}
        fig_data[case] = dict(t=tt, e_open=e_open, e_clo=e_clo, e_per=e_per,
                              ratio=np.linalg.norm(clo.reshape(nt, -1), axis=1) / np.linalg.norm(truth.reshape(nt, -1), axis=1))
        print("%-14s 开环 %.2f%% 闭环首帧 %.2f%% 末帧 %.2f%% | 单步放大 %.2f× | 固定点 %.2f→%.2f | 相位差 首%+.1f° 末%+.1f°" % (
            case.replace("schism_2dv_", ""), 100 * e_open.mean(), 100 * e_clo[1], 100 * e_clo[-1], amp_factor,
            100 * fx[0], 100 * fx[-1], np.median(dphi[:10]), np.median(dphi[-10:])))

    json.dump(out, open(os.path.join(R, "closed_loop.json"), "w"), indent=1)
    print("已保存 results/closed_loop.json")

    # ---------------- 图
    fig, ax = plt.subplots(2, 2, figsize=(13.5, 10))
    keys = [c for c, _, _ in CASES if c in fig_data]
    # (a) 误差随预报时长
    tt0 = fig_data[keys[0]]["t"] / 24.0
    for k in keys:
        ax[0, 0].plot(tt0, 100 * fig_data[k]["e_clo"], lw=1.1, alpha=.75)
    m_open = np.mean([fig_data[k]["e_open"] for k in keys], axis=0)
    m_clo = np.mean([fig_data[k]["e_clo"] for k in keys], axis=0)
    m_per = np.mean([fig_data[k]["e_per"] for k in keys], axis=0)
    ax[0, 0].plot(tt0, 100 * m_open, "k--", lw=2, label="开环（喂真值粗场）")
    ax[0, 0].plot(tt0, 100 * m_clo, "r-", lw=2.4, label="闭环（喂自己预测）")
    ax[0, 0].plot(tt0, 100 * m_per, ":", color="gray", lw=2, label="持续性基线")
    ax[0, 0].set_yscale("log")
    ax[0, 0].set_xlabel("预报时长 (d)"); ax[0, 0].set_ylabel("体积加权相对 L2 (%)，对数轴")
    ax[0, 0].set_title("（a）误差随预报时长（细线＝单断面，粗线＝均值）", fontsize=11)
    ax[0, 0].legend(fontsize=9); ax[0, 0].grid(alpha=.25)

    # (b) 固定点
    for k in keys:
        ax[0, 1].plot(range(7), [100 * v for v in out[k]["fixed"]], "o-", lw=1.2, ms=4)
    ax[0, 1].set_xlabel("迭代次数 k"); ax[0, 1].set_ylabel("与真值的相对 L2 (%)")
    ax[0, 1].set_title("（b）固定点迭代 u←net(coarsen(u))：收敛还是漂移", fontsize=11)
    ax[0, 1].grid(alpha=.25)

    # (c) 单步放大系数
    names = [k.replace("schism_2dv_", "") for k in keys]
    vals = [out[k]["amp_factor"] for k in keys]
    ax[1, 0].bar(range(len(keys)), vals, color="#c0392b", alpha=.85)
    ax[1, 0].axhline(1, ls="--", c="k", lw=1)
    ax[1, 0].axhline(np.median(vals), ls=":", c="#2c6fbb", lw=1.6, label="中位 %.2f×" % np.median(vals))
    ax[1, 0].set_xticks(range(len(keys))); ax[1, 0].set_xticklabels(names, rotation=20, fontsize=9)
    ax[1, 0].set_ylabel("闭环第 1 帧误差 / 开环误差")
    ax[1, 0].set_title("（c）单步放大：把自己的误差喂回去，误差变几倍", fontsize=11)
    ax[1, 0].legend(fontsize=9); ax[1, 0].grid(alpha=.25, axis="y")

    # (d) 闭环振幅比
    for k in keys:
        ax[1, 1].plot(tt0, fig_data[k]["ratio"], lw=1, alpha=.7)
    rm = np.mean([fig_data[k]["ratio"] for k in keys], axis=0)
    ax[1, 1].plot(tt0, rm, "r", lw=2.4, label="6 断面均值")
    ax[1, 1].axhline(1, ls="--", c="gray", lw=1)
    ax[1, 1].set_xlabel("预报时长 (d)"); ax[1, 1].set_ylabel("闭环 / 真值 全场范数")
    ax[1, 1].set_title("（d）闭环振幅：单步增益略大于 1，8 天就放大 2 倍", fontsize=11)
    ax[1, 1].legend(fontsize=9); ax[1, 1].grid(alpha=.25)

    fig.suptitle("P2 闭环自洽：预测当状态继续推进会怎样", fontsize=13.5)
    fig.tight_layout(rect=[0, 0, 1, .96])
    fig.savefig(os.path.join(R, "closed_loop.png"), dpi=170, bbox_inches="tight")
    fig.savefig(os.path.join(R, "closed_loop.pdf"), bbox_inches="tight")
    print("已保存 results/closed_loop.png / .pdf")


if __name__ == "__main__":
    main()
