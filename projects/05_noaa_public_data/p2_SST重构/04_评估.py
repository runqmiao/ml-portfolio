# -*- coding: utf-8 -*-
"""P2 第 4 步：评估 + 三联图。

三联图是这类工作的硬通货：真值 / 输入（带遮挡）/ 重建 / 误差。
指标只能说明"平均错多少"，三联图能说明"错在哪"—— 是沿岸锋面被抹平，
还是岛影区被填成了暖水。评审和面试官都先看图再看表。
"""
from __future__ import annotations

import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from src.config import DATA_PROC, FIG, SEED
from src.metrics import grad_error, masked_rmse
from src.models import UNet2d, pick_device
from src.sst_pipe import laplace_fill, load, make_input, nearest_fill, sample_mask, split_and_norm

from src.plotting import setup as setup_plot
setup_plot()

CASES = [("方块 10%", "patch", 0.10), ("方块 20%", "patch", 0.20),
         ("方块 30%", "patch", 0.30), ("条带 15%", "stripe", 0.15)]
LBL = {"base": "UNet", "noskip": "UNet 无 skip", "temporal": "UNet + 前一天",
       "improved": "UNet 双线性+梯度"}


def test_masks(n, h, w, case, seed=SEED):
    rng = np.random.default_rng(seed)
    return [sample_mask(case[1], h, w, case[2], rng) for _ in range(n)]


def load_model(tag, dev):
    f = DATA_PROC / f"p2_unet_{tag}.pt"
    if not f.exists():
        return None
    ck = torch.load(f, map_location=dev, weights_only=False)
    m = UNet2d(n_ch=ck["n_ch"], base=ck["base"], depth=3, skip=ck["skip"],
               up_mode=ck.get("up_mode", "conv_transpose"))
    m.load_state_dict(ck["sd"]); m.to(dev).eval()
    return m, ck


@torch.no_grad()
def predict(model, ck, d, idx, masks, dev):
    out = []
    for k, i in enumerate(idx):
        doy = i % 365
        x = make_input(d["z"][i], d["ocean"], masks[k], doy=doy)
        if ck["n_ch"] == 5:
            x = np.concatenate([x, d["z"][i - 1][None]], axis=0)
        out.append(x)
    X = torch.from_numpy(np.stack(out).astype("float32")).to(dev)
    y = [model(X[i:i + 16]).cpu().numpy()[:, 0] for i in range(0, len(X), 16)]
    return np.concatenate(y)


def main():
    d = split_and_norm(load())
    z, ocean, te = d["z"], d["ocean"], d["split"][2]
    h, w = ocean.shape
    idx = np.arange(te.start, te.stop)
    sd = d["sd"]
    dev = pick_device()

    models = {t: load_model(t, dev) for t in ("base", "improved", "noskip", "temporal")}
    models = {k: v for k, v in models.items() if v is not None}
    print("已加载：", list(models))

    rows, best_case = [], None
    for case in CASES:
        masks = test_masks(len(idx), h, w, case)
        # 基线
        for name in ("最近邻", "Laplace填充"):
            rm, ge, ma = [], [], []
            for k, i in enumerate(idx):
                f = z[i].copy(); m = masks[k] & ocean
                p = nearest_fill(f, m, ocean) if name == "最近邻" else laplace_fill(f, m, ocean)
                rm.append(masked_rmse(f, p, m)); ge.append(grad_error(f, p, m))
                ma.append(np.mean(np.abs((f - p)[m])))
            rows.append({"考卷": case[0], "方法": name, "RMSE": np.mean(rm) * sd,
                         "MAE": np.mean(ma) * sd, "梯度误差": np.mean(ge) * sd})
            print(f"  {case[0]:9s} {name:11s} RMSE={np.mean(rm)*sd:.3f}  MAE={np.mean(ma)*sd:.3f}")
        # 模型
        for tag, (model, ck) in models.items():
            pz = predict(model, ck, d, idx, masks, dev)
            rm, ge, ma = [], [], []
            for k, i in enumerate(idx):
                f = z[i]; m = masks[k] & ocean
                p = pz[k]
                rm.append(masked_rmse(f, p, m)); ge.append(grad_error(f, p, m))
                ma.append(np.mean(np.abs((f - p)[m])))
            rows.append({"考卷": case[0], "方法": LBL[tag], "RMSE": np.mean(rm) * sd,
                         "MAE": np.mean(ma) * sd, "梯度误差": np.mean(ge) * sd})
            print(f"  {case[0]:9s} {LBL[tag]:11s} RMSE={np.mean(rm)*sd:.3f}  MAE={np.mean(ma)*sd:.3f}")
            # 三联图优先用改进版（有就用），否则退回 base
            if tag == ("improved" if "improved" in models else "base") and case[0] == "方块 20%":
                best_case = (case, masks, pz)
        if best_case and "base" in models:
            pass

    df = pd.DataFrame(rows)
    df.to_csv(DATA_PROC / "p2_方法对比.csv", index=False)
    piv = df.pivot(index="考卷", columns="方法", values="RMSE").reindex([c[0] for c in CASES])
    print("\nRMSE (°C)")
    print(piv.round(3).to_string())

    # ---------- 三联图 ----------
    if best_case:
        case, masks, pz = best_case
        k = 0
        i = idx[k]
        m = masks[k] & ocean
        t = d["time"][i]
        truth = d["sst"][i]
        inp = np.where(ocean & ~m, truth, np.nan)
        # 模型是在"遮挡点才有损失"的口径下训的，未遮挡位置的输出不受约束（实测≈0，即标准化后的均值）。
        # 所以重建图不能直接画整场 p —— 那会把"洞外"也画成一片冷色，看着像模型全错。
        # 正确画法是：洞内填模型输出、洞外保留真值，得到"填补后的完整场"。
        rec = pz[k] * sd + d["mu"]
        filled = np.where(m, rec, truth)
        err = np.where(m, rec - truth, np.nan)
        vmin, vmax = np.nanpercentile(truth[ocean], [1, 99])
        fig, axes = plt.subplots(1, 4, figsize=(15, 4.2), dpi=170)
        for ax, (fld, ttl, cmap, kw) in zip(axes, [
                (truth, "真值", "RdYlBu_r", dict(vmin=vmin, vmax=vmax)),
                (inp, "输入（灰=被遮挡）", "RdYlBu_r", dict(vmin=vmin, vmax=vmax)),
                (filled, "UNet 填补后（灰=洞内为模型输出）", "RdYlBu_r", dict(vmin=vmin, vmax=vmax)),
                (err, "误差 (重建-真值)", "RdBu_r", dict(vmin=-1.2, vmax=1.2))]):
            im = ax.pcolormesh(d["lon"], d["lat"], np.where(ocean, fld, np.nan),
                               cmap=cmap, shading="auto", **kw)
            ax.set_aspect("equal"); ax.set_title(ttl, fontsize=10)
            ax.set_xticks([]); ax.set_yticks([])
            fig.colorbar(im, ax=ax, shrink=.8, pad=.02)
        fig.suptitle(f"南海海温场重构（{case[0]} 遮挡，{str(t)[:10]}，单位 °C）", fontsize=12)
        fig.tight_layout()
        fig.savefig(FIG / "p2_三联图.png", bbox_inches="tight")

    # ---------- 逐考卷柱状（RMSE + 梯度误差 两个口径）----------
    # 只画 RMSE 会掩盖一个事实：UNet 场值准，但重建场偏平滑、梯度误差反而比 Laplace 大。
    # 两个子图并排放，谁也藏不住。
    meths = ["最近邻", "Laplace填充"] + [LBL[t] for t in models]
    fig, axes = plt.subplots(1, 2, figsize=(12.4, 3.8), dpi=170)
    xs = np.arange(len(CASES)); wd = 0.8 / len(meths)
    for ax, col, ttl in [(axes[0], "RMSE", "场值误差 RMSE (°C)"),
                         (axes[1], "梯度误差", "梯度误差 (°C/格点)")]:
        for j, meth in enumerate(meths):
            v = [df[(df["考卷"] == c[0]) & (df["方法"] == meth)][col].values[0] for c in CASES]
            ax.bar(xs + (j - len(meths) / 2 + .5) * wd, v, wd, label=meth)
        ax.set_xticks(xs); ax.set_xticklabels([c[0] for c in CASES], fontsize=8)
        ax.set_ylabel(ttl, fontsize=9); ax.grid(axis="y", alpha=.25)
    axes[0].set_title("不同遮挡形态下的重构误差", fontsize=10)
    axes[1].set_title("梯度误差：场值准 ≠ 形状对", fontsize=10)
    axes[0].legend(fontsize=7)
    fig.tight_layout(); fig.savefig(FIG / "p2_误差对比.png")

    # ---------- 训练曲线 ----------
    fig, ax = plt.subplots(figsize=(5.6, 3.2), dpi=170)
    for tag in models:
        f = DATA_PROC / f"p2_训练曲线_{tag}.csv"
        if f.exists():
            hh = np.loadtxt(f, delimiter=",", skiprows=1)
            ax.plot(hh[:, 0] + 1, hh[:, 2], label=LBL[tag], lw=1.5)
    ax.set_xlabel("epoch"); ax.set_ylabel("验证 L1（标准化）"); ax.set_yscale("log")
    ax.grid(alpha=.25); ax.legend(fontsize=7); ax.set_title("UNet 验证损失")
    fig.tight_layout(); fig.savefig(FIG / "p2_训练曲线.png")
    print("图已输出到", FIG)


if __name__ == "__main__":
    main()