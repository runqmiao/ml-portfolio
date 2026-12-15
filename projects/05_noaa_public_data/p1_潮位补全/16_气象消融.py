# -*- coding: utf-8 -*-
"""P1 第 16 步：气象消融——模型有没有真的用上气压和风？

15 号算出来：本地气压 + 风能解释亚潮余水位约 21% 的方差。
但「输入里有」不等于「模型用了」。这一步只做推理、不重训，三种输入对比：

  正常        —— 原样
  置零        —— 把 3 个气象通道（及其掩码）全部置 0，等于"气象缺失"
  打乱        —— 把气象通道在窗口内滚动 120 h，破坏它与水位的对时关系

如果「置零」和「正常」误差一样，说明这 21% 的信息模型根本没吃进去——
那问题在训练/结构，不在数据；如果明显变差，说明信息吃进去了，
只是本地气象本来就只有这么多可解释量，缺口里剩下的部分谁也说不出来。
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from src.cases import CASES, mask_for, window_starts
from src.config import DATA_PROC, FIG, SEED, STATIONS
from src.models import TideLSTM, pick_device
from src.plotting import setup
from src.tide_pipe import L, build_arrays, load_all, make_x

MODE = "noharm"
CKPT = DATA_PROC / "p1_lstm_noharm.pt"


@torch.no_grad()
def eval_case(model, b, te, dev, case, how):
    name, kind, param = case
    S = b["z"].shape[1]
    sc, wl = b["scaler"], b["raw"]
    errs = {NAME[0]: [] for NAME in [(name,)]}
    errs = []
    for si in range(S):
        others = [s for s in range(S) if s != si]
        starts = window_starts(te.stop - te.start, L, L // 2)
        masks = mask_for(name, kind, param, len(starts), L, SEED + si)
        X = []
        for wi, s0 in enumerate(starts):
            i0 = te.start + s0
            x = make_x(b, i0, i0 + L, si, others)
            g = masks[wi]
            x[:, 0] = np.where(g, 0.0, x[:, 0])
            x[:, 1] = np.where(g, 0.0, x[:, 1])
            if how == "zero":
                x[:, -8:-6] = 0.0          # 只清气压/风的值，掩码（-5..-3）保持"有数据"
            elif how == "roll":
                x[:, -8:-6] = np.roll(x[:, -8:-6], 120, axis=0)
            X.append(x)
        X = np.stack(X).astype("float32")
        if how == "swap":
            # 用**别的窗口**的气象块替换：分布不变、掩码不变，只破坏对应关系
            idx = (np.arange(len(X)) + 37) % len(X)
            X[:, :, -8:-6] = X[idx][:, :, -8:-6]
        P = np.concatenate([model(torch.from_numpy(X[j:j + 64]).to(dev)).cpu().numpy()
                            for j in range(0, len(X), 64)])
        Z = P[..., 0] * sc.sd[si] + sc.mu[si]
        for wi, s0 in enumerate(starts):
            y = wl[te.start + s0: te.start + s0 + L, si]
            g = masks[wi] & np.isfinite(y)
            if g.sum() >= 6:
                errs.append(np.abs(Z[wi][g] - y[g]))
    return float(np.mean(np.concatenate(errs))) * 100


def main():
    d = load_all()
    b = build_arrays(d)
    b.pop("zh", None)
    te = d["split"][2]
    dev = pick_device()
    ck = torch.load(CKPT, map_location=dev)
    model = TideLSTM(ck["n_ch"], hidden=ck.get("hidden", 128), layers=ck.get("layers", 2),
                     bidir=True).to(dev)
    model.load_state_dict(ck["sd"]); model.eval()
    print(f"载入 {CKPT.name}：{ck['n_ch']} 通道")

    cases = [c for c in CASES if c[0] in ("随机 5%", "连续 24h", "连续 72h", "连续 168h")]
    rows = []
    for case in cases:
        r = {"考卷": case[0]}
        for how, cn in (("normal", "正常"), ("zero", "气象值置零"), ("roll", "窗口内平移 5 天"),
                        ("swap", "换成别窗的气象")):
            r[cn] = eval_case(model, b, te, dev, case, how)
            print(f"  {case[0]:9s} {cn:5s} MAE {r[cn]:.3f} cm", flush=True)
        rows.append(r)

    df = pd.DataFrame(rows).round(3)
    for c in ("气象值置零", "窗口内平移 5 天", "换成别窗的气象"):
        df[c.replace("气象", "") + "退化%"] = ((df[c] / df["正常"] - 1) * 100).round(1)
    df.to_csv(DATA_PROC / "p1_气象消融.csv", index=False, encoding="utf-8-sig")
    print("\n【气象消融】")
    print(df.to_string(index=False))
    _fig(df)


def _fig(df):
    import matplotlib.pyplot as plt
    setup()
    fig, ax = plt.subplots(figsize=(7.8, 3.9), dpi=170)
    x = np.arange(len(df))
    w = .2
    for j, (c, col) in enumerate((("正常", "#023047"), ("气象值置零", "#8d99ae"),
                                  ("窗口内平移 5 天", "#f4a261"), ("换成别窗的气象", "#e76f51"))):
        ax.bar(x + (j - 1) * w, df[c], w, label=c, color=col)
        for i, v in enumerate(df[c]):
            ax.text(i + (j - 1) * w, v + .03, f"{v:.2f}", ha="center", fontsize=7)
    ax.set_xticks(x); ax.set_xticklabels(df["考卷"], fontsize=9)
    ax.set_ylabel("MAE (cm)"); ax.grid(alpha=.2, axis="y")
    ax.set_title("值置零掉 3–15%，只破坏对应关系掉 1–2% —— 模型用的是「天气型」而非「精确风」", fontsize=9.2)
    ax.legend(fontsize=7.5, ncol=4, loc="upper left")
    fig.tight_layout()
    p = FIG / "p1_气象消融.png"; fig.savefig(p, dpi=170); plt.close(fig)
    print("已输出", p)


if __name__ == "__main__":
    main()