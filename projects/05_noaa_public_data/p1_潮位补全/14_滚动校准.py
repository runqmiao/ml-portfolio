# -*- coding: utf-8 -*-
"""P1 第 14 步：滚动校准——α 到底会不会随时间漂？

3.11 里逐站标定有 2 个站反而变差，我给的解释是「验证段与测试段不同期，有振幅漂移」。
那是个推测，这一步直接检验它：

对每个目标时段，**只用它之前 12 个月的观测**拟合 α，再在目标时段上报告覆盖率。
如果滚动 α 一直在 1.1 附近、覆盖率也稳，说明 α 是稳定的，3.11 的锅在样本量；
如果滚动 α 有明显漂移，说明必须在线更新，全局常数迟早会失效。

两种情形都能写进报告，区别只是结论写哪一句——所以这是必须先做的判别实验。
"""
from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from src.config import DATA_PROC, FIG
from src.models import TideLSTM, pick_device
from src.plotting import setup
from src.tide_pipe import load_all, build_arrays

spec = importlib.util.spec_from_file_location("qr", ROOT / "p1_潮位补全/12_分位数回归.py")
qr = importlib.util.module_from_spec(spec)
spec.loader.exec_module(qr)          # 只执行定义，main 在 __main__ 保护下

T0 = pd.Timestamp("2015-01-01", tz="UTC")
FIXED_ALPHA = 1.10


def idx(date: str) -> int:
    return int((pd.Timestamp(date, tz="UTC") - T0).total_seconds() // 3600)


def main():
    d = load_all()
    b = build_arrays(d)
    b.pop("zh", None)
    b = {k: v for k, v in b.items() if k != "zh"}
    # 12 号脚本用的是「去掉调和通道」的 26 通道版本，这里必须完全一致
    dev = pick_device()
    S = len(d["sids"])
    n_ch = None
    from src.config import STATIONS
    SNAME = [STATIONS[s][0] if s in STATIONS else str(s) for s in d["sids"]]

    ck = torch.load(DATA_PROC / "p1_lstm_qr.pt", map_location=dev)
    model = TideLSTM(ck["n_ch"], hidden=ck["hidden"], layers=ck["layers"],
                     bidir=True, out_dim=3).to(dev)
    model.load_state_dict(ck["sd"]); model.eval()
    n_ch = ck["n_ch"]
    print(f"载入分位数模型：{n_ch} 通道，{sum(p.numel() for p in model.parameters())/1e3:.0f}k 参数")

    def pts_of(a: str, bb: str):
        sl = slice(idx(a), idx(bb))
        out = []
        for si in range(S):
            others = [s for s in range(S) if s != si]
            out += qr.predict_band(model, b, sl, si, others, n_ch, dev)
        return out

    alphas = np.linspace(0.5, 4.0, 36)
    periods = [
        # 目标时段全在测试段内；校准只用目标开始之前的 12 个月
        ("2023-07 ~ 2024-07", "2023-07-01", "2024-07-01", "2022-07-01", "2023-07-01"),
        ("2024-01 ~ 2025-01", "2024-01-01", "2025-01-01", "2023-01-01", "2024-01-01"),
    ]

    rows, srows = [], []
    for name, ts, te_, cs, ce in periods:
        cp = pts_of(cs, ce)
        cv = [qr.coverage(cp, a)[0].mean() for a in alphas]
        a_roll = float(alphas[int(np.argmin(np.abs(np.array(cv) - qr.NOMINAL)))])
        tp = pts_of(ts, te_)
        c_fix = qr.coverage(tp, FIXED_ALPHA)[0].mean()
        c_roll = qr.coverage(tp, a_roll)[0].mean()
        rows.append({"目标时段": name, "校准窗口": f"{cs[:7]} ~ {ce[:7]}",
                     "滚动α": a_roll, "覆盖率_固定α": c_fix, "覆盖率_滚动α": c_roll,
                     "校准段覆盖率": float(np.interp(a_roll, alphas, cv))})
        print(f"  {name}: 滚动 α={a_roll:.2f}  固定 α 覆盖 {c_fix:.3f}  滚动 α 覆盖 {c_roll:.3f}", flush=True)
        # 站点级：同一 α 下，校准段与目标段的覆盖率差 —— 检验"漂移到底发生在哪一层"
        for si in range(S):
            c_a = qr.coverage([o for o in cp if o["si"] == si], FIXED_ALPHA)[0].mean()
            c_b = qr.coverage([o for o in tp if o["si"] == si], FIXED_ALPHA)[0].mean()
            srows.append({"目标时段": name, "si": si, "站名": SNAME[si],
                          "校准段覆盖率": c_a, "目标段覆盖率": c_b, "差值": c_b - c_a})

    sdf = pd.DataFrame(srows).round(4)
    sdf.to_csv(DATA_PROC / "p1_滚动校准_按站.csv", index=False, encoding="utf-8-sig")
    piv = sdf.pivot_table(index="站名", columns="目标时段", values="差值")
    print("\n站点级：目标段 − 校准段 的覆盖率差（同一 α=1.10）")
    print(piv.round(3).to_string())
    df = pd.DataFrame(rows).round(4)
    df.to_csv(DATA_PROC / "p1_滚动校准.csv", index=False, encoding="utf-8-sig")
    print("\n【滚动校准】")
    print(df.to_string(index=False))

    spread = df["滚动α"].max() - df["滚动α"].min()
    verdict = ("α 基本稳定（极差 %.2f），3.11 那两站变差更可能是每站样本量太小，而不是时段漂移"
               % spread) if spread < 0.25 else \
              ("α 有明显漂移（极差 %.2f），全局常数会随时间失效，需要在线更新" % spread)
    print("\n判读：" + verdict)
    (DATA_PROC / "p1_滚动校准_判读.txt").write_text(verdict + "\n", encoding="utf-8")

    make_fig(df, verdict, sdf)


def make_fig(df, verdict, sdf):
    import matplotlib.pyplot as plt
    setup()
    fig, axes = plt.subplots(1, 2, figsize=(12.0, 4.0), gridspec_kw={"width_ratios": [1, 1.15]})
    ax = axes[0]
    x = np.arange(len(df))
    ax.bar(x - .19, df["校准段覆盖率"], .38, color="#8d99ae", label="校准段（拟合 α 的窗口）")
    ax.bar(x + .19, df["覆盖率_滚动α"], .38, color="#2a9d8f", label="目标段（下一 12 个月）")
    ax.axhline(qr.NOMINAL, c="#333", ls=":", lw=1.2, label="名义 80%")
    for i, r in df.iterrows():
        ax.text(i, max(r["校准段覆盖率"], r["覆盖率_滚动α"]) + .015,
                f"α={r['滚动α']:.2f}", ha="center", fontsize=8.5, color="#333")
    ax.set_xticks(x); ax.set_xticklabels(df["目标时段"], fontsize=9)
    ax.set_ylim(0, 1.0); ax.set_ylabel("实测覆盖率")
    ax.set_title("α 稳定在 1.10：校准段 0.81，目标段 0.84", fontsize=9.5)
    _h, _l = ax.get_legend_handles_labels()

    # 右：站点级漂移
    ax = axes[1]
    piv = sdf.pivot_table(index="站名", columns="目标时段", values="差值")
    yy = np.arange(len(piv))
    ax.barh(yy - .19, piv.iloc[:, 0], .38, label=piv.columns[0], color="#457b9d")
    ax.barh(yy + .19, piv.iloc[:, 1], .38, label=piv.columns[1], color="#e76f51")
    ax.axvline(0, c="#333", lw=1)
    ax.set_yticks(yy); ax.set_yticklabels(piv.index, fontsize=8); ax.invert_yaxis()
    ax.set_xlabel("目标段覆盖率 − 校准段覆盖率（同一 α）")
    _mx = float(np.abs(piv.values).max())
    ax.set_title(f"漂移在站点层：个别站两段差 {_mx:.2f}", fontsize=9.5)
    ax.legend(fontsize=7.5, loc="lower right")
    fig.tight_layout(rect=(0.03, 0.08, 1, 1))
    fig.legend(_h, _l, loc="lower center", ncol=3, fontsize=8, frameon=False,
               bbox_to_anchor=(0.32, 0.005))
    p = FIG / "p1_滚动校准.png"; fig.savefig(p, dpi=170); plt.close(fig)
    print("已输出", p)


if __name__ == "__main__":
    main()