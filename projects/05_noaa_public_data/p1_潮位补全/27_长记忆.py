# -*- coding: utf-8 -*-
"""P1 第 27 步：更长的记忆有没有用？（3.20）

3.14 的消融留下一个未解的问题：模型对气象输入做"平移 5 天"只掉 1–2%，
说明它用的主要是**对时**信息；而 240 h 的窗口装不下 ENSO 尺度的慢变。
这一轮直接给上下文：**同一个考卷、同一个洞，只把上下文从 240 h 拉到 720 h**。

为什么必须"同一个洞"：
    05 号脚本的考卷是随机位置挖洞，换 L 就换了一批洞，MAE 差异里混进了"这批洞更好补"的
    运气成分。这里改成**绝对时间对齐的居中洞**：在测试段上等距取缺口，
    两个模型都补同一个位置、同一个长度，唯一变量是"两侧能看到多少小时"。

    L=240 补 168 h 洞时两侧各 36 h；L=720 时两侧各 276 h。

产出：p1_长记忆.csv、figures/p1_长记忆.png
"""
from __future__ import annotations

import importlib.util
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
from src.config import DATA_PROC, FIG, SEED, STATIONS
from src.models import TideLSTM, pick_device
from src.plotting import setup
from src.tide_pipe import attach_harmonic, build_arrays, load_all, make_x

CASES = [("随机 5%", "rand", 0.05), ("连续 24h", "block", 24),
         ("连续 72h", "block", 72), ("连续 168h", "block", 168)]
STEP = 480           # 相邻缺口锚点间隔（h），测试段约 13150 h -> 每站 26 个事件


def _m04():
    spec = importlib.util.spec_from_file_location("m04", ROOT / "p1_潮位补全" / "04_训练.py")
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def _m03():
    spec = importlib.util.spec_from_file_location("m03", ROOT / "p1_潮位补全" / "03_基线.py")
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def _flags(ck):
    """老检查点没有 use_* 字段（第一版 04 没存），只能按 mode 名反推，别默认 True。"""
    m = ck["mode"]
    return (ck.get("use_harm", m in ("multi", "single", "causal")),
            ck.get("use_sp", m in ("noharm_sp", "single_sp")),
            ck.get("use_basin", m in ("noharm_basin", "single_basin")))


def train_l720(epochs=40, L=720):
    ck_p = DATA_PROC / f"p1_lstm_noharm_L{L}.pt"
    if ck_p.exists():
        print(f"已有 {ck_p.name}，跳过训练")
        return
    import subprocess
    cmd = [sys.executable, str(ROOT / "p1_潮位补全" / "04_训练.py"),
           "--mode", "noharm", "--L", str(L), "--epochs", str(epochs)]
    print("开始训练：", " ".join(cmd))
    subprocess.run(cmd, cwd=ROOT, check=True)


def main():
    m04 = _m04()
    train_l720()

    d = load_all()
    d = attach_harmonic(d)
    b = build_arrays(d)
    sids, wl, obs = d["sids"], d["wl"], d["obs"]
    tr, va, te = d["split"]
    mu = np.nanmean(np.where(obs[tr], wl[tr], np.nan), axis=0)
    sd = np.nanstd(np.where(obs[tr], wl[tr], np.nan), axis=0)
    sd[sd < 1e-6] = 1.0
    dev = pick_device()

    models = {}
    for L, name in [(240, "p1_lstm_noharm.pt"), (720, "p1_lstm_noharm_L720.pt")]:
        ck = torch.load(DATA_PROC / name, map_location=dev, weights_only=False)
        m = TideLSTM(ck["n_ch"], hidden=ck["hidden"], layers=ck["layers"], bidir=True)
        m.load_state_dict(ck["sd"]); m.to(dev).eval()
        models[L] = (m, ck)
        print(f"  加载 {name}: L={ck.get('L')} 通道={ck['n_ch']}")

    # 锚点：绝对时间对齐，两个模型共用
    anchors, a = [], te.start + 400
    while a < te.stop - 400:
        anchors.append(a)
        a += STEP
    print(f"测试段锚点 {len(anchors)} 个")

    rows = []
    for si, sid in enumerate(sids):
        S = b["z"].shape[1]
        for cname, kind, param in CASES:
            for L, (model, ck) in models.items():
                others = [] if ck["mode"].startswith("single") else [s for s in range(S) if s != si]
                use_harm, use_sp, use_basin = _flags(ck)
                gap_len = int(param) if kind == "block" else 0
                errs = []
                for k, gs in enumerate(anchors):
                    i0 = gs - (L - gap_len) // 2 if kind == "block" else gs - L // 2
                    if i0 < 0 or i0 + L > len(wl):
                        continue
                    x = make_x(b, i0, i0 + L, si, others,
                               use_harm=use_harm, use_sp=use_sp, use_basin=use_basin)
                    assert x.shape[1] == ck["n_ch"], f"{ck['mode']}: {x.shape[1]} vs {ck['n_ch']}"
                    if kind == "block":
                        g = np.zeros(L, bool)
                        g[(L - gap_len) // 2:(L - gap_len) // 2 + gap_len] = True
                    else:
                        g = np.random.default_rng(SEED + 97 * si + k).random(L) < param
                    x[g, 0] = 0.0
                    x[g, 1] = 0.0
                    with torch.no_grad():
                        p = model(torch.from_numpy(x[None].astype("float32")).to(dev))
                        if ck.get("residual", use_harm):
                            p = p + torch.from_numpy(x[None, :, 2:3].astype("float32")).to(dev)
                    pred = p[0, :, 0].cpu().numpy() * sd[si] + mu[si]
                    truth = wl[i0:i0 + L, si]
                    ok = g & np.isfinite(truth)
                    errs.append(np.abs(pred[ok] - truth[ok]))
                e = np.concatenate(errs) if errs else np.array([np.nan])
                rows.append({"站": STATIONS[sid][0], "考卷": cname, "上下文h": L,
                             "MAE_cm": float(np.mean(e)) * 100, "n": int(len(e))})
        print(f"  {STATIONS[sid][0]} 完成", flush=True)

    df = pd.DataFrame(rows)
    df.to_csv(DATA_PROC / "p1_长记忆.csv", index=False, encoding="utf-8-sig")
    piv = df.groupby(["考卷", "上下文h"])["MAE_cm"].mean().unstack()
    piv = piv.reindex([c[0] for c in CASES])
    print("\n8 站平均 MAE (cm)")
    print(piv.round(2).to_string())
    print("\n相对变化：", ((piv[720] / piv[240] - 1) * 100).round(1).to_dict())

    setup()
    fig, axes = plt.subplots(1, 2, figsize=(12.6, 4.1), gridspec_kw={"width_ratios": [1, 1.05]})
    ax = axes[0]
    xs = np.arange(len(piv))
    ax.bar(xs - .19, piv[240], .38, color="#8d99ae", label="上下文 240 h（现状）")
    ax.bar(xs + .19, piv[720], .38, color="#2a9d8f", label="上下文 720 h（30 天）")
    for i, (a_, b_) in enumerate(zip(piv[240], piv[720])):
        ax.annotate(f"{(b_/a_-1)*100:+.1f}%", (i + .19, max(a_, b_) + .04), ha="center",
                    fontsize=7, color="#2a9d8f" if b_ < a_ else "#b56576")
    ax.set_xticks(xs); ax.set_xticklabels(piv.index, fontsize=8)
    ax.set_ylabel("MAE (cm)"); ax.grid(alpha=.22, axis="y"); ax.legend(fontsize=8)
    ax.set_title("同一批洞、只拉长上下文", fontsize=10)

    ax = axes[1]
    sub = df[df["考卷"] == "连续 168h"].pivot(index="站", columns="上下文h", values="MAE_cm")
    sub = sub.reindex([STATIONS[s][0] for s in sids])
    ax.barh(np.arange(len(sub)), (sub[720] / sub[240] - 1) * 100, color="#457b9d")
    ax.axvline(0, c="k", lw=.8)
    ax.set_yticks(np.arange(len(sub))); ax.set_yticklabels(sub.index, fontsize=7.5)
    ax.invert_yaxis(); ax.set_xlabel("168 h 考卷 MAE 变化 (%)")
    ax.grid(alpha=.22, axis="x")
    ax.set_title("逐站：拉长上下文谁受益", fontsize=10)
    fig.tight_layout()
    p = FIG / "p1_长记忆.png"; fig.savefig(p, dpi=170); plt.close(fig)
    print("已输出", p)


if __name__ == "__main__":
    main()