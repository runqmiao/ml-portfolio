# -*- coding: utf-8 -*-
"""P1 第 6 步：异常检测（遮点预测残差）。

核心思路：**把补全模型反过来当检测器**。
补全时是"挖掉一段，看模型能补多准"；检测时是"每次只遮住当前这 1 个点，
用前后 10 天上下文（含邻站、气压、风）预测它，预测值和观测差得离谱就是异常"。
不用另训 AE：模型已经会了潮汐形态 + 邻站相关 + 气象强迫，它预测不了的，
多半不是海面在动，而是传感器在动。

对照线：局部稳健 z（纯统计，不训练）——残差减 25h 中心中位数，除以 1.4826·MAD。

关于真实标签（重要，也是数据源的一个坑）：
CO-OPS 的 f 字段本可以作为真标签，但实测这 8 站 2015–2024 只出现 0/1/3 三种值，
**没有一个 2（离群）或 4（变化率异常）**；Pago_Bay 那 410 个"可疑点"全是 f=3（缺测），
本身没有观测值，不能当异常样本用。所以真实异常评估做不了，
这里改为：合成注入（幅度按各站自身标准差折算）+ 人工核查时间序列。
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from src.config import DATA_PROC, FIG, SEED, STATIONS
from src.models import TideLSTM, pick_device
from src.plotting import setup
from src.tide_pipe import L, attach_harmonic, build_arrays, load_all, make_x

torch.manual_seed(SEED)
np.random.seed(SEED)
CH = 256
N_CAL = 1500      # 定阈值用的训练段抽样点数
SEG = 1200        # 合成实验段长度（小时）


def score_series(model, bundle, si, others, ts, n_ch, dev):
    """逐点算"遮住该点后的预测残差"（归一化单位）。"""
    zs = bundle["z"]
    out = np.zeros(len(ts), dtype="float64")
    with torch.no_grad():
        for k in range(0, len(ts), CH):
            idx = ts[k:k + CH]
            xs = np.stack([make_x(bundle, t - L // 2, t - L // 2 + L, si, others) for t in idx])
            if xs.shape[2] != n_ch:
                xs = np.delete(xs, 2, axis=2)
            c = L // 2
            xs[:, c, 0] = 0.0
            xs[:, c, 1] = 0.0
            p = model(torch.from_numpy(xs.astype("float32")).to(dev)).cpu().numpy()[..., 0]
            out[k:k + len(idx)] = np.abs(zs[idx, si] - p[:, c])
    return out


def local_z(bundle, si, ts):
    r = bundle["z"][:, si] - bundle["zh"][:, si]
    hp = r - pd.Series(r).rolling(25, center=True, min_periods=6).median().to_numpy()
    sig = 1.4826 * np.nanmedian(np.abs(hp - np.nanmedian(hp)))
    return np.abs(hp[ts]) / max(sig, 1e-6)


def drift_score(y, zh, mu, sd):
    """30 天尺度漂移：日平均水位相对一年中位数的偏离。

    为什么必须单独一条：10 天窗口的遮点预测对"阶跃"天然无力 —— 阶跃一旦持续，
    上下文里全是被抬高后的值，模型会把它当成新的正常水位原样学下去（实测召回 0.02）。
    持续型故障只能靠"比自己更长的时间尺度"去发现，这条规则就是给它的。
    """
    zn = (y - mu) / sd
    r = zn - zh
    day = pd.Series(r).rolling(24, min_periods=12).mean()
    base = day.rolling(24 * 365, center=True, min_periods=24 * 60).median()
    base = base.fillna(day.expanding(min_periods=24).median())
    return np.abs((day - base).to_numpy())


def inject(y, sd, rng, kind):
    """在米制水位上注入故障，幅度按该站自身标准差折算。"""
    y = y.copy()
    lab = np.zeros(len(y), bool)
    n = len(y)
    if kind == "尖峰":
        for _ in range(int(rng.integers(3, 7))):
            i = int(rng.integers(60, n - 60))
            y[i] += rng.choice([-1, 1]) * rng.uniform(0.6, 1.2) * sd
            lab[i] = True
    elif kind == "阶跃":
        # 零点漂移是仪器级故障，量级本来就大（0.2 m 级）；0.5σ 的小台阶混在季节信号里，
        # 任何"比自己更长尺度"的规则都分不出来，那不是算法问题是可辨识性问题。
        i = int(rng.integers(n // 3, 2 * n // 3))
        y[i:] += rng.choice([-1, 1]) * rng.uniform(1.2, 2.0) * sd
        lab[i:] = True
    else:                                    # 卡值（传感器锁死）
        i = int(rng.integers(60, n - 60))
        w = int(rng.integers(8, 30))
        y[i:i + w] = y[i]
        lab[i:i + w] = True
    return y, lab


def prf(score, label, thr):
    hit = score > thr
    tp = int((hit & label).sum()); fp = int((hit & ~label).sum()); fn = int((~hit & label).sum())
    p = tp / max(tp + fp, 1); r = tp / max(tp + fn, 1)
    return p, r, 2 * p * r / max(p + r, 1e-9)


def main():
    d = attach_harmonic(load_all())
    sids, wl, obs, bad, flag = d["sids"], d["wl"], d["obs"], d["bad"], d["flag"]
    tr, va, te = d["split"]
    b = build_arrays(d)
    dev = pick_device()
    ck = torch.load(DATA_PROC / "p1_lstm_noharm.pt", map_location=dev, weights_only=False)
    model = TideLSTM(ck["n_ch"], hidden=ck["hidden"], layers=ck["layers"], bidir=True)
    model.load_state_dict(ck["sd"]); model.to(dev).eval()
    print(f"检测器 = 补全模型（{ck['n_ch']} 通道），设备 {dev}")

    comp = {int(v): int((flag[:, i] == v).sum()) for i in range(len(sids)) for v in np.unique(flag[:, i])}
    print("官方质控标记构成（全时段）：", {k: v for k, v in sorted(comp.items())})

    rows, pack = [], None
    for si, sid in enumerate(sids):
        name = STATIONS[sid][0]
        others = [s for s in range(len(sids)) if s != si]
        n = len(wl)
        t_all = np.arange(L // 2, n - L // 2)
        rng = np.random.default_rng(SEED + si)

        cal = np.sort(rng.choice(t_all[(t_all > tr.start + L) & (t_all < tr.stop - L)], N_CAL, replace=False))
        s_cal = score_series(model, b, si, others, cal, ck["n_ch"], dev)
        thr_m = float(np.percentile(s_cal, 99.5))
        thr_s = float(np.percentile(local_z(b, si, cal), 99.5))

        seg = np.sort(rng.choice(t_all[(t_all > te.start + L) & (t_all < te.stop - L)], 200))
        t0 = int(seg.min()); ts = np.arange(t0, t0 + SEG)
        sd = float(np.nanstd(wl[tr, si]))
        mu_i, sd_i = float(b["scaler"].mu[si]), float(b["scaler"].sd[si])
        # 漂移阈值的标定序列（干净数据）
        d_cal = drift_score(wl[:, si], b["zh"][:, si], mu_i, sd_i)
        thr_d = float(np.nanpercentile(d_cal[cal], 99.5))
        for kind in ("尖峰", "阶跃", "卡值"):
            y, lab = inject(wl[ts, si], sd, np.random.default_rng(SEED + si * 7 + len(kind)), kind)
            b2 = dict(b); b2["z"] = b["z"].copy()
            b2["z"][ts, si] = ((y - b["scaler"].mu[si]) / b["scaler"].sd[si]).astype("float32")
            s_m = score_series(model, b2, si, others, ts, ck["n_ch"], dev)
            s_s = local_z(b2, si, ts)
            pm, rm, fm = prf(s_m, lab, thr_m)
            ps, rs, fs = prf(s_s, lab, thr_s)
            # 多尺度合并：30 天漂移（在整条序列上算，注入段外保持原值）
            full = wl[:, si].copy(); full[ts] = y
            s_d = drift_score(full, b["zh"][:, si], mu_i, sd_i)[ts]
            hit = (s_m > thr_m) | (s_d > thr_d)
            pc, rc, fc = prf(hit.astype("float64"), lab, 0.5)
            rows.append({"站": name, "故障": kind, "标签点": int(lab.sum()),
                         "模型_P": pm, "模型_R": rm, "模型_F1": fm,
                         "统计_F1": fs, "漂移_F1": prf(s_d, lab, thr_d)[2],
                         "合并_F1": fc, "合并_P": pc, "合并_R": rc})
            if pack is None and kind == "尖峰":
                pack = (si, ts, y, lab, s_m, thr_m, wl[:, si])
        print(f"  {name} 完成（阈值 {thr_m:.2f} / 统计 {thr_s:.1f} / 漂移 {thr_d:.2f}）")

    df = pd.DataFrame(rows)
    df.to_csv(DATA_PROC / "p1_异常_合成.csv", index=False, encoding="utf-8-sig")
    print("\n【合成异常】8 站平均")
    cols = ["模型_P", "模型_R", "模型_F1", "统计_F1", "漂移_F1", "合并_F1"]
    print(df.groupby("故障")[cols].mean().round(3).to_string())
    print(f"\n总平均：模型 F1={df['模型_F1'].mean():.3f}  "
          f"统计 F1={df['统计_F1'].mean():.3f}  多尺度合并 F1={df['合并_F1'].mean():.3f}")
    make_fig(sids, pack)


def make_fig(sids, pack):
    import matplotlib.pyplot as plt
    si, ts, y, lab, s_m, thr, _ = pack
    setup()
    t = pd.Timestamp("2015-01-01") + pd.to_timedelta(ts, unit="h")
    fig, ax = plt.subplots(2, 1, figsize=(11, 6), sharex=True,
                           gridspec_kw={"height_ratios": [1.2, 1]})
    ax[0].plot(t, y, lw=0.7, color="#264653", label="观测（已注入故障）")
    hit = s_m > thr
    ax[0].scatter(t[hit & lab], y[hit & lab], s=26, c="#e76f51", zorder=3, label="检出·属实")
    ax[0].scatter(t[hit & ~lab], y[hit & ~lab], s=16, c="#f4a261", zorder=3, label="误报")
    ax[0].set_ylabel("水位 (m, MSL)"); ax[0].legend(fontsize=8, loc="upper right")
    ax[0].set_title(f"{STATIONS[sids[si]][0]}：遮点预测残差检测合成尖峰")
    ax[1].plot(t, s_m, lw=0.8, color="#2a9d8f", label="遮点预测残差")
    ax[1].axhline(thr, ls="--", lw=1, color="#e76f51", label=f"阈值 {thr:.2f}")
    ax[1].set_ylabel("归一化残差"); ax[1].set_xlabel("时间"); ax[1].legend(fontsize=8)
    fig.autofmt_xdate(); fig.tight_layout()
    p = FIG / "p1_异常检测.png"; fig.savefig(p, dpi=170); plt.close(fig)
    print("已输出", p)


if __name__ == "__main__":
    main()