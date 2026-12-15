# -*- coding: utf-8 -*-
"""91_train_surrogate.py —— 粗分辨率内波场 → 细分辨率内波场（超分/代理模型）。

数据：data/ml/<case>.npz（由 90_export_dataset.py 生成）
预处理：去深度平均得到斜压分量 ubc；按时间切分（不随机 shuffle，避免相邻帧泄漏）
输入：4 倍水平 + 3 倍垂向降采样后再双线性上采样回的粗场，附水深/层位/潮相位/算例标签
输出：细网格 ubc（网络只预测残差，双线性上采样作基线）

用法：
  91_train_surrogate.py --model fno  --tag fno
  91_train_surrogate.py --model unet --tag unet
  91_train_surrogate.py --model bilinear --tag bilinear   # 只用插值基线
"""
import os, sys, argparse, json, time
import numpy as np
import torch
import torch.nn.functional as F

HERE = os.path.dirname(os.path.abspath(__file__)); PROJ = os.path.dirname(HERE)
sys.path.insert(0, os.path.join(PROJ, "src"))
from celt_resnn.models.fno import FNO2d, UNet2d  # noqa: E402

CASES = [("schism_2dv_r06gz", 12.4206), ("schism_2dv_r06gz_k1amp", 23.9345)]
T_MIN = 4.0      # 只取共振增长后段（前面是自振调整阶段）
T_VAL = 7.0      # 最后一天作验证，时间上不重叠
NX, NZ = 251, 61
NXC, NZC = 63, 21


def load(T_MIN=4.0):
    X, Y, aux, meta = [], [], [], []
    ZL, EL = [], []
    for ci, (case, period_h) in enumerate(CASES):
        d = np.load(os.path.join(PROJ, "data", "ml", case + ".npz"))
        u, z, H, t = d["u"].astype("f4"), d["z"].astype("f4"), d["H"].astype("f4"), d["t"]
        # 层厚（界面差分，底界面为 -H）
        dz = np.diff(np.concatenate([(-H)[None, :, None] * np.ones((u.shape[0], 1, 1)), z], axis=2), axis=2)
        ubt = (u * dz).sum(2) / dz.sum(2)
        ubc = u - ubt[:, :, None]
        sel = t >= T_MIN
        sig = ((np.arange(NZ) + 0.5) / NZ).astype("f4")                      # 层相对位置 0=底 1=表
        for i in np.where(sel)[0]:
            X.append(ubc[i]); Y.append(ubc[i]); ZL.append(z[i]); EL.append(d['elev'][i])
            ph = 2 * np.pi * (t[i] * 24.0 / period_h)
            aux.append((ci, ph))
            meta.append((case, t[i]))
    return (np.array(X, "f4"), np.array(Y, "f4"), np.array(aux), meta, sig,
            np.array(ZL, "f4"), np.array(EL, "f4"))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="fno", choices=["fno", "unet", "bilinear"])
    ap.add_argument("--tag", default=None)
    ap.add_argument("--epochs", type=int, default=80)
    ap.add_argument("--width", type=int, default=32)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--device", default="auto")
    ap.add_argument("--train_case", default="all", help="M2 / K1 / all")
    ap.add_argument("--test_case", default="all", help="M2 / K1 / all")
    ap.add_argument("--drop", default="", help="逗号分隔：phase,H,sigma,grad")
    ap.add_argument("--t_min", type=float, default=T_MIN,
                    help="训练起点（天）；配合 --embargo 平移窗口可做等数据量对照")
    ap.add_argument("--embargo", type=float, default=0.0,
                    help="训练/验证交界处留出的天数（间隔内帧不进训练，防相邻帧自相关泄漏）")
    a = ap.parse_args()
    torch.manual_seed(a.seed); np.random.seed(a.seed)
    tag = a.tag or a.model
    DROP = set(x.strip() for x in a.drop.split(",") if x.strip())

    Us, _, aux, meta, sig, Zs, Es = load(a.t_min)
    t_all = np.array([m[1] for m in meta])
    is_val = t_all >= T_VAL
    scale = float(np.sqrt((Us[~is_val & ~(t_all > T_VAL - a.embargo if a.embargo > 0 else False)] ** 2).mean()))
    print("样本 %d（训练 %d / 验证 %d），归一化尺度 %.4f m/s" % (len(Us), (~is_val).sum(), is_val.sum(), scale))

    # 每个样本的地形（按所属算例取）
    Hs = {c: np.load(os.path.join(PROJ, "data", "ml", c + ".npz"))["H"].astype("f4") / 3823.0 for c, _ in CASES}
    HCH = [torch.from_numpy(Hs[m[0]]) for m in meta]

    def make(i):
        f = Us[i] / scale                                        # (251,61)
        t4 = torch.from_numpy(f)[None, None]
        c = F.interpolate(t4, size=(NXC, NZC), mode="bilinear", align_corners=False, antialias=True)
        up = F.interpolate(c, size=(NX, NZ), mode="bilinear", align_corners=False)[0, 0]   # 基线
        ci, ph = aux[i]
        ph = 0.0 if 'phase' in DROP else ph
        ch = [up,
              (torch.zeros(NZ) if 'sigma' in DROP else torch.from_numpy(sig))[None, :].expand(NX, NZ),
              (torch.zeros(NX) if 'H' in DROP else HCH[i])[:, None].expand(NX, NZ),
              torch.full((NX, NZ), float(np.cos(ph))),
              torch.full((NX, NZ), float(np.sin(ph))),
              torch.full((NX, NZ), 1.0 if ci == 0 else 0.0),
              torch.full((NX, NZ), 1.0 if ci == 1 else 0.0)]
        return torch.stack(ch), torch.from_numpy(f)[None], up[None]

    H_norm = np.array([np.load(os.path.join(PROJ, "data", "ml", c + ".npz"))["H"] for c, _ in CASES])
    NZ_aux_H = [torch.from_numpy(H_norm[[c for c, _ in CASES].index(m[0])] / 3823.0).float() for m in meta]

    cidx = aux[:, 0].astype(int)
    def sel(name):
        if str(name).lower() == "all":
            return np.ones_like(cidx, bool)
        return cidx == (0 if str(name).upper().startswith("M2") else 1)
    keep_tr = ~is_val
    if a.embargo > 0:
        keep_tr = keep_tr & ~(t_all > T_VAL - a.embargo)
        print("embargo %.2f d：训练段截止 %.2f d（验证从 %.1f d 起）" % (a.embargo, T_VAL - a.embargo, T_VAL))
    tr_idx = np.where(keep_tr & sel(a.train_case))[0]
    va_idx = np.where(is_val & sel(a.test_case))[0]
    print("训练域 %s（%d 帧）  验证域 %s（%d 帧）" % (a.train_case, len(tr_idx), a.test_case, len(va_idx)))
    tr = [make(i) for i in tr_idx]
    va = [make(i) for i in va_idx]
    Xtr = torch.stack([s[0] for s in tr]); Ytr = torch.stack([s[1] for s in tr])
    Xva = torch.stack([s[0] for s in va]); Yva = torch.stack([s[1] for s in va])
    Btr = torch.stack([s[2] for s in tr]); Bva = torch.stack([s[2] for s in va])
    dev = ("mps" if torch.backends.mps.is_available() else "cpu") if a.device == "auto" else a.device
    Xtr, Ytr, Btr = Xtr.to(dev), Ytr.to(dev), Btr.to(dev)
    Xva, Yva, Bva = Xva.to(dev), Yva.to(dev), Bva.to(dev)
    print("设备", dev)

    # ---- 基线指标 ----
    def report(pred, tru, base, name):
        p, y, b = pred * scale, tru * scale, base * scale
        out = {}
        out["rmse"] = float(torch.sqrt(((p - y) ** 2).mean()))
        out["relL2"] = float(torch.norm(p - y) / torch.norm(y))
        out["rmse_base"] = float(torch.sqrt(((b - y) ** 2).mean()))
        out["relL2_base"] = float(torch.norm(b - y) / torch.norm(y))
        out["rmse_nb"] = float(torch.sqrt(((p[..., :6] - y[..., :6]) ** 2).mean()))
        out["rmse_nb_base"] = float(torch.sqrt(((b[..., :6] - y[..., :6]) ** 2).mean()))
        print("[%s] RMSE %.4f m/s（基线 %.4f，降 %.1f%%） 相对L2 %.1f%%（基线 %.1f%%） 近底6层 %.4f（基线 %.4f）"
              % (name, out["rmse"], out["rmse_base"], 100 * (1 - out["rmse"] / out["rmse_base"]),
                 out["relL2"] * 100, out["relL2_base"] * 100, out["rmse_nb"], out["rmse_nb_base"]))
        return out

    if a.model == "bilinear":
        res = {"val": report(Bva, Yva, Bva, "bilinear")}
        json.dump(res, open(os.path.join(PROJ, "results", "metrics_%s.json" % tag), "w"), indent=1)
        return

    net = FNO2d(7, 1, width=a.width, modes1=24, modes2=12, n_layers=4) if a.model == "fno" \
        else UNet2d(7, 1, base=24)
    net = net.to(dev)
    print("参数量 %.2f M" % (sum(p.numel() for p in net.parameters()) / 1e6))
    opt = torch.optim.AdamW(net.parameters(), lr=a.lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, a.epochs)
    hist = []
    n = len(Xtr)
    for ep in range(a.epochs):
        net.train(); idx = np.random.permutation(n); tot = 0
        for k in range(0, n, a.batch):
            b = idx[k:k + a.batch]
            x, y, base = Xtr[b], Ytr[b], Btr[b]
            pred = base + net(x)
            loss = F.mse_loss(pred, y)
            gy = torch.gradient(y, dim=3)[0]; gp = torch.gradient(pred, dim=3)[0]
            if 'grad' not in DROP:
                loss = loss + 0.3 * F.mse_loss(gp, gy)
            opt.zero_grad(); loss.backward(); opt.step()
            tot += loss.item() * len(b)
        sched.step()
        net.eval()
        with torch.no_grad():
            vp = Bva + net(Xva)
            vl = F.mse_loss(vp, Yva).item()
        hist.append((ep, tot / n, vl))
        if ep % 10 == 0 or ep == a.epochs - 1:
            print("ep %3d  train %.5f  val %.5f" % (ep, tot / n, vl))

    net.eval()
    with torch.no_grad():
        vp = Bva + net(Xva)
    if dev == "mps": torch.mps.synchronize()
    res = {"val": report(vp, Yva, Bva, "val"), "scale": scale, "params": sum(p.numel() for p in net.parameters())}
    torch.save(net.state_dict(), os.path.join(PROJ, "results", "model_%s.pt" % tag))
    np.savez(os.path.join(PROJ, "results", "pred_%s.npz" % tag),
             pred=(vp * scale).cpu().numpy().astype("f4"), truth=(Yva * scale).cpu().numpy().astype("f4"),
             base=(Bva * scale).cpu().numpy().astype("f4"),
             t_val=t_all[is_val], hist=np.array(hist),
             z_val=Zs[is_val], elev_val=Es[is_val],
             case_val=np.array([m[0] for m in meta], dtype='U24')[is_val])
    json.dump(res, open(os.path.join(PROJ, "results", "metrics_%s.json" % tag), "w"), indent=1)
    print(json.dumps(res["val"], indent=1))


if __name__ == "__main__":
    main()
