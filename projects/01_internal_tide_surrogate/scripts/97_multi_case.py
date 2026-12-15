# -*- coding: utf-8 -*-
"""97_multi_case.py —— 多算例（任意个数）训练与跨算例验证。

相对 91 的变化：算例数不再是硬编码 2 个，输入通道的 one-hot 随算例数自动扩展。

用法示例：
  # 两个无耗散算例训练，验证带阻尼算例（跨振幅迁移）
  97_multi_case.py --tag mc_amp --train 0,1 --test 2 --epochs 80
  # 三个算例一起，时间序切分
  97_multi_case.py --tag mc_all --train 0,1,2 --test 0,1,2 --epochs 80
"""
import os, sys, argparse, json
import numpy as np
import torch
import torch.nn.functional as F

HERE = os.path.dirname(os.path.abspath(__file__)); PROJ = os.path.dirname(HERE)
sys.path.insert(0, os.path.join(PROJ, "src"))
from celt_resnn.models.fno import FNO2d, UNet2d, ColumnNet1d  # noqa: E402

DEFAULT_CASES = [("schism_2dv_r06gz", 12.4206), ("schism_2dv_r06gz_k1amp", 23.9345),
                 ("schism_2dv_r06gz_damp", 12.4206)]
NX, NZ, NXC, NZC = 251, 61, 63, 21
T_MIN, T_VAL = 4.0, 7.0


def load(cases):
    X, aux, meta, ZL, EL = [], [], [], [], []
    Hm, XL = {}, {}
    for ci, (case, period_h) in enumerate(cases):
        d = np.load(os.path.join(PROJ, "data", "ml", case + ".npz"))
        u, z, H, t = d["u"].astype("f4"), d["z"].astype("f4"), d["H"].astype("f4"), d["t"]
        Hm[case] = H
        XL[case] = float(d["x_km"][-1])
        dz = np.diff(np.concatenate([(-H)[None, :, None] * np.ones((u.shape[0], 1, 1)), z], axis=2), axis=2)
        ubc = u - ((u * dz).sum(2) / dz.sum(2))[:, :, None]
        for i in np.where(t >= T_MIN)[0]:
            X.append(ubc[i]); ZL.append(z[i]); EL.append(d["elev"][i])
            aux.append((ci, 2 * np.pi * (t[i] * 24.0 / period_h)))
            meta.append((case, t[i]))
    sig = ((np.arange(NZ) + 0.5) / NZ).astype("f4")
    return np.array(X, "f4"), np.array(aux), meta, sig, np.array(ZL, "f4"), np.array(EL, "f4"), Hm, XL


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", required=True)
    ap.add_argument("--model", default="unet", choices=["fno", "unet"])
    ap.add_argument("--train", default="0,1")
    ap.add_argument("--test", default="0,1")
    ap.add_argument("--epochs", type=int, default=80)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--device", default="auto")
    ap.add_argument("--norm", default="global", choices=["global", "case", "sample"])
    ap.add_argument("--cases", default="", help="case:period_h 逗号分隔，覆盖默认")
    ap.add_argument("--init", default="", help="从已有 state_dict 初始化（跨断面微调用）")
    ap.add_argument("--arch", default="unet", choices=["unet", "fno", "col"],
                    help="col=列式共享权重网络（只在垂向卷积，参数沿 x 共享）")
    ap.add_argument("--col_width", type=int, default=64, help="列式网络通道宽度")
    ap.add_argument("--seq", type=int, default=0, help="窗口长度 K 帧（>1 时按连续窗口取样，batch 按窗口计）")
    ap.add_argument("--mean_w", type=float, default=0.0, help="时均一致性项权重 λ（需 --seq>1）")
    ap.add_argument("--meanctx", action="store_true",
                    help="额外给一张该算例粗场的时均场（离线可得），把时均结构显式交给网络")
    ap.add_argument("--geo_ch", action="store_true",
                    help="额外给显式物理坐标通道：x/L_km 与 深度/H，检验跨断面可迁移性")
    ap.add_argument("--val_frac", type=float, default=0.0,
                    help="若>0，则按算例各自后 fraction 作为验证（替代固定 t>=7d）")
    ap.add_argument("--embargo", type=float, default=0.0,
                    help="训练/验证交界处的间隔天数，间隔内的帧不进训练（防相邻帧自相关泄漏）")
    ap.add_argument("--hot", default="case", choices=["case", "tidal", "none"],
                    help="身份通道：case=按算例编号 one-hot（历史口径，部署时无法给）；"
                         "tidal=只给潮族 M2/K1 的 one-hot（物理可得，推荐）；none=不给")
    ap.add_argument("--first_n", type=int, default=0,
                    help="每个算例只用最早的 N 帧训练（微调数据量扫描用）")
    ap.add_argument("--wloss", default="none", choices=["none", "dz"],
                    help="损失口径：none=逐格点等权（历史）；dz=按层厚体积加权（物理口径）")
    ap.add_argument("--static", action="store_true",
                    help="给网络加一张可学习的静态修正场（1×NX×NZ，零初始化）")
    ap.add_argument("--tctx_zeros", action="store_true",
                    help="对照：时间上下文通道填零（通道数与参数量不变，只去掉信息）")
    ap.add_argument("--tctx", type=int, default=0,
                    help="额外喂入过去 N 帧的粗场（相邻帧间隔即采样间隔），0=逐帧独立（历史口径）")
    ap.add_argument("--outdir", default="results",
                    help="权重/指标输出目录（相对仓库根），用于与历史口径并存")
    a = ap.parse_args()
    torch.manual_seed(a.seed); np.random.seed(a.seed)
    OUT = os.path.join(PROJ, a.outdir); os.makedirs(OUT, exist_ok=True)

    cases = DEFAULT_CASES if not a.cases else [(x.split(":")[0], float(x.split(":")[1]))
                                               for x in a.cases.split(",")]
    nc = len(cases)
    nhot = nc if a.hot == "case" else (2 if a.hot == "tidal" else 0)
    U, aux, meta, sig, Zs, Es, Hm, XL = load(cases)
    cidx = aux[:, 0].astype(int)
    t_all = np.array([m[1] for m in meta])
    if a.val_frac > 0:
        is_val = np.zeros(len(t_all), bool)
        for c in range(nc):
            mm = cidx == c
            tt = t_all[mm]
            cut = tt.min() + (1 - a.val_frac) * (tt.max() - tt.min())
            is_val[mm] = tt >= cut
        print("验证集比例 %.0f%%（按各算例时间后段切分）" % (100 * a.val_frac))
    else:
        is_val = t_all >= T_VAL
    tr_i, te_i = [int(x) for x in a.train.split(",")], [int(x) for x in a.test.split(",")]
    keep_tr = ~is_val
    if a.embargo > 0:
        for c in range(nc):
            mv = (cidx == c) & is_val
            if mv.sum() == 0:
                continue
            t_start = t_all[mv].min()
            keep_tr &= ~((cidx == c) & (t_all > t_start - a.embargo))
        print("embargo %.2f d：交界处 %.2f d 内的帧不进训练" % (a.embargo, a.embargo))
    idx_tr = np.where(keep_tr & np.isin(cidx, tr_i))[0]
    idx_va = np.where(is_val & np.isin(cidx, te_i))[0]
    if a.first_n > 0:
        sel = []
        for c in tr_i:
            ii = idx_tr[cidx[idx_tr] == c]
            ii = ii[np.argsort(t_all[ii])][:a.first_n]
            sel.append(ii)
        idx_tr = np.sort(np.concatenate(sel)) if sel else idx_tr
        print("每算例训练帧上限 %d" % a.first_n)

    scale = float(np.sqrt((U[idx_tr] ** 2).mean()))
    scales = np.array([float(np.sqrt((U[idx_tr][cidx[idx_tr] == c] ** 2).mean()))
                       for c in range(nc)], "f4")
    if a.norm == "case":
        print("逐算例归一化尺度:", np.round(scales, 4))
    HCH = [torch.from_numpy(Hm[m[0]] / 3823.0) for m in meta]
    print("身份通道 %s（%d 维）  → 输入 %d 通道（时间上下文 %d 帧）"
          % (a.hot, nhot, 5 + nhot + (2 if a.geo_ch else 0) + a.tctx + (1 if a.meanctx else 0), a.tctx))
    print("训练 %d 帧（算例 %s）  验证 %d 帧（算例 %s）  归一化 %.4f m/s"
          % (len(idx_tr), a.train, len(idx_va), a.test, scale))
    if len(idx_va) == 0 or len(idx_tr) == 0:
        print("空集，退出"); return

    # 每个算例的粗场时均场（离线场景可得；不是因果量，日志里已注明）
    CASE_MEAN = {}
    if a.meanctx:
        for ci_, (cname, _) in enumerate(cases):
            ids = [k for k in range(len(meta)) if int(aux[k][0]) == ci_]
            CASE_MEAN[ci_] = U[ids].mean(0).astype("f4")
            print("  时均场通道 %s：std %.4f" % (cname, CASE_MEAN[ci_].std()))

    def make(i):
        # 自归一化尺度：只用粗场就能算出来，部署时同样可得
        c0 = F.interpolate(torch.from_numpy(U[i])[None, None], size=(NXC, NZC), mode="bilinear",
                           align_corners=False, antialias=True)
        up0 = F.interpolate(c0, size=(NX, NZ), mode="bilinear", align_corners=False)[0, 0]
        smp = float(torch.sqrt((up0 ** 2).mean())) + 1e-8
        if a.norm == "case":
            div = scales[aux[i][0]]
        elif a.norm == "sample":
            div = smp
        else:
            div = scale
        f = U[i] / div
        c = F.interpolate(torch.from_numpy(f)[None, None], size=(NXC, NZC), mode="bilinear",
                          align_corners=False, antialias=True)
        up = F.interpolate(c, size=(NX, NZ), mode="bilinear", align_corners=False)[0, 0]
        ci, ph = aux[i]
        if a.hot == "case":
            hot = [torch.full((NX, NZ), 1.0 if ci == j else 0.0) for j in range(nc)]
        elif a.hot == "tidal":
            # 只保留物理上真实可得的身份：潮族（M2 周期 12.42 h / K1 23.93 h）
            is_k1 = 1.0 if cases[int(ci)][1] > 18.0 else 0.0
            hot = [torch.full((NX, NZ), 1.0 - is_k1), torch.full((NX, NZ), is_k1)]
        else:
            hot = []
        ch = [up, torch.from_numpy(sig)[None, :].expand(NX, NZ), HCH[i][:, None].expand(NX, NZ),
              torch.full((NX, NZ), float(np.cos(ph))), torch.full((NX, NZ), float(np.sin(ph)))] + hot
        for k in range(1, a.tctx + 1):
            j = i - k
            if (not a.tctx_zeros) and j >= 0 and int(cidx[j]) == int(ci):
                cj = F.interpolate(torch.from_numpy(U[j] / div)[None, None], size=(NXC, NZC),
                                   mode="bilinear", align_corners=False, antialias=True)
                ch.append(F.interpolate(cj, size=(NX, NZ), mode="bilinear", align_corners=False)[0, 0])
            else:
                ch.append(torch.zeros(NX, NZ))
        if a.meanctx:
            cm = torch.from_numpy(CASE_MEAN[int(ci)] / div)
            cm = F.interpolate(F.interpolate(cm[None, None], size=(NXC, NZC), mode="bilinear",
                                             align_corners=False, antialias=True),
                               size=(NX, NZ), mode="bilinear", align_corners=False)[0, 0]
            ch.append(cm)
        if a.geo_ch:
            cname = cases[int(ci)][0]
            xk = torch.from_numpy((np.arange(NX) * XL[cname] / (NX - 1) / 500.0).astype("f4"))
            df = torch.from_numpy(((Es[i][:, None] - Zs[i]) / Hm[cname][:, None]).astype("f4"))
            ch += [xk[:, None].expand(NX, NZ), df]
        return torch.stack(ch), torch.from_numpy(f)[None], up[None], torch.tensor(smp)

    def stack(ids):
        s = [make(i) for i in ids]
        return (torch.stack([x[0] for x in s]), torch.stack([x[1] for x in s]),
                torch.stack([x[2] for x in s]), torch.stack([x[3] for x in s]))

    # 连续窗口：训练段是各算例前段连续帧，K 帧窗口可直接切
    WIN = None
    if a.seq > 1:
        pos = {int(g): k for k, g in enumerate(idx_tr)}
        tr_set = set(int(g) for g in idx_tr)
        WIN = []
        for g in idx_tr:
            ids = [int(g) + k for k in range(a.seq)]
            if all(j in tr_set for j in ids) and len({int(cidx[j]) for j in ids}) == 1:
                WIN.append([pos[j] for j in ids])
        a.n_win_ep = max(1, len(idx_tr) // a.seq)
        print("窗口取样：可选 %d 个起点，长 %d 帧（%.1f h），每轮随机抽 %d 个；时均项权重 λ=%.2f"
              % (len(WIN), a.seq, a.seq * 1.2, a.n_win_ep, a.mean_w))
        if not WIN:
            print("没有可用窗口，退出"); return
    Xtr, Ytr, Btr, Str = stack(idx_tr)
    Xva, Yva, Bva, Sva = stack(idx_va)

    def case_w(idx):
        """每帧按层厚归一的权重 (n, NX, NZ)，Σ_z w = 1。"""
        out = np.empty((len(idx), NX, NZ), "f4")
        for k, i in enumerate(idx):
            c = int(cidx[i])
            Z = Zs[i]; Hx = Hm[cases[c][0]]
            dzm = np.maximum(np.diff(np.concatenate([-Hx[:, None], Z], axis=1), axis=1), 0)
            out[k] = (dzm / (dzm.sum(1, keepdims=True) + 1e-30)).astype("f4")
        return out

    if a.wloss == "dz":
        Wt = torch.from_numpy(case_w(idx_tr))
        Wv = torch.from_numpy(case_w(idx_va))
        print("损失口径：体积加权（按层厚 dz 归一）")
    else:
        Wt = Wv = None
    dev = ("mps" if torch.backends.mps.is_available() else "cpu") if a.device == "auto" else a.device
    Xtr, Ytr, Btr, Xva, Yva, Bva = [t.to(dev) for t in (Xtr, Ytr, Btr, Xva, Yva, Bva)]
    Sva = Sva.to(dev)
    if Wt is not None:
        Wt, Wv = Wt.to(dev), Wv.to(dev)
    print("设备", dev)

    nin = 5 + nhot + (2 if a.geo_ch else 0) + a.tctx + (1 if a.meanctx else 0)
    if a.arch == "col":
        net = ColumnNet1d(nin, 1, width=a.col_width).to(dev)
    elif a.arch == "fno" or a.model == "fno":
        net = FNO2d(nin, 1, width=32, modes1=24, modes2=12, n_layers=4).to(dev)
    else:
        net = UNet2d(nin, 1, base=24).to(dev)
    print("结构 %s  参数量 %.1f k  输入 %d 通道%s" % (
        a.arch, sum(p.numel() for p in net.parameters()) / 1e3, nin, "（含时均场）" if a.meanctx else ""))
    if a.init:
        sd = torch.load(a.init, map_location="cpu")
        net.load_state_dict(sd)
        print("从 %s 初始化" % os.path.basename(a.init))
    if a.static:
        # 零初始化 → 起点与基线完全等价；只有静态偏置这一项自由度
        net.static = torch.nn.Parameter(torch.zeros(1, 1, NX, NZ, device=dev))
        _fwd = net.forward

        def _fwd_static(x, _f=_fwd, _m=net):
            return _f(x) + _m.static

        net.forward = _fwd_static
        print("静态修正场：1×%d×%d（零初始化，%.1f k 参数）" % (NX, NZ, NX * NZ / 1000))
    print("参数量 %.2f M" % (sum(p.numel() for p in net.parameters()) / 1e6))
    opt = torch.optim.AdamW(net.parameters(), lr=a.lr, weight_decay=1e-4)
    sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, a.epochs)
    n = len(Xtr); hist = []
    for ep in range(a.epochs):
        net.train(); tot = 0
        if WIN is not None:
            pick = np.random.choice(len(WIN), size=min(len(WIN), a.n_win_ep), replace=False)
            perm = np.random.permutation(len(pick)); pick = pick[perm]
            n_ep = len(pick)
        else:
            perm = np.random.permutation(n); n_ep = n
        for k in range(0, n_ep, a.batch):
            b = pick[k:k + a.batch] if WIN is not None else perm[k:k + a.batch]
            if WIN is not None:
                ids = np.array([WIN[j] for j in b])            # (Bw,K)
                xb = Xtr[ids.reshape(-1)].reshape(len(b), a.seq, *Xtr.shape[1:])
                yb = Ytr[ids.reshape(-1)].reshape(len(b), a.seq, *Ytr.shape[1:])
                bb = Btr[ids.reshape(-1)].reshape(len(b), a.seq, *Btr.shape[1:])
                pred = bb + net(xb.reshape(-1, *Xtr.shape[1:])).reshape(len(b), a.seq, 1, NX, NZ)
                gy = torch.gradient(yb, dim=-1)[0]
                gp = torch.gradient(pred, dim=-1)[0]
                loss = F.mse_loss(pred, yb) + 0.3 * F.mse_loss(gp, gy)
                if a.mean_w > 0:
                    pm, ym = pred.mean(1), yb.mean(1)
                    loss = loss + a.mean_w * (pm - ym).pow(2).mean() / (ym.pow(2).mean() + 1e-12)
            else:
                pred = Btr[b] + net(Xtr[b])
                gy = torch.gradient(Ytr[b], dim=-1)[0]
                gp = torch.gradient(pred, dim=-1)[0]
                if Wt is None:
                    loss = F.mse_loss(pred, Ytr[b]) + 0.3 * F.mse_loss(gp, gy)
                else:
                    w = Wt[b].unsqueeze(1); den = w.sum()
                    loss = (w * (pred - Ytr[b]) ** 2).sum() / den
                    loss = loss + 0.3 * (w * (gp - gy) ** 2).sum() / den
            opt.zero_grad(); loss.backward(); opt.step()
            tot += loss.item() * len(b)
        tot /= max(n_ep, 1)
        sch.step()
        with torch.no_grad():
            pv = Bva + net(Xva)
            vl = F.mse_loss(pv, Yva).item()
            if Wv is None:
                vw = vl
            else:
                vw = float((F.mse_loss(pv, Yva, reduction="none") * Wv.unsqueeze(1)).sum()
                           / (Wv.sum() * pv.shape[1]))
        hist.append((ep, tot / n, vl, vw))
    if dev == "mps":
        torch.mps.synchronize()

    torch.save({k: v.cpu() for k, v in net.state_dict().items()},
               os.path.join(OUT, "model_%s.pt" % a.tag))
    net.eval()
    with torch.no_grad():
        vp = Bva + net(Xva)
    if a.norm == "global":
        scv = torch.ones(len(idx_va))
    elif a.norm == "sample":
        scv = Sva
    else:
        scv = torch.from_numpy(scales[cidx[idx_va]]).float()
    sc = scv.to(dev).view(-1, 1, 1, 1)
    pred, tru, base = vp * sc, Yva * sc, Bva * sc
    res = {"train_cases": tr_i, "test_cases": te_i, "n_train": len(idx_tr), "n_val": len(idx_va),
           "scale": scale, "params": sum(p.numel() for p in net.parameters()),
           "seq": a.seq, "mean_w": a.mean_w, "n_win": (len(WIN) if WIN is not None else 0)}
    res["relL2"] = float(torch.norm(pred - tru) / torch.norm(tru))
    res["relL2_base"] = float(torch.norm(base - tru) / torch.norm(tru))
    res["rmse"] = float(torch.sqrt(((pred - tru) ** 2).mean()))
    res["rmse_base"] = float(torch.sqrt(((base - tru) ** 2).mean()))
    res["rmse_nb"] = float(torch.sqrt(((pred[..., :6] - tru[..., :6]) ** 2).mean()))
    res["rmse_nb_base"] = float(torch.sqrt(((base[..., :6] - tru[..., :6]) ** 2).mean()))
    res["per_case"] = {}
    for c in te_i:
        m = cidx[idx_va] == c
        if m.sum() == 0:
            continue
        pm, tm, bm = pred[m], tru[m], base[m]
        res["per_case"][cases[c][0]] = {
            "n": int(m.sum()),
            "relL2": float(torch.norm(pm - tm) / torch.norm(tm)),
            "relL2_base": float(torch.norm(bm - tm) / torch.norm(tm))}
        print("    %-26s n=%3d  相对L2 %.2f%%（基线 %.2f%%）"
              % (cases[c][0], m.sum(), 100 * res["per_case"][cases[c][0]]["relL2"],
                 100 * res["per_case"][cases[c][0]]["relL2_base"]))
    print("[%s] 相对L2 %.2f%%（基线 %.2f%%）  RMSE %.4f（基线 %.4f）  近底 %.4f（基线 %.4f）"
          % (a.tag, 100 * res["relL2"], 100 * res["relL2_base"], res["rmse"], res["rmse_base"],
             res["rmse_nb"], res["rmse_nb_base"]))
    json.dump(res, open(os.path.join(OUT, "metrics_%s.json" % a.tag), "w"), indent=1)

    np.savez(os.path.join(OUT, "pred_%s.npz" % a.tag),
             pred=pred.cpu().numpy().astype("f4"), truth=tru.cpu().numpy().astype("f4"),
             base=base.cpu().numpy().astype("f4"), hist=np.array(hist),
             t_val=t_all[idx_va], z_val=Zs[idx_va], elev_val=Es[idx_va],
             case_val=np.array([m[0] for m in meta], dtype="U24")[idx_va])


if __name__ == "__main__":
    main()
