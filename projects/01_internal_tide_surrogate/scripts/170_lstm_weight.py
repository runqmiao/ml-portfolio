# -*- coding: utf-8 -*-
"""170_lstm_weight.py —— 在多步训练上加三个改进开关，用来验证 9.11/9.12 诊断出的问题。

三个开关（可任意组合）
----------------------
1. `--xmin 30`   训练与评估都丢掉"距深端 < 30 km"的格点。
   理由：x<30 km 是深端开边界的强迫直接响应，物理上不该由模型去学（155 画图时一直屏蔽，
   但训练没屏蔽，等于让模型学伪迹）。盲测时这段本来就不可用。

2. `--weighted`  按格点能量加权损失，α 控制强度。
   理由：诊断发现中段（真值 M2 振幅 0.04–0.10）被预测成 0.24–0.34，放大 3–6 倍。
   加权后低能量点对损失贡献小，模型不必在"该安静的地方"硬凑结构。
   w = (E_p / mean(E))^α，E_p 是该位置真值 |u| 的时间均值，再限幅。

3. `--sched 0.5`  部分教师强制：多步训练的第 2..H 步，以概率 p 把上一步换成真值。
   p 随 epoch 从 0 线性升到设定值。本意是让模型见过"接近真值的状态"，
   缓解纯自回归在早期 epoch 就发散的问题。

与 165 的关系
-------------
165 保持原样（0.772 那组结果的复现入口）。本脚本是它的超集，
`--xmin 0 --weighted 关 --sched 0` 时必须复现 165 的数，否则就是引入了 bug。

用法：
  170_lstm_weight.py --test r09 --skel dmd --warm 30 --hstep 6 --epochs 30 --extra --xmin 30
  170_lstm_weight.py ... --weighted --alpha 0.5
"""
import os, sys, argparse
import numpy as np
import torch
import torch.nn as nn

HERE = os.path.dirname(os.path.abspath(__file__)); PROJ = os.path.dirname(HERE)
sys.path.insert(0, HERE)
import importlib.util
spec = importlib.util.spec_from_file_location("m147", os.path.join(HERE, "147_train_lstm.py"))
m147 = importlib.util.module_from_spec(spec); spec.loader.exec_module(m147)


def keep_positions(nx, nzs, x_km, xmin):
    ix = np.arange(nx) if xmin <= 0 else np.where(x_km >= xmin)[0]
    return np.array([i * nzs + j for i in ix for j in range(nzs)], dtype=np.int64), ix


def cut(Xs, Ys, Ss, warm, nx, nzs, kp):
    npos = nx * nzs
    nwin = Xs.shape[0] // npos
    X4 = Xs.reshape(nwin, npos, -1, 1)[warm:]
    Y4 = Ys.reshape(nwin, npos, -1)[warm:]
    S4 = Ss.reshape(nwin, npos, -1)[warm:]
    X4, Y4, S4 = X4[:, kp], Y4[:, kp], S4[:, kp]
    return (X4.reshape(-1, X4.shape[2], 1), Y4.reshape(-1, Y4.shape[2]),
            S4.reshape(-1, S4.shape[2]))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--train", nargs="+", default=["v1", "v3", "v4", "v5"])
    ap.add_argument("--test", default="r09")
    ap.add_argument("--skel", default="dmd", choices=["celt", "dmd"])
    ap.add_argument("--extra", action="store_true")
    ap.add_argument("--warm", type=int, default=30)
    ap.add_argument("--hstep", type=int, default=6)
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--k", type=int, default=8)
    ap.add_argument("--dz", type=int, default=4)
    ap.add_argument("--batch", type=int, default=4096)
    ap.add_argument("--xmin", type=float, default=0.0, help="丢掉距深端小于该值的格点 (km)")
    ap.add_argument("--weighted", action="store_true", help="按格点能量加权损失")
    ap.add_argument("--alpha", type=float, default=0.5, help="能量权重指数")
    ap.add_argument("--wmin", type=float, default=0.15, help="权重下限")
    ap.add_argument("--sched", type=float, default=0.0, help="部分教师强制概率上限")
    ap.add_argument("--tag", default="", help="输出文件后缀标记")
    args = ap.parse_args()
    dev = "mps" if torch.backends.mps.is_available() else "cpu"
    k, dz, hs = args.k, args.dz, args.hstep
    print("设备 %s  skel=%s warm=%d hstep=%d extra=%s xmin=%.0f weighted=%s sched=%.2f"
          % (dev, args.skel, args.warm, hs, args.extra, args.xmin, args.weighted, args.sched))

    Xtr, Str, Ytr = [], [], []
    for c in args.train:
        a, b, y, st = m147.load(c, k, dz, args.skel, hstep=hs, extra=args.extra)
        xk_c = np.load(os.path.join(PROJ, "data", "ml", "schism_2dv_%s.npz" % c))["x_km"]
        kp, _ = keep_positions(st["nx"], st["nzs"], xk_c, args.xmin)
        a, y, b = cut(a, y, b, args.warm, st["nx"], st["nzs"], kp)
        print("  %s 窗口 %d" % (c, a.shape[0]))
        Xtr.append(a); Str.append(b); Ytr.append(y)
    Xtr = np.concatenate(Xtr); Str = np.concatenate(Str); Ytr = np.concatenate(Ytr)
    nkp = len(kp)

    Xte, Ste, Yte, stt = m147.load(args.test, k, dz, args.skel, hstep=hs, extra=args.extra)
    xk_t = np.load(os.path.join(PROJ, "data", "ml", "schism_2dv_%s.npz" % args.test))["x_km"]
    kpt, ixt = keep_positions(stt["nx"], stt["nzs"], xk_t, args.xmin)
    Xte, Yte, Ste = cut(Xte, Yte, Ste, args.warm, stt["nx"], stt["nzs"], kpt)

    nf = stt.get("nf", 6)
    mu, sd = Str.mean(0), Str.std(0) + 1e-8
    Str = (Str - mu) / sd; Ste = (Ste - mu) / sd

    # ---- 能量权重（每个格点的真值时间均值）----
    Ws = None
    if args.weighted:
        pos_of = np.arange(len(Ytr)) % nkp
        e_sum = np.bincount(pos_of, weights=np.abs(Ytr).mean(1), minlength=nkp)
        cnt = np.bincount(pos_of, minlength=nkp)
        E = e_sum / np.maximum(cnt, 1)
        w = (E / E.mean()) ** args.alpha
        w = np.clip(w, args.wmin, 1.0 / args.wmin)
        Ws = w[pos_of]
        print("  权重：中位 %.3f  范围 %.3f–%.3f" % (np.median(Ws), Ws.min(), Ws.max()))
    else:
        print("  权重：不加权")

    net = m147.Net(k, nf=nf, hid=64).to(dev)
    opt = torch.optim.Adam(net.parameters(), lr=2e-3)
    Xt = torch.tensor(Xtr, dtype=torch.float32)
    St = torch.tensor(Str, dtype=torch.float32)
    Yt = torch.tensor(Ytr, dtype=torch.float32)
    Wt = torch.tensor(Ws, dtype=torch.float32) if Ws is not None else None
    n, bs = len(Xt), args.batch

    for ep in range(args.epochs):
        net.train(); perm = torch.randperm(n); tot = 0.0
        p_sched = args.sched * ep / max(1, args.epochs - 1)
        for i in range(0, n, bs):
            idx = perm[i:i + bs]
            opt.zero_grad()
            win = Xt[idx].to(dev)
            st_ = St[idx].to(dev)
            tgt = Yt[idx].to(dev)
            wb = Wt[idx].to(dev) if Wt is not None else None
            loss = 0.0
            for h in range(hs):
                y = net(win, st_)
                e2 = (y - tgt[:, h]) ** 2
                loss = loss + ((wb * e2).mean() if wb is not None else e2.mean())
                nxt = y[:, None, None]
                if p_sched > 0 and torch.rand(1).item() < p_sched:
                    nxt = tgt[:, h][:, None, None]
                win = torch.cat([win[:, 1:], nxt], 1)
            loss = loss / hs
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
            opt.step()
            tot += loss.item() * len(idx)
        if ep % 10 == 0 or ep == args.epochs - 1:
            print("  ep %4d  loss %.6f  p_sched %.2f" % (ep, tot / n, p_sched))
    net.eval()

    # ---- 自由运行 ----
    d = np.load(os.path.join(PROJ, "data", "ml", "schism_2dv_%s.npz" % args.test))
    u = np.abs(d["u"]).astype("f4")
    iz = np.arange(0, u.shape[2], dz)
    sc = stt["scale"]
    u = u[:, :, iz] / sc
    xk = d["x_km"]
    if args.xmin > 0:
        u = u[:, ixt, :]
    u = u[args.warm:]
    T, nx, nzs = u.shape
    npos = nx * nzs

    feat_all = Ste.reshape(-1, Ste.shape[1])[:len(kpt)]   # 每个保留格点的静态特征
    st_t = torch.tensor(feat_all, dtype=torch.float32).to(dev)

    @torch.no_grad()
    def free(kk, stt_):
        pred = np.zeros_like(u)
        pred[:kk] = u[:kk]
        win = u[:kk].reshape(kk, -1).T.copy()
        for t in range(kk, T):
            y = net(torch.tensor(win[:, :, None], dtype=torch.float32).to(dev), stt_).cpu().numpy()
            pred[t] = y.reshape(nx, nzs)
            win = np.concatenate([win[:, 1:], y[:, None]], 1)
        return pred

    fr = free(k, st_t)

    @torch.no_grad()
    def tf_all(Xt_, St_):
        out = []
        for i in range(0, len(Xt_), 20000):
            out.append(net(torch.tensor(Xt_[i:i + 20000], dtype=torch.float32).to(dev),
                           torch.tensor(St_[i:i + 20000], dtype=torch.float32).to(dev)).cpu().numpy())
        return np.concatenate(out)
    tfv = tf_all(Xte, Ste)
    nw_te = len(tfv) // npos
    tf_full = np.zeros_like(u); tf_full[:k] = u[:k]
    tf_full[k:k + nw_te] = tfv.reshape(nw_te, nx, nzs)

    def met(p, q):
        e = p - q
        rmse = np.sqrt((e ** 2).mean(axis=(1, 2)))
        rel = rmse / (np.sqrt((q ** 2).mean(axis=(1, 2))) + 1e-9)
        cor = np.array([np.corrcoef(p[i].ravel(), q[i].ravel())[0, 1] for i in range(len(p))])
        return rmse * sc, rel, cor
    r_fr, rel_fr, cor_fr = met(fr[k:], u[k:])
    r_tf, rel_tf, cor_tf = met(tf_full[k:k + nw_te], u[k:k + nw_te])

    def r2(p, q):
        return 1 - ((p - q) ** 2).sum() / ((q - q.mean()) ** 2).sum()
    r2tf, r2fr = r2(tfv.ravel(), u[k:k + nw_te].ravel()), r2(fr[k:].ravel(), u[k:].ravel())

    tag = "%s%s%s" % ("_x" if args.extra else "",
                      "_x%.0f" % args.xmin if args.xmin > 0 else "",
                      "_w%.1f" % args.alpha if args.weighted else "")
    tag += ("_s%.1f" % args.sched) if args.sched > 0 else ""
    tag += args.tag

    print("\n=== %s  xmin=%.0f weighted=%s α=%.1f sched=%.2f（%d 帧，%d 格点/帧）==="
          % (args.test, args.xmin, args.weighted, args.alpha, args.sched, T, npos))
    print("%-10s %10s %10s %9s %9s" % ("", "RMSE", "相对误差", "相关", "R2"))
    print("%-10s %10.4f %10.3f %9.3f %9.3f" % ("teachers", r_tf.mean(), rel_tf.mean(), cor_tf.mean(), r2tf))
    print("%-10s %10.4f %10.3f %9.3f %9.3f" % ("自由运行", r_fr.mean(), rel_fr.mean(), cor_fr.mean(), r2fr))
    print("\n误差随时间（自由运行）：")
    nb = T - k
    for a, b in [(0, 10), (10, 20), (20, 40), (40, 60), (60, 90)]:
        if a < nb:
            print("  第 %3d–%3d 帧：相对误差 %.3f  相关 %.3f"
                  % (a + k, min(b, nb) + k, rel_fr[a:b].mean(), cor_fr[a:b].mean()))

    np.savez(os.path.join(PROJ, "data", "ml", "multi_lstm_%s_%s_h%d%s.npz"
                          % (args.test, args.skel, hs, tag)),
             true=u, fr=fr, tf=tf_full, rel_fr=rel_fr, rel_tf=rel_tf,
             cor_fr=cor_fr, cor_tf=cor_tf, k=k, warm=args.warm, hstep=hs,
             skel=args.skel, x_km=xk[ixt] if args.xmin > 0 else xk,
             xmin=args.xmin, weighted=args.weighted, alpha=args.alpha, sched=args.sched)
    print("\n已写 data/ml/multi_lstm_%s_%s_h%d%s.npz" % (args.test, args.skel, hs, tag))


if __name__ == "__main__":
    main()
