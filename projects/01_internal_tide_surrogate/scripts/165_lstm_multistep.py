# -*- coding: utf-8 -*-
"""165_lstm_multistep.py —— 多步（free-running）训练。

问题
----
147 的训练方式是「给 k 帧真值 → 预测第 k+1 帧」，即纯 teacher forcing。
模型从没见过自己不完美的输出，所以一旦滚动起来误差立刻累积：
r09 的自由运行 R² 只有 0.333（旧口径）/ 0.686（丢 spin-up 后）。

而评估时真正在乎的是滚动能力。

做法
----
把「滚动 H 步」直接写进损失：每个样本给 k 帧真值窗口 + 后面 H 帧真值目标，
前向时第 1 步用真值窗口，第 2..H 步的输入全部是模型自己上一步的输出。

    loss = Σ_{h=0}^{H-1} MSE( ŷ_h , y_h )

这样模型在训练期就被迫面对自己的误差，学的是「不飘」而不是「单步贴合」。

用法：
  165_lstm_multistep.py --test r09 --skel dmd --warm 30 --hstep 8 --epochs 60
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


def cut(Xs, Ys, Ss, warm, nx, nzs):
    npos = nx * nzs
    nwin = Xs.shape[0] // npos
    X4 = Xs.reshape(nwin, npos, -1, 1)[warm:]
    Y4 = Ys.reshape(nwin, npos, -1)[warm:]
    S4 = Ss.reshape(nwin, npos, -1)[warm:]
    return (X4.reshape(-1, X4.shape[2], 1), Y4.reshape(-1, Y4.shape[2]),
            S4.reshape(-1, S4.shape[2]))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--train", nargs="+", default=["v1", "v3", "v4", "v5"])
    ap.add_argument("--test", default="r09")
    ap.add_argument("--skel", default="dmd", choices=["celt", "dmd"])
    ap.add_argument("--extra", action="store_true", help="追加绝对深度特征")
    ap.add_argument("--warm", type=int, default=30)
    ap.add_argument("--hstep", type=int, default=8)
    ap.add_argument("--epochs", type=int, default=60)
    ap.add_argument("--k", type=int, default=8)
    ap.add_argument("--dz", type=int, default=4)
    ap.add_argument("--batch", type=int, default=4096)
    ap.add_argument("--drop_celt", action="store_true")
    args = ap.parse_args()
    dev = "mps" if torch.backends.mps.is_available() else "cpu"
    k, dz, hs = args.k, args.dz, args.hstep
    print("设备 %s  skel=%s warm=%d hstep=%d extra=%s" % (dev, args.skel, args.warm, hs, args.extra))

    Xtr, Str, Ytr = [], [], []
    for c in args.train:
        a, b, y, st = m147.load(c, k, dz, args.skel, hstep=hs, extra=args.extra)
        a, y, b = cut(a, y, b, args.warm, st["nx"], st["nzs"])
        print("  %s 窗口 %d" % (c, a.shape[0]))
        Xtr.append(a); Str.append(b); Ytr.append(y)
    Xtr = np.concatenate(Xtr); Str = np.concatenate(Str); Ytr = np.concatenate(Ytr)

    Xte, Ste, Yte, stt = m147.load(args.test, k, dz, args.skel, hstep=hs, extra=args.extra)
    Xte, Yte, Ste = cut(Xte, Yte, Ste, args.warm, stt["nx"], stt["nzs"])

    nf = stt.get("nf", 6)
    if args.drop_celt:
        Str = Str[:, :-1]; Ste = Ste[:, :-1]; nf -= 1
    print("  特征维度 %d（骨架=最后一维；drop_celt 去的是骨架）" % nf)
    mu, sd = Str.mean(0), Str.std(0) + 1e-8
    Str = (Str - mu) / sd; Ste = (Ste - mu) / sd

    net = m147.Net(k, nf=nf, hid=64).to(dev)
    opt = torch.optim.Adam(net.parameters(), lr=2e-3)
    lossf = nn.MSELoss()
    Xt = torch.tensor(Xtr, dtype=torch.float32)
    St = torch.tensor(Str, dtype=torch.float32)
    Yt = torch.tensor(Ytr, dtype=torch.float32)
    n, bs = len(Xt), args.batch

    for ep in range(args.epochs):
        net.train(); perm = torch.randperm(n); tot = 0.0
        for i in range(0, n, bs):
            idx = perm[i:i + bs]
            opt.zero_grad()
            win = Xt[idx].to(dev)                    # (B,k,1)
            st_ = St[idx].to(dev)
            tgt = Yt[idx].to(dev)                    # (B,H)
            loss = 0.0
            for h in range(hs):
                y = net(win, st_)                    # (B,)
                loss = loss + lossf(y, tgt[:, h])
                win = torch.cat([win[:, 1:], y[:, None, None]], 1)
            loss = loss / hs
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
            opt.step()
            tot += loss.item() * len(idx)
        if ep % 20 == 0 or ep == args.epochs - 1:
            print("  ep %4d  loss %.6f" % (ep, tot / n))
    net.eval()

    # ---- 自由运行到末尾（与 161 同口径）----
    d = np.load(os.path.join(PROJ, "data", "ml", "schism_2dv_%s.npz" % args.test))
    u = np.abs(d["u"]).astype("f4")
    iz = np.arange(0, u.shape[2], dz)
    u = u[:, :, iz] / stt["scale"]
    u = u[args.warm:]
    T, nx, nzs = u.shape
    npos = nx * nzs
    feat = np.zeros((npos, nf), "f4"); feat[:, :nf] = Ste.reshape(-1, Ste.shape[1])[:npos]
    st_t = torch.tensor(feat, dtype=torch.float32).to(dev)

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
    def tf_(Xt_, St_):
        out = []
        for i in range(0, len(Xt_), 20000):
            out.append(net(torch.tensor(Xt_[i:i + 20000], dtype=torch.float32).to(dev),
                           torch.tensor(St_[i:i + 20000], dtype=torch.float32).to(dev)).cpu().numpy())
        return np.concatenate(out)
    tfv = tf_(Xte, Ste)

    sc = stt["scale"]
    def met(p, q):
        e = p - q
        rmse = np.sqrt((e ** 2).mean(axis=(1, 2)))
        rel = rmse / (np.sqrt((q ** 2).mean(axis=(1, 2))) + 1e-9)
        cor = np.array([np.corrcoef(p[i].ravel(), q[i].ravel())[0, 1] for i in range(len(p))])
        return rmse * sc, rel, cor
    r_fr, rel_fr, cor_fr = met(fr[k:], u[k:])
    # teacher forcing 只覆盖 nw_te 个窗口起点（hstep>1 时比总帧数少 hstep-1 个）
    nw_te = len(tfv) // npos
    tf_full = np.zeros_like(u); tf_full[:k] = u[:k]
    tf_full[k:k + nw_te] = tfv.reshape(nw_te, nx, nzs)
    r_tf, rel_tf, cor_tf = met(tf_full[k:k + nw_te], u[k:k + nw_te])

    def r2(p, q):
        return 1 - ((p - q) ** 2).sum() / ((q - q.mean()) ** 2).sum()
    r2tf = r2(tfv.ravel(), u[k:k + nw_te].ravel())
    r2fr = r2(fr[k:].ravel(), u[k:].ravel())

    print("\n=== skel=%s warm=%d hstep=%d 测试 %s（%d 帧）==="
          % (args.skel, args.warm, hs, args.test, T))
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
                          % (args.test, args.skel, hs, "_x" if args.extra else "")),
             true=u, fr=fr, tf=tf_full, rel_fr=rel_fr, rel_tf=rel_tf,
             cor_fr=cor_fr, cor_tf=cor_tf, k=k, warm=args.warm, hstep=hs, skel=args.skel)
    print("\n已写 data/ml/multi_lstm_%s_%s_h%d%s.npz" % (args.test, args.skel, hs, "_x" if args.extra else ""))


if __name__ == "__main__":
    main()
