# -*- coding: utf-8 -*-
"""161_lstm_warm.py —— 验证 LSTM 自由运行的瓶颈是否也来自 spin-up。

背景（见 docs/06 第 9.7 节）
--------------------------
160 发现 TJA1 算例首帧平均 |u| 只有 0.0005 m/s，第 30 帧才到 0.1438 m/s（差 307 倍）。
也就是说前 ~2 天是模式从静止启动的 spin-up 段，根本不是物理信号。

151 的自由运行测试用「真值前 8 帧起手」—— 8 帧≈0.5 天，正处于 spin-up 最陡段，
幅度还在 0.02 m/s 量级。如果瓶颈在这里，那么把起手帧挪到稳态后应该显著改善。

本脚本做严格对照：两条线唯一差别是 warm（丢弃前多少帧）
  warm=0  ：复刻 151（训练窗从头开始，测试从第 8 帧起手）
  warm=30 ：训练窗与测试都从第 30 帧开始（稳态）

用法：161_lstm_warm.py --warm 0  /  --warm 30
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
    """丢掉前 warm 个窗口。Ss 行数 = nwin*npos，随窗口一起切。"""
    npos = nx * nzs
    nwin = Xs.shape[0] // npos
    X4 = Xs.reshape(nwin, npos, -1, 1)[warm:]
    Y2 = Ys.reshape(nwin, npos)[warm:]
    S4 = Ss.reshape(nwin, npos, -1)[warm:]
    return (X4.reshape(-1, X4.shape[2], 1), Y2.reshape(-1),
            S4.reshape(-1, S4.shape[2]), nwin - warm)


def run(args, dev):
    k, dz = args.k, args.dz
    Xtr, Str, Ytr = [], [], []
    for c in args.train:
        a, b, y, st = m147.load(c, k, dz, args.skel)
        a, y, b, _ = cut(a, y, b, args.warm, st["nx"], st["nzs"])
        Xtr.append(a); Str.append(b); Ytr.append(y)
    Xtr = np.concatenate(Xtr); Str = np.concatenate(Str); Ytr = np.concatenate(Ytr)

    Xte, Ste, Yte, stt = m147.load(args.test, k, dz, args.skel)
    Xte, Yte, Ste, nw_te = cut(Xte, Yte, Ste, args.warm, stt["nx"], stt["nzs"])

    nf = 5 if args.drop_celt else 6
    if args.drop_celt:
        Str = Str[:, :5]; Ste = Ste[:, :5]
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
            idx = perm[i:i + bs]; opt.zero_grad()
            loss = lossf(net(Xt[idx].to(dev), St[idx].to(dev)), Yt[idx].to(dev))
            loss.backward(); opt.step(); tot += loss.item() * len(idx)
        if ep % 40 == 0 or ep == args.epochs - 1:
            print("  ep %4d  loss %.6f" % (ep, tot / n))
    net.eval()

    # 真值序列（截断后）
    d = np.load(os.path.join(PROJ, "data", "ml", "schism_2dv_%s.npz" % args.test))
    u = np.abs(d["u"]).astype("f4")
    iz = np.arange(0, u.shape[2], dz)
    u = u[:, :, iz] / stt["scale"]
    u = u[args.warm:]
    T, nx, nzs = u.shape

    Ste_full = Ste.reshape(-1, Ste.shape[1])[:nx * nzs]   # (npos, nf)
    feat = np.zeros((nx * nzs, 6), "f4")
    feat[:, :nf] = Ste_full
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

    # teacher forcing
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

    tf_full = np.zeros_like(u); tf_full[:k] = u[:k]
    tf_full[k:] = tfv.reshape(T - k, nx, nzs)
    r_tf, rel_tf, cor_tf = met(tf_full[k:], u[k:])
    r_fr, rel_fr, cor_fr = met(fr[k:], u[k:])

    def r2(p, q):
        return 1 - ((p - q) ** 2).sum() / ((q - q.mean()) ** 2).sum()
    r2tf = r2(tfv.ravel(), u[k:].ravel())
    r2fr = r2(fr[k:].ravel(), u[k:].ravel())

    print("\n=== skel=%s  warm=%d  测试 %s（截断后 %d 帧）===" % (args.skel, args.warm, args.test, T))
    print("%-10s %10s %10s %9s %9s" % ("", "RMSE", "相对误差", "相关", "R2"))
    print("%-10s %10.4f %10.3f %9.3f %9.3f" % ("teachers", r_tf.mean(), rel_tf.mean(), cor_tf.mean(), r2tf))
    print("%-10s %10.4f %10.3f %9.3f %9.3f" % ("自由运行", r_fr.mean(), rel_fr.mean(), cor_fr.mean(), r2fr))
    print("\n误差随时间（自由运行）：")
    nb = T - k
    for a, b in [(0, 10), (10, 20), (20, 40), (40, 60), (60, 90)]:
        if a < nb:
            print("  第 %3d–%3d 帧：相对误差 %.3f  相关 %.3f"
                  % (a + k, min(b, nb) + k, rel_fr[a:b].mean(), cor_fr[a:b].mean()))
    np.savez(os.path.join(PROJ, "data", "ml", "warm_lstm_%s_%s_w%d.npz" % (args.test, args.skel, args.warm)),
             true=u, fr=fr, tf=tf_full, rel_fr=rel_fr, rel_tf=rel_tf,
             cor_fr=cor_fr, cor_tf=cor_tf, k=k, warm=args.warm)
    print("\n已写 data/ml/warm_lstm_%s_%s_w%d.npz" % (args.test, args.skel, args.warm))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--train", nargs="+", default=["v1", "v3", "v4", "v5"])
    ap.add_argument("--test", default="tja1")
    ap.add_argument("--epochs", type=int, default=60)
    ap.add_argument("--k", type=int, default=8)
    ap.add_argument("--dz", type=int, default=4)
    ap.add_argument("--batch", type=int, default=8192)
    ap.add_argument("--warm", type=int, default=30)
    ap.add_argument("--skel", default="celt", choices=["celt", "dmd"])
    ap.add_argument("--drop_celt", action="store_true")
    args = ap.parse_args()
    dev = "mps" if torch.backends.mps.is_available() else "cpu"
    print("设备 %s  warm=%d" % (dev, args.warm))
    run(args, dev)


if __name__ == "__main__":
    main()
