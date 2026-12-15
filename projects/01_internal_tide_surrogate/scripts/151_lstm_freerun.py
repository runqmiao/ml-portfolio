"""151_lstm_freerun.py —— LSTM 自由运行（不用真值喂输入）

问题：147 训练时每步都喂真值（teacher forcing），8 帧滑动窗口。
真实使用时没有真值，必须拿模型自己的输出继续滚。误差会累积、相位会漂。

做法：
  1. 用真值的前 k 帧作初始窗口
  2. 之后每步把模型预测塞回窗口，滚到最后一帧
  3. 同时跑一遍 teacher forcing 作对照
  4. 输出逐帧误差曲线、相位漂移、几个时刻的散点

用法：
  python 151_lstm_freerun.py --test r09 --epochs 200 --dz 4
  python 151_lstm_freerun.py --test r09 --drop_celt
"""
import os, sys, argparse
import numpy as np
import torch
import torch.nn as nn

HERE = os.path.dirname(os.path.abspath(__file__))
PROJ = os.path.dirname(HERE)
sys.path.insert(0, HERE)

import importlib.util
spec = importlib.util.spec_from_file_location("m147", os.path.join(HERE, "147_train_lstm.py"))
m147 = importlib.util.module_from_spec(spec)
spec.loader.exec_module(m147)


def train_model(args, dev):
    """复用 147 的数据与模型，训练一个。"""
    torch.manual_seed(args.seed)
    Xtr, Str, Ytr = [], [], []
    for c in args.train:
        a, b, y, _ = m147.load(c, args.k, args.dz)
        Xtr.append(a); Str.append(b); Ytr.append(y)
    Xtr = np.concatenate(Xtr); Str = np.concatenate(Str); Ytr = np.concatenate(Ytr)

    Xte, Ste, Yte, st = m147.load(args.test, args.k, args.dz)

    nf = 6
    if args.drop_celt:
        Str = Str[:, :5]; Ste = Ste[:, :5]; nf = 5
    mu, sd = Str.mean(0), Str.std(0) + 1e-8
    Str = (Str - mu) / sd
    Ste = (Ste - mu) / sd

    net = m147.Net(args.k, nf=nf, hid=64).to(dev)
    opt = torch.optim.Adam(net.parameters(), lr=2e-3)
    lossf = nn.MSELoss()

    Xt = torch.tensor(Xtr, dtype=torch.float32)
    St = torch.tensor(Str, dtype=torch.float32)
    Yt = torch.tensor(Ytr, dtype=torch.float32)
    n = len(Xt)
    bs = args.batch

    for ep in range(args.epochs):
        net.train()
        perm = torch.randperm(n)
        tot = 0.0
        for i in range(0, n, bs):
            idx = perm[i:i + bs]
            opt.zero_grad()
            out = net(Xt[idx].to(dev), St[idx].to(dev))
            loss = lossf(out, Yt[idx].to(dev))
            loss.backward()
            opt.step()
            tot += loss.item() * len(idx)
        if ep % 50 == 0 or ep == args.epochs - 1:
            print("  ep %4d  loss %.6f" % (ep, tot / n))

    return net, Xte, Ste, Yte, st, mu, sd


@torch.no_grad()
def teacher_forcing(net, Xte, Ste, dev):
    """标准 teacher forcing：输入全是真值序列。"""
    out = []
    n = len(Xte)
    for i in range(0, n, 20000):
        out.append(net(torch.tensor(Xte[i:i + 20000], dtype=torch.float32).to(dev),
                       torch.tensor(Ste[i:i + 20000], dtype=torch.float32).to(dev)).cpu().numpy())
    return np.concatenate(out)


@torch.no_grad()
def free_run(net, u_true, stat, Ste_full, k, dev):
    """自由运行：从真值前 k 帧起，之后全用模型自己的预测。

    u_true: (T, nx, nzs) 归一化后的真值
    Ste_full: (nx*nzs, nf) 静态特征
    返回 pred: (T, nx, nzs)
    """
    T, nx, nzs = u_true.shape
    pred = np.zeros_like(u_true)
    pred[:k] = u_true[:k]                      # 前 k 帧给真值
    win = u_true[:k].reshape(k, -1).T.copy()   # (nx*nzs, k)

    st_t = torch.tensor(Ste_full, dtype=torch.float32).to(dev)

    for t in range(k, T):
        seq = torch.tensor(win[:, :, None], dtype=torch.float32).to(dev)  # (npos, k, 1)
        y = net(seq, st_t).cpu().numpy()                                  # (npos,)
        pred[t] = y.reshape(nx, nzs)
        win = np.concatenate([win[:, 1:], y[:, None]], 1)                 # 滚动窗口

    return pred


def metrics(pred, true, scale):
    """按帧算 RMSE / 相对误差 / 相关。"""
    e = pred - true
    rmse = np.sqrt((e ** 2).mean(axis=(1, 2)))
    rms_t = np.sqrt((true ** 2).mean(axis=(1, 2))) + 1e-9
    rel = rmse / rms_t
    cor = np.array([np.corrcoef(pred[i].ravel(), true[i].ravel())[0, 1] for i in range(len(pred))])
    return rmse * scale, rel, cor


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--train", nargs="+", default=["v1", "v3", "v4", "v5"])
    ap.add_argument("--test", default="r09")
    ap.add_argument("--epochs", type=int, default=200)
    ap.add_argument("--k", type=int, default=8)
    ap.add_argument("--dz", type=int, default=4)
    ap.add_argument("--batch", type=int, default=8192)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--drop_celt", action="store_true")
    args = ap.parse_args()

    dev = "mps" if torch.backends.mps.is_available() else "cpu"
    print("设备 %s" % dev)

    net, Xte, Ste, Yte, stat, mu, sd = train_model(args, dev)
    net.eval()

    # teacher forcing
    tf = teacher_forcing(net, Xte, Ste, dev)

    # 自由运行需要完整的 (T, nx, nzs) 真值
    d = np.load(os.path.join(PROJ, "data", "ml", "schism_2dv_%s.npz" % args.test))
    u = np.abs(d["u"]).astype("f4")
    iz = np.arange(0, u.shape[2], args.dz)
    u = u[:, :, iz] / stat["scale"]
    T, nx, nzs = u.shape

    # 静态特征只取一帧（与 147 一致）
    nw = T - args.k
    Ste_full = Ste.reshape(nw, -1, Ste.shape[1])[0]   # (npos, nf)

    print("自由运行 %d 帧 ..." % T)
    fr = free_run(net, u, stat, Ste_full, args.k, dev)

    # teacher forcing 拼成 (T,nx,nzs)
    tf_full = np.zeros_like(u)
    tf_full[:args.k] = u[:args.k]
    tf_full[args.k:] = tf.reshape((nw, nx, nzs))

    sc = stat["scale"]
    r_tf, rel_tf, cor_tf = metrics(tf_full[args.k:], u[args.k:], sc)
    r_fr, rel_fr, cor_fr = metrics(fr[args.k:], u[args.k:], sc)

    print("\n=== %s 留出断面 ===" % args.test)
    print("%-10s %10s %10s %10s" % ("", "RMSE", "相对误差", "相关"))
    print("%-10s %10.4f %10.3f %10.3f" % ("teachers", r_tf.mean(), rel_tf.mean(), cor_tf.mean()))
    print("%-10s %10.4f %10.3f %10.3f" % ("自由运行", r_fr.mean(), rel_fr.mean(), cor_fr.mean()))

    print("\n误差随时间的增长（自由运行）：")
    for a, b in [(0, 10), (10, 20), (20, 40), (40, 60), (60, 90), (90, 112)]:
        if a < len(r_fr):
            print("  第 %3d–%3d 帧：相对误差 %.3f  相关 %.3f" % (a + args.k, min(b, len(r_fr)) + args.k,
                                                          rel_fr[a:b].mean(), cor_fr[a:b].mean()))

    tag = args.test + ("_nocoelt" if args.drop_celt else "")
    out = os.path.join(PROJ, "data", "ml", "freerun_%s.npz" % tag)
    np.savez(out, true=u, tf=tf_full, fr=fr, rel_tf=rel_tf, rel_fr=rel_fr,
             cor_tf=cor_tf, cor_fr=cor_fr, k=args.k, dz=args.dz,
             scale=sc, x=stat["x"], H=stat["H"], dep=stat["dep"])
    print("\n已写 %s" % out)


if __name__ == "__main__":
    main()
