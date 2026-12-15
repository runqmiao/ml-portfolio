# -*- coding: utf-8 -*-
"""177_selfout_finetune.py —— 自输出微调，针对 exposure bias（文献依据见 docs/08）。

问题
----
训练时输入永远是真实 |u|，推理时输入是自己的预测。一旦某步偏小，下一步输入更小，
误差单调累积（150–200 km 段 tf/free 比值 0.88 → 0.66）。加权损失改不了推理路径，
加长到 h=12 也只涨 0.005 —— 因为**输入分布的偏移没有被训练见过**。

文献方案
--------
1. arXiv 2607.21080（Nipping the Butterfly Effect in the Bud: Self-Output Fine-Tuning）
   先用真值预训练，再拿模型自己 rollout 出来的序列当输入继续训 —— 让训练分布贴上推理分布。
2. arXiv 2302.11101 / Physica D 2024（BPTT-SA）
   指出 teacher forcing 的梯度**不含 hidden→output 的递归项**，输出层没被"迭代"正则化。
   这正是逐点 LSTM 幅值系统性偏小的根因。
3. arXiv 2503.18023（longer timesteps）
   减少 rollout 步数即可减轻累积 —— 对应"时间步下采样"。

本脚本做方案 1，阶段划分：
  A. 纯真值训练 args.pre 个 epoch（与 170 同配置，锚定基线）
  B. 用当前模型在训练序列上自由运行，生成伪历史；把「伪历史 k 帧 → 真值下一帧」
     作为额外样本，与真值窗口按 args.mix 比例混训 args.post 个 epoch
  C. 评估自由运行 R²，与 170 的 0.777 对照

用法：
  python 177_selfout_finetune.py --test r09 --pre 15 --post 15 --mix 0.5
"""
import os, sys, argparse
import numpy as np
import torch
import importlib.util

HERE = os.path.dirname(os.path.abspath(__file__)); PROJ = os.path.dirname(HERE)
sys.path.insert(0, HERE)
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
    ap.add_argument("--skel", default="dmd")
    ap.add_argument("--extra", action="store_true", default=True)
    ap.add_argument("--warm", type=int, default=30)
    ap.add_argument("--hstep", type=int, default=6)
    ap.add_argument("--k", type=int, default=8)
    ap.add_argument("--dz", type=int, default=4)
    ap.add_argument("--batch", type=int, default=4096)
    ap.add_argument("--pre", type=int, default=15)
    ap.add_argument("--post", type=int, default=15)
    ap.add_argument("--mix", type=float, default=0.5, help="伪历史样本占比")
    ap.add_argument("--lr2", type=float, default=1e-3)
    ap.add_argument("--tag", default="_selfout")
    args = ap.parse_args()
    dev = "mps" if torch.backends.mps.is_available() else "cpu"
    k, dz, hs = args.k, args.dz, args.hstep
    print("设备 %s  pre=%d post=%d mix=%.2f hstep=%d" % (dev, args.pre, args.post, args.mix, hs))

    Xtr, Str, Ytr = [], [], []
    for c in args.train:
        a, b, y, st = m147.load(c, k, dz, args.skel, hstep=hs, extra=args.extra)
        xk_c = np.load(os.path.join(PROJ, "data", "ml", "schism_2dv_%s.npz" % c))["x_km"]
        kp, _ = keep_positions(st["nx"], st["nzs"], xk_c, 0.0)
        a, y, b = cut(a, y, b, args.warm, st["nx"], st["nzs"], kp)
        Xtr.append(a); Str.append(b); Ytr.append(y)
    Xtr = np.concatenate(Xtr); Str = np.concatenate(Str); Ytr = np.concatenate(Ytr)
    nkp = len(kp)
    print("  训练样本 %d（%d 格点/帧）" % (len(Xtr), nkp))

    Xte, Ste, Yte, stt = m147.load(args.test, k, dz, args.skel, hstep=hs, extra=args.extra)
    xk_t = np.load(os.path.join(PROJ, "data", "ml", "schism_2dv_%s.npz" % args.test))["x_km"]
    kpt, ixt = keep_positions(stt["nx"], stt["nzs"], xk_t, 0.0)
    Xte, Yte, Ste = cut(Xte, Yte, Ste, args.warm, stt["nx"], stt["nzs"], kpt)

    nf = stt.get("nf", 6)
    mu, sd = Str.mean(0), Str.std(0) + 1e-8
    Str = (Str - mu) / sd; Ste = (Ste - mu) / sd

    net = m147.Net(k, nf=nf, hid=64).to(dev)
    opt = torch.optim.Adam(net.parameters(), lr=2e-3)
    Xt = torch.tensor(Xtr, dtype=torch.float32)
    St = torch.tensor(Str, dtype=torch.float32)
    Yt = torch.tensor(Ytr, dtype=torch.float32)
    n, bs = len(Xt), args.batch

    def train_epoch(ep, total, lr_note=""):
        net.train(); perm = torch.randperm(n); tot = 0.0
        for i in range(0, n, bs):
            idx = perm[i:i + bs]
            opt.zero_grad()
            win = Xt[idx].to(dev); st_ = St[idx].to(dev); tgt = Yt[idx].to(dev)
            loss = 0.0
            for h in range(hs):
                y = net(win, st_)
                loss = loss + ((y - tgt[:, h]) ** 2).mean()
                win = torch.cat([win[:, 1:], y[:, None, None]], 1)
            loss = loss / hs
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
            opt.step(); tot += loss.item() * len(idx)
        if ep % 5 == 0 or ep == total - 1:
            print("  ep %4d  loss %.6f%s" % (ep, tot / n, lr_note))

    print("阶段 A：纯真值训练 %d ep" % args.pre)
    for ep in range(args.pre):
        train_epoch(ep, args.pre)

    # ---- 阶段 B：自输出微调 ----
    print("阶段 B：自输出微调 %d ep（每 5 ep 重生成伪历史，伪样本占比 %.0f%%）"
          % (args.post, args.mix * 100))
    NP = min(4000, n)
    opt2 = torch.optim.Adam(net.parameters(), lr=args.lr2)
    for blk in range(0, args.post, 5):
        # 1) 用当前模型从真值窗口出发，自 rollout k 步，得到"伪历史"
        net.eval()
        idx_p = torch.randperm(n)[:NP]
        with torch.no_grad():
            w = Xt[idx_p].to(dev); sp = St[idx_p].to(dev)
            seq = []
            for _ in range(k):
                y = net(w, sp)
                seq.append(y)
                w = torch.cat([w[:, 1:], y[:, None, None]], 1)
            PW = torch.stack(seq, 1).unsqueeze(-1)   # (NP,k,1) 伪历史（末帧是模型自己的预测）
            PT = Yt[idx_p]                    # (NP,hs) 真值未来
            PS = St[idx_p].clone()
        # 2) 混合训练 5 ep
        for ep in range(5):
            if blk + ep >= args.post:
                break
            net.train(); perm = torch.randperm(n); tot = 0.0
            for i in range(0, n, bs):
                idx = perm[i:i + bs]
                opt2.zero_grad()
                w1 = Xt[idx].to(dev); s_ = St[idx].to(dev); t1 = Yt[idx].to(dev)
                l1 = 0.0
                for h in range(hs):
                    y1 = net(w1, s_)
                    l1 = l1 + ((y1 - t1[:, h]) ** 2).mean()
                    w1 = torch.cat([w1[:, 1:], y1[:, None, None]], 1)
                l1 = l1 / hs
                # 伪历史批（与真值批同尺寸，随机取）
                pi = torch.randint(0, NP, (len(idx),))
                l2 = 0.0
                if args.mix > 0:
                    w2 = PW[pi].to(dev); s2 = PS[pi].to(dev); t2 = PT[pi].to(dev)
                    for h in range(hs):
                        y2 = net(w2, s2)
                        l2 = l2 + ((y2 - t2[:, h]) ** 2).mean()
                        w2 = torch.cat([w2[:, 1:], y2[:, None, None]], 1)
                    l2 = l2 / hs
                loss = (1 - args.mix) * l1 + args.mix * l2
                loss.backward()
                torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
                opt2.step(); tot += loss.item() * len(idx)
            print("  ep %2d  loss %.6f  (真值 %.6f / 伪历史 %.6f)"
                  % (blk + ep, tot / n, l1.item(), l2.item() if args.mix > 0 else 0))
    net.eval()

    # ---- 评估 ----
    d = np.load(os.path.join(PROJ, "data", "ml", "schism_2dv_%s.npz" % args.test))
    u = np.abs(d["u"]).astype("f4")
    iz = np.arange(0, u.shape[2], dz)
    sc = stt["scale"]
    u = u[:, :, iz] / sc
    u = u[args.warm:]
    T, nx, nzs = u.shape

    feat_all = Ste.reshape(-1, Ste.shape[1])[:len(kpt)]
    st_t = torch.tensor(feat_all, dtype=torch.float32).to(dev)

    @torch.no_grad()
    def free(kk, stt_):
        pred = np.zeros_like(u); pred[:kk] = u[:kk]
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

    def r2(p, q):
        return 1 - ((p - q) ** 2).sum() / ((q - q.mean()) ** 2).sum()
    def met(p, q):
        e = p - q
        rel = np.sqrt((e ** 2).mean(axis=(1, 2))) / (np.sqrt((q ** 2).mean(axis=(1, 2))) + 1e-9)
        cor = np.array([np.corrcoef(p[i].ravel(), q[i].ravel())[0, 1] for i in range(len(p))])
        return rel, cor

    nw_te = len(tfv) // (nx * nzs)
    r2tf = r2(tfv.ravel(), u[k:k + nw_te].ravel())
    r2fr = r2(fr[k:].ravel(), u[k:].ravel())
    rel_tf, cor_tf = met(tfv.reshape(nw_te, nx, nzs), u[k:k + nw_te])
    rel_fr, cor_fr = met(fr[k:], u[k:])

    print("\n=== %s  自输出微调（pre %d + post %d, mix %.2f）===" % (args.test, args.pre, args.post, args.mix))
    print("%-10s %8s %8s %8s %8s" % ("", "R2", "相对误差", "相关", ""))
    print("%-10s %8.3f %8.3f %8.3f" % ("teachers", r2tf, rel_tf.mean(), cor_tf.mean()))
    print("%-10s %8.3f %8.3f %8.3f" % ("自由运行", r2fr, rel_fr.mean(), cor_fr.mean()))
    print("\n对照：170 基线（30ep 无微调）free R²=0.777  相关 0.874")

    for a, b in [(0, 10), (10, 20), (20, 40), (40, 60), (60, 90)]:
        nb = T - k
        if a < nb:
            print("  第 %3d–%3d 帧：相对误差 %.3f  相关 %.3f"
                  % (a + k, min(b, nb) + k, rel_fr[a:b].mean(), cor_fr[a:b].mean()))

    np.savez(os.path.join(PROJ, "data", "ml", "multi_lstm_%s_%s_h%d%s.npz"
                          % (args.test, args.skel, hs, args.tag)),
             true=u, fr=fr, tf=tfv.reshape(nw_te, nx, nzs), rel_fr=rel_fr, rel_tf=rel_tf,
             cor_fr=cor_fr, cor_tf=cor_tf, k=k, warm=args.warm, hstep=hs,
             skel=args.skel, x_km=xk_t, selfout=True, pre=args.pre, post=args.post, mix=args.mix)
    print("\n已写 data/ml/multi_lstm_%s_%s_h%d%s.npz" % (args.test, args.skel, hs, args.tag))


if __name__ == "__main__":
    main()
