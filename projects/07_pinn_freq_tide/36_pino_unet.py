#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""36_pino_unet.py — 路线 B pilot：粗网格频域 FD 场 → 细网格真值（UNet + 细网格 PDE 残差 = PINO）。

数据: results/b_dataset_e10.npz（35_build_b_dataset.py）
  coarse_interp: 2× 粗化网格上的 FD 解插值回细网格（输入）
  fine:          细网格 FD 解（真值）
输入通道 (6): Re c, Im c, wet, H/Hmax, z/Hmax, x/L
网络: 小 UNet（3 次下采样，宽度 w），输出修正 δ，ψ̂ = (c + δ)·wet
loss: L_data + lam·L_phys
  L_data = Σ_wet |ψ̂−ψ_f|² / Σ_wet |ψ_f|²
  L_phys = mean_s ‖A_s ψ̂_s − b_s‖² / ‖b_s‖²（--phys plain）或 mean_s ‖P_s(A_s ψ̂_s − b_s)‖² / ‖b_s‖²（--phys pre，P_s = ILU(A_s)⁻¹）

用法: python 36_pino_unet.py --fold 0 --mode pino --lam 0.003 --steps 1200
"""
import argparse
import os
import time

import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spl
import torch
import torch.nn as nn
import torch.nn.functional as F

import importlib.util
_spec = importlib.util.spec_from_file_location("b35", os.path.join(os.path.dirname(os.path.abspath(__file__)), "35_build_b_dataset.py"))
b35 = importlib.util.module_from_spec(_spec); _spec.loader.exec_module(b35)

HERE = os.path.dirname(os.path.abspath(__file__))
RES = os.path.join(HERE, "results")
NX, NZ = 83, 200


def build_operator(sec, d, i):
    """细网格离散算子 A (n×n csr complex) + rhs + ids。"""
    xc, zc, H, wet, n2, dz = b35.load_sec(sec)
    eps = float(d["eps"]) if "eps" in d else 0.1
    omt = b35.OM * (1.0 + 1j * eps)
    kbot = d["kbot"][i]
    k1, phi = b35.vertical_modes(n2, int(kbot[0]) + 1, dz, omt)
    k1out, _ = b35.vertical_modes(n2, int(kbot[-1]) + 1, dz, omt)
    dx = float(xc[1] - xc[0])
    idx = -np.ones((NX, NZ), dtype=np.int64)
    ids = []
    for ii in range(1, NX):
        for k in range(kbot[ii] + 1):
            idx[ii, k] = len(ids); ids.append((ii, k))
    n = len(ids)
    cx = (omt ** 2 - n2) / dx ** 2
    cz = omt ** 2 / dz ** 2
    rows, cols, vals = [], [], []
    rhs = np.zeros(n, dtype=complex)
    for r, (ii, k) in enumerate(ids):
        if ii < NX - 1:
            rows.append(r); cols.append(r); vals.append(-2.0 * cx[k] - 2.0 * cz)
        else:
            rows.append(r); cols.append(r); vals.append(cx[k] * (-1.0 + 1j * k1out * dx) - 2.0 * cz)
        for jj in (ii - 1, ii + 1):
            if jj == 0:
                if k <= kbot[0]:
                    rhs[r] -= cx[k] * phi[k]
            elif jj == NX:
                pass
            elif wet[jj, k]:
                rows.append(r); cols.append(idx[jj, k]); vals.append(cx[k])
        if k == 0:
            rows.append(r); cols.append(r); vals.append(-cz)
        else:
            rows.append(r); cols.append(idx[ii, k - 1]); vals.append(cz)
        if k == kbot[ii]:
            rows.append(r); cols.append(r); vals.append(-cz)
        else:
            rows.append(r); cols.append(idx[ii, k + 1]); vals.append(cz)
    A = sp.coo_matrix((vals, (rows, cols)), shape=(n, n)).tocsr()
    return A, rhs, np.array(ids)


class ConvBlock(nn.Module):
    def __init__(self, cin, cout):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(cin, cout, 3, padding=1), nn.GELU(),
            nn.Conv2d(cout, cout, 3, padding=1), nn.GELU())

    def forward(self, x):
        return self.net(x)


class UNet(nn.Module):
    def __init__(self, cin=6, cout=2, w=16):
        super().__init__()
        self.e1 = ConvBlock(cin, w)
        self.e2 = ConvBlock(w, 2 * w)
        self.e3 = ConvBlock(2 * w, 4 * w)
        self.pool = nn.MaxPool2d(2)
        self.mid = ConvBlock(4 * w, 8 * w)
        self.up3 = nn.ConvTranspose2d(8 * w, 4 * w, 2, stride=2)
        self.d3 = ConvBlock(8 * w, 4 * w)
        self.up2 = nn.ConvTranspose2d(4 * w, 2 * w, 2, stride=2)
        self.d2 = ConvBlock(4 * w, 2 * w)
        self.up1 = nn.ConvTranspose2d(2 * w, w, 2, stride=2)
        self.d1 = ConvBlock(2 * w, w)
        self.out = nn.Conv2d(w, cout, 1)
        nn.init.zeros_(self.out.weight); nn.init.zeros_(self.out.bias)

    def forward(self, x):
        e1 = self.e1(x)
        e2 = self.e2(self.pool(e1))
        e3 = self.e3(self.pool(e2))
        m = self.mid(self.pool(e3))
        d3 = self.d3(torch.cat([self.up3(m), e3], 1))
        d2 = self.d2(torch.cat([self.up2(d3), e2], 1))
        d1 = self.d1(torch.cat([self.up1(d2), e1], 1))
        return self.out(d1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--fold", type=int, default=0)
    ap.add_argument("--mode", default="pino", choices=["data", "pino"])
    ap.add_argument("--lam", type=float, default=0.003)
    ap.add_argument("--steps", type=int, default=1200)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--width", type=int, default=16)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--device", default="mps")
    ap.add_argument("--phys", default="plain", choices=["plain", "pre"])
    ap.add_argument("--data", default="b_dataset_e10.npz")
    ap.add_argument("--tag", default="")
    ap.add_argument("--init", default="")
    args = ap.parse_args()

    torch.manual_seed(args.seed); np.random.seed(args.seed)
    dev = torch.device(args.device)
    d = np.load(os.path.join(RES, args.data))
    secs = [str(s) for s in d["secs"]]
    fine = d["fine"].astype(np.complex128)
    coarse = d["coarse_interp"].astype(np.complex128)
    wet = d["wet"].astype(bool)
    H = d["H"]; xc = d["xc"]; zc = d["zc"]

    NS = len(secs)
    test_idx = [i for i in range(NS) if i % 5 == args.fold]
    train_idx = [i for i in range(NS) if i % 5 != args.fold]
    print(f"fold {args.fold}: test {[secs[i] for i in test_idx]}", flush=True)

    # 输入特征 (NS,6,83,200)
    X = np.zeros((NS, 6, NX, NZ), dtype=np.float32)
    for i in range(NS):
        hh = (H[i] / H[i].max()).astype(np.float32)
        zz = (zc[i] / H[i].max()).astype(np.float32)
        xx = ((xc[i] - xc[i][0]) / (xc[i][-1] - xc[i][0])).astype(np.float32)
        X[i, 0] = coarse[i].real; X[i, 1] = coarse[i].imag
        X[i, 2] = wet[i]; X[i, 3] = hh[:, None]; X[i, 4] = zz[None, :]; X[i, 5] = xx[:, None]
    pad_b = 88 - NX
    Xt = torch.tensor(X, device=dev)                     # (NS,6,83,200)
    Xt = F.pad(Xt, (0, 0, 0, pad_b))                      # -> (NS,6,88,200)
    wet_t = torch.tensor(wet.astype(np.float32), device=dev)
    free_t = torch.tensor(fine.real.astype(np.float32), device=dev)
    faim_t = torch.tensor(fine.imag.astype(np.float32), device=dev)
    corn_t = torch.tensor(coarse.real.astype(np.float32), device=dev)
    coim_t = torch.tensor(coarse.imag.astype(np.float32), device=dev)

    # 算子（用于 phys loss）
    ops = None
    if args.mode == "pino":
        t0 = time.time()
        ops = [build_operator(secs[i], d, i) for i in range(NS)]
        for i in range(NS):
            A, rhs, ids = ops[i]
            AH = A.conj().T.tocsr()
            denom = float(np.linalg.norm(rhs) ** 2)
            pf = None
            if args.phys == "pre":
                ilu = spl.spilu(A.tocsc(), drop_tol=1e-4, fill_factor=50)
                iluH = spl.spilu(AH.tocsc(), drop_tol=1e-4, fill_factor=50)
                pf = (ilu, iluH)
                # 归一化：用粗场（初始预测）的预条件残差，使 L_phys(初始)=1
                rc = A @ coarse[i][ids[:, 0], ids[:, 1]] - rhs
                denom = float(np.linalg.norm(ilu.solve(rc)) ** 2) + 1e-300
            ops[i] = (A, rhs, ids, AH, denom, pf)
        A0, rhs0, ids0, _, _, _ = ops[0]
        print(f"operators built {time.time()-t0:.1f}s  truth res {np.linalg.norm(A0 @ fine[0][ids0[:,0], ids0[:,1]] - rhs0)/np.linalg.norm(rhs0):.1e}", flush=True)
        if args.phys == "pre":
            qr = []
            for i in range(NS):
                A, rhs, ids, AH, denom, pf = ops[i]
                r = A @ coarse[i][ids[:, 0], ids[:, 1]] - rhs
                r = pf[1].solve(pf[0].solve(r))
                qr.append(np.linalg.norm(r) / np.linalg.norm(rhs))
            print(f"coarse preconditioned residual ratio mean {np.mean(qr):.3f} median {np.median(qr):.3f}", flush=True)

    net = UNet(6, 2, args.width).to(dev)
    if args.init:
        net.load_state_dict(torch.load(args.init, map_location=dev))
        print("init from", args.init, flush=True)
    npar = sum(p.numel() for p in net.parameters())
    print("params", npar, flush=True)
    opt = torch.optim.Adam(net.parameters(), lr=args.lr)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.steps)

    norm2 = float(np.sum(np.abs(fine[train_idx][wet[train_idx]]) ** 2))

    def forward_sections(idx, grad=True):
        xb = Xt[idx]                                    # (B,6,88,200)
        out = net(xb)[:, :, :NX, :]                     # (B,2,83,200)
        a = (corn_t[idx] + out[:, 0]) * wet_t[idx]
        b = (coim_t[idx] + out[:, 1]) * wet_t[idx]
        return a, b

    t0 = time.time()
    hist = []
    for it in range(args.steps + 1):
        if it > 0:
            opt.zero_grad()
            # 随机抽 (batch) 个训练断面
            bs = min(5, len(train_idx))
            sel = np.random.choice(train_idx, size=bs, replace=False)
            sel = torch.tensor(sel, device=dev)
            a, b = forward_sections(sel)
            Ld = (((a - free_t[sel]) ** 2 + (b - faim_t[sel]) ** 2) * wet_t[sel]).sum() / norm2 * (len(train_idx) / bs)
            loss = Ld
            if args.mode == "pino":
                # 线性打分梯度项: Σ 2 c_s Re<conj(A^H r), ψ>
                psi_np = (a.detach().cpu().numpy() + 1j * b.detach().cpu().numpy()).astype(np.complex128)
                wRe = torch.zeros_like(a); wIm = torch.zeros_like(b)
                for bi in range(bs):
                    s = int(sel[bi].item())
                    A, rhs, ids, AH, denom, pf = ops[s]
                    ii, kk = ids[:, 0], ids[:, 1]
                    r = A @ psi_np[bi][ii, kk] - rhs
                    if pf is not None:
                        ilu, iluH = pf
                        r = iluH.solve(ilu.solve(r))       # P^H P r
                    w = AH @ r / denom
                    wRe[bi, ii, kk] = torch.tensor(w.real.astype(np.float32), device=dev)
                    wIm[bi, ii, kk] = torch.tensor(w.imag.astype(np.float32), device=dev)
                Lp = 2.0 * (wRe * a + wIm * b).sum() / bs
                loss = loss + args.lam * Lp
            loss.backward(); opt.step(); sched.step()

        if it % 100 == 0 or it == args.steps:
            with torch.no_grad():
                a, b = forward_sections(torch.tensor(train_idx, device=dev))
                Ldtr = float((((a - free_t[train_idx]) ** 2 + (b - faim_t[train_idx]) ** 2) * wet_t[train_idx]).sum()
                             / torch.tensor(norm2, device=dev))
                a2, b2 = forward_sections(torch.tensor(test_idx, device=dev))
                rels = []
                for j, s in enumerate(test_idx):
                    num = (((a2[j] - free_t[s]) ** 2 + (b2[j] - faim_t[s]) ** 2) * wet_t[s]).sum().sqrt()
                    den = (((free_t[s]) ** 2 + (faim_t[s]) ** 2) * wet_t[s]).sum().sqrt()
                    rels.append(float(num / den))
                print(f"[{it:4d}] Ld_tr={Ldtr:.5f} relL2_test={np.mean(rels):.4f} "
                      f"{' '.join(f'{r:.3f}' for r in rels)} {time.time()-t0:.0f}s", flush=True)
                hist.append((it, Ldtr, float(np.mean(rels))))

    # 最终保存
    with torch.no_grad():
        a2, b2 = forward_sections(torch.tensor(test_idx, device=dev))
        rels_t = []; rels_b = []
        for j, s in enumerate(test_idx):
            num = (((a2[j] - free_t[s]) ** 2 + (b2[j] - faim_t[s]) ** 2) * wet_t[s]).sum().sqrt()
            den = (((free_t[s]) ** 2 + (faim_t[s]) ** 2) * wet_t[s]).sum().sqrt()
            rels_t.append(float(num / den))
            numc = (((corn_t[s] - free_t[s]) ** 2 + (coim_t[s] - faim_t[s]) ** 2) * wet_t[s]).sum().sqrt()
            rels_b.append(float(numc / den))
    tag = args.tag or f"pino_{args.mode}_f{args.fold}_lam{args.lam:g}_s{args.steps}_w{args.width}"
    np.savez(os.path.join(RES, tag + ".npz"), test_idx=np.array(test_idx),
             rel_pred=np.array(rels_t), rel_base=np.array(rels_b), secs=np.array(secs),
             hist=np.array(hist), lam=args.lam, mode=args.mode, steps=args.steps)
    torch.save(net.state_dict(), os.path.join(RES, tag + ".pt"))
    print("saved", tag, "rel_base", np.round(rels_b, 4), "rel_pred", np.round(rels_t, 4), flush=True)


if __name__ == "__main__":
    main()