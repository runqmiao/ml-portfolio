"""残差学习：输入线性场 -> 输出非线性修正。留一断面交叉验证。
用法: python scripts/171_train_pair.py [--epochs 300] [--only T1,S7]
对照两种口径:
  A. 残差学习  u_nl_hat = u_lin + CNN(u_lin, 静态特征)
  B. 直接回归  u_nl_hat = CNN(u_lin, 静态特征)
"""
import numpy as np, os, sys, glob, argparse, time
import torch, torch.nn as nn

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ML = os.path.join(ROOT, 'data', 'ml')
ap = argparse.ArgumentParser()
ap.add_argument('--epochs', type=int, default=300)
ap.add_argument('--only', type=str, default='')
ap.add_argument('--lr', type=float, default=1e-3)
ap.add_argument('--mode', type=str, default='both')
ap.add_argument('--celt', action='store_true')
a = ap.parse_args()
DEV = 'mps' if torch.backends.mps.is_available() else 'cpu'

files = sorted(glob.glob(os.path.join(ML, 'pair_*.npz')))
if a.only:
    keep = set(a.only.split(','))
    files = [f for f in files if os.path.basename(f)[5:-4] in keep]
print('断面数', len(files), '设备', DEV)

def make_input(d, use_celt=False, name=None):
    ul = d['u_lin'].astype('f4')                      # (T,nx,nz)
    H = np.asarray(d['H'], 'f4').ravel(); nx = len(H)
    zz = np.asarray(d['z'], 'f4').reshape(nx, -1)[0]; nz = len(zz)
    T = ul.shape[0]
    kbi = np.clip((H/abs(zz[1]-zz[0])-0.5).astype(int), 0, nz-1)
    wet = np.zeros((nx, nz), 'f4')
    for i in range(nx): wet[i, :kbi[i]+1] = 1.0
    zrel = np.where(wet > 0, -zz[None, :]/np.maximum(H[:, None], 1.0), 0.0).astype('f4')
    xrel = np.tile((np.arange(nx)/(nx-1))[:, None], (1, nz)).astype('f4')
    sl = np.abs(np.gradient(H))/(np.asarray(d['x_km'],'f4')[1]*1000)
    sc = np.tile(np.log10(np.maximum(sl, 1e-4))[:, None], (1, nz)).astype('f4')
    ch = np.stack([np.broadcast_to(wet, (T, nx, nz)),
                   np.broadcast_to(zrel, (T, nx, nz)),
                   np.broadcast_to(xrel, (T, nx, nz)),
                   np.broadcast_to(sc, (T, nx, nz)),
                   np.broadcast_to(np.log10(np.maximum(H,1.))[:, None].repeat(nz,1), (T,nx,nz))], 1)
    X = np.concatenate([ul[:, None], ch], 1)
    if use_celt:
        cf = os.path.join(ROOT, 'data', f'celt_freq_{name}.npz')
        if os.path.exists(cf):
            cc = np.load(cf)['celt_u'].astype('c8')
            cc = np.where(np.isfinite(cc), cc, 0)
            rms = np.sqrt((np.abs(cc)**2).mean()) + 1e-12
            cc = cc/rms
            extra = np.stack([np.broadcast_to(cc.real, (T, nx, nz)),
                              np.broadcast_to(cc.imag, (T, nx, nz))], 1)
            X = np.concatenate([X, extra.astype('f4')], 1)
    return X.astype('f4'), wet

class UNet(nn.Module):
    def __init__(s, cin, cout, w=32):
        super().__init__()
        s.e1 = nn.Sequential(nn.Conv2d(cin, w, 3, 1, 1), nn.ReLU(), nn.Conv2d(w, w, 3, 1, 1), nn.ReLU())
        s.e2 = nn.Sequential(nn.Conv2d(w, 2*w, 3, 2, 1), nn.ReLU(), nn.Conv2d(2*w, 2*w, 3, 1, 1), nn.ReLU())
        s.e3 = nn.Sequential(nn.Conv2d(2*w, 4*w, 3, 2, 1), nn.ReLU(), nn.Conv2d(4*w, 4*w, 3, 1, 1), nn.ReLU())
        s.d2 = nn.Sequential(nn.ConvTranspose2d(4*w, 2*w, 4, 2, 1), nn.ReLU(), nn.Conv2d(2*w, 2*w, 3, 1, 1), nn.ReLU())
        s.d1 = nn.Sequential(nn.ConvTranspose2d(4*w, w, 4, 2, 1), nn.ReLU(), nn.Conv2d(w, w, 3, 1, 1), nn.ReLU())
        s.out = nn.Conv2d(w, cout, 1)
    def forward(s, x):
        a1 = s.e1(x); a2 = s.e2(a1); a3 = s.e3(a2)
        b2 = s.d2(a3); b1 = s.d1(torch.cat([b2, a2], 1))
        b1 = b1[..., :x.shape[-2], :x.shape[-1]]
        return s.out(b1)

data = []
for f in files:
    d = np.load(f)
    X, wet = make_input(d, a.celt, os.path.basename(f)[5:-4])
    data.append(dict(name=os.path.basename(f)[5:-4], X=X,
                     y=d['r'].astype('f4'), ynl=d['u_nl'].astype('f4'),
                     ul=d['u_lin'].astype('f4'), wet=wet))
print('样本形状', data[0]['X'].shape)

def run(held, mode):
    tr = [d for d in data if d['name'] != held]
    te = [d for d in data if d['name'] == held][0]
    sx = np.concatenate([d['X'] for d in tr]).std()
    Xtr = torch.from_numpy(np.concatenate([d['X']/sx for d in tr]))
    Ytr = torch.from_numpy(np.concatenate([d['y'] for d in tr]) if mode == 'resid'
                           else np.concatenate([d['ynl'] for d in tr]))
    Xte = torch.from_numpy(te['X']/sx).to(DEV)
    wet = torch.from_numpy(te['wet']).bool()
    m = UNet(Xtr.shape[1], 1).to(DEV)
    opt = torch.optim.Adam(m.parameters(), a.lr)
    lossf = nn.MSELoss()
    ds = torch.utils.data.TensorDataset(Xtr, Ytr[:, None])
    dl = torch.utils.data.DataLoader(ds, batch_size=8, shuffle=True)
    m.train()
    for ep in range(a.epochs):
        for xb, yb in dl:
            xb, yb = xb.to(DEV), yb.to(DEV)
            opt.zero_grad(); l = lossf(m(xb), yb); l.backward(); opt.step()
    m.eval()
    with torch.no_grad():
        p = m(Xte).squeeze(1).cpu().numpy()
    pred = (te['ul'] + p) if mode == 'resid' else p
    t = te['ynl']; w = te['wet'].astype(bool)
    sse = ((pred-t)[:, w]**2).sum(); sst = ((t-t[:, w].mean())**2).sum()
    return 1-sse/max(sst, 1e-12)

secs = [d['name'] for d in data]
modes = ['resid','direct'] if a.mode=='both' else [a.mode]
for mode in modes:
    r2 = []
    for s in secs:
        v = run(s, mode); r2.append(v)
        print(f'  [{mode}] 留出 {s:10s} R2={v:6.3f}')
    print(f'== {mode}: R2 中位 {np.median(r2):.3f}  均值 {np.mean(r2):.3f}')
