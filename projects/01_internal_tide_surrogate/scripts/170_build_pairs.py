"""把「小振幅线性算例」与「正常振幅非线性算例」配对，生成非线性残差数据集。
用法: python scripts/170_build_pairs.py [断面...]
输出: data/ml/pair_<S>.npz
  u_lin (T,nx,nz) 已放大 10 倍的线性场
  u_nl  (T,nx,nz) 非线性场
  r     = u_nl - u_lin  纯非线性残差
"""
import numpy as np, os, sys, glob

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MIT = os.path.join(ROOT, '..', 'mitgcm-slope')
OUT = os.path.join(ROOT, 'data', 'ml')
NZ, NX = 200, 83
STRIDE = 4

# 断面 -> (非线性目录, 线性目录)
PAIRS = {'T1': ('sec_T1Q', 'sec_T1_linA')}
for s in ['L1','L2','L7','L10','L13','R03','R07','R-JMNW3','R-NW5','R-NW8',
          'S1','S5','S7','T4','T8','T10']:
    PAIRS[s] = (f'sec_{s}', f'sec_{s}_lin')

def load(d):
    fs = sorted(glob.glob(os.path.join(MIT, d, 'U.*.data')),
                key=lambda f: int(os.path.basename(f).split('.')[1]))
    st = np.array([int(os.path.basename(f).split('.')[1]) for f in fs])
    u = np.stack([np.fromfile(f, dtype='>f8').reshape(NZ, NX).T for f in fs])
    return u.astype('f4'), st*10.

secs = sys.argv[1:] or list(PAIRS)
os.makedirs(OUT, exist_ok=True)
rows = []
for s in secs:
    dn, dl = PAIRS[s]
    if not os.path.isdir(os.path.join(MIT, dl)):
        print(f'{s}: 缺线性算例，跳过'); continue
    Un, tn = load(dn); Ul, _ = load(dl)
    n = min(len(Un), len(Ul)); Un, Ul, tn = Un[:n], Ul[:n], tn[:n]
    ok = ~np.isnan(Un).any(axis=(1,2)) & ~np.isnan(Ul).any(axis=(1,2))
    Un, Ul, tn = Un[ok], Ul[ok], tn[ok]
    Ul = 10.0*Ul
    R = Un - Ul
    d = np.load(os.path.join(OUT, f'mitgcm_{s}.npz'))
    sl = slice(None, None, STRIDE)
    np.savez_compressed(os.path.join(OUT, f'pair_{s}.npz'),
                        u_lin=Ul[sl], u_nl=Un[sl], r=R[sl], t=tn[sl],
                        x_km=d['x_km'], H=d['H'], z=d['z'], dz=d['dz'])
    H = np.asarray(d['H'], float); zz = np.asarray(d['z'], float).reshape(NX, NZ)[0]
    kb = np.clip((H/abs(zz[1]-zz[0])-0.5).astype(int), 0, NZ-1)
    m = tn >= 0.2*86400
    share = 100*np.sqrt((R[m]**2).mean())/np.sqrt((Un[m]**2).mean())
    nb = np.zeros((NX, NZ), bool)
    for i in range(NX): nb[i, max(0,kb[i]-9):kb[i]+1] = True
    sh_nb = 100*np.sqrt((R[m][:, nb]**2).mean())/np.sqrt((Un[m][:, nb]**2).mean())
    amp = np.abs(Un[m]).max()/max(np.abs(Ul[m]).max(), 1e-12)
    rows.append((s, len(tn), share, sh_nb, amp))
    print(f'{s}: 帧 {len(tn)}  残差占比 {share:5.1f}%  近底 {sh_nb:5.1f}%  非线性/线性峰值 {amp:.2f}')

if len(rows) > 1:
    import csv
    with open(os.path.join(OUT, 'pair_summary.csv'), 'w', newline='') as f:
        w = csv.writer(f); w.writerow(['section','frames','share_pct','share_nb_pct','amp_ratio'])
        for r in rows: w.writerow([r[0], r[1], f'{r[2]:.1f}', f'{r[3]:.1f}', f'{r[4]:.3f}'])
    print('已写', os.path.join(OUT, 'pair_summary.csv'))
