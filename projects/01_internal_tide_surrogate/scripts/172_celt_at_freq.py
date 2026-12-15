"""在每个断面各自的场主频上跑 CELT，输出与 MITgcm 的复相关。
用法: python scripts/172_celt_at_freq.py [断面...]
输出: data/celt_freq_<S>.npz  (celt_u 复场, om, period_h, corr)
"""
import numpy as np, os, sys, glob
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from celtpy.solver import celt as CELT

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MIT = os.path.join(ROOT, '..', 'mitgcm-slope')
ML = os.path.join(ROOT, 'data', 'ml')
NZ, NX = 200, 83
DIRS = {'T1': ('sec_T1Q', 'sec_T1_linA')}
for s in ['L1','L2','L7','L10','L13','R03','R07','R-JMNW3','R-NW5','R-NW8','S1','S5','S7','T4','T8','T10']:
    DIRS[s] = (f'sec_{s}', f'sec_{s}_lin')

def n2_of(dirn):
    T = np.fromfile(os.path.join(MIT, dirn, 'T.init'), dtype='>f8').reshape(NZ, NX)
    H = np.abs(np.fromfile(os.path.join(MIT, dirn, 'bathy.bin'), dtype='>f8'))
    dz = (H.max()+20.)/NZ
    j = 0
    Tp = T[:, j]
    N2 = np.zeros(NZ)
    N2[1:-1] = 9.81e-3*(Tp[:-2]-Tp[2:])/(2*dz)
    N2[0], N2[-1] = N2[1], N2[-2]
    return np.maximum(N2, 1e-9), dz, H

def dom_period(u, t):
    m = t >= 0.2*86400
    tt, uu = t[m], u[m]
    mf = uu.mean(0); v = uu - mf
    amp = np.abs(v).max(0); idx = np.argsort(amp.ravel())[-200:]
    ix, iz = np.unravel_index(idx, amp.shape)
    sub = v[:, ix, iz]
    best = (12.42, -1)
    for per in np.arange(9.0, 20.01, 0.2):
        om = 2*np.pi/(per*3600.)
        U = (sub*np.exp(-1j*om*tt)[:, None]).sum(0)*2/len(tt)
        q = 1-((sub-np.real(U[None]*np.exp(1j*om*tt)[:, None]))**2).sum(0)/np.maximum((sub**2).sum(0), 1e-30)
        s = np.median(q)
        if s > best[1]: best = (per, s)
    return best

secs = sys.argv[1:] or list(DIRS)
rows = []
for S in secs:
    dn, dl = DIRS[S]
    if not os.path.exists(os.path.join(ML, f'pair_{S}.npz')):
        print(S, '缺配对数据'); continue
    d = np.load(os.path.join(ML, f'pair_{S}.npz'))
    u, t = d['u_nl'].astype('f8'), d['t'].astype('f8')
    per, q = dom_period(u, t)
    om = 2*np.pi/(per*3600.)
    m = t >= 0.2*86400; tt = t[m]; uu = u[m]; mf = uu.mean(0)
    Umit = ((uu-mf)*np.exp(-1j*om*tt)[:, None, None]).sum(0)*2/m.sum()

    N2p, dz, H = n2_of(dn)
    zz = -dz*(np.arange(NZ)+0.5)
    zlev = np.linspace(0, H.max(), 400)
    N2l = np.interp(zlev, dz*(np.arange(NZ)+0.5), N2p)
    N2l = np.maximum(N2l, 4.0*om**2)
    xkm = np.asarray(d['x_km'], 'f8')
    xm = xkm*1000.; X = 0.5*(xm[:-1]+xm[1:])
    A0 = np.zeros(10, complex); A0[1] = 1.0
    L = xm[-1]-xm[0]
    def solve(rend):
        r = CELT(H, X, A0, np.zeros(10, complex), np.tile(N2l, (NX, 1)), om, 0., 1e-2,
                 xm, zlev, verbose=False, r_end=rend)
        uc = np.asarray(r['u'], complex)
        U = np.zeros((NX, NZ), complex)
        for i in range(NX):
            U[i] = (np.nan_to_num(np.interp(-zz, zlev, uc[i].real))
                    + 1j*np.nan_to_num(np.interp(-zz, zlev, uc[i].imag)))
        return U, np.asarray(r['k'])[:, -1]
    wet = zz[None, :] >= -H[:, None]
    def cf(a):
        mm = wet & np.isfinite(a) & np.isfinite(Umit)
        return abs(np.sum(np.conj(a[mm])*Umit[mm]))/np.sqrt(np.sum(abs(a[mm])**2)*np.sum(abs(Umit[mm])**2))
    Uo, _ = solve(None)
    Uw, ks = solve(-np.ones(10, complex))
    Uw, ks = solve(-np.exp(2j*ks*L))
    c0, cw = cf(Uo), cf(Uw)
    np.savez_compressed(os.path.join(ROOT, 'data', f'celt_freq_{S}.npz'),
                        celt_u=Uw.astype('c16'), celt_u_free=Uo.astype('c16'),
                        om=om, period_h=per, corr=cw, corr_free=c0)
    rows.append((S, per, q, cw, c0))
    print(f'{S:10s} 主频 {per:5.2f} h  单频解释 {q:.3f}  复相关 无反射 {c0:.3f} / 固壁 {cw:.3f}')

if len(rows) > 1:
    print('== 固壁复相关中位 %.3f  最大 %.3f (%s)' % (np.median([r[3] for r in rows]),
          max(r[3] for r in rows), max(rows, key=lambda r: r[3])[0]))
    print('== 无反射复相关中位 %.3f' % np.median([r[4] for r in rows]))
    print('== 主频范围 %.1f ~ %.1f h' % (min(r[1] for r in rows), max(r[1] for r in rows)))
