"""用静态地形/层结特征判别"强非线性"区，并检验临界坡度 gamma 的作用。
标签: 该点 rms|r| / rms|u_nl| > 0.6 记为强非线性
用法: python scripts/180_rf_gamma.py
"""
import numpy as np, os, glob
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import roc_auc_score
from scipy.stats import spearmanr

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ML = os.path.join(ROOT, 'data', 'ml')
MIT = os.path.join(ROOT, '..', 'mitgcm-slope')
OM = 2*np.pi/44712.
NX, NZ = 83, 200

def gamma_of(S):
    for nm in [f'sec_{S}_bottom.npz', 'sec_T1_bottom.npz']:
        p = os.path.join(MIT, nm)
        if os.path.exists(p) and (S == 'T1' or nm.startswith(f'sec_{S}')):
            d = np.load(p)
            if 'gamma' in d: return np.abs(d['gamma']).ravel()[:NX]
    return None

rows = []
for f in sorted(glob.glob(os.path.join(ML, 'pair_*.npz'))):
    S = os.path.basename(f)[5:-4]
    d = np.load(f)
    r = d['r'].astype('f8'); u = d['u_nl'].astype('f8')
    H = np.asarray(d['H'], 'f8').ravel()
    zz = np.asarray(d['z'], 'f8').reshape(NX, NZ)[0]
    dz = abs(zz[1]-zz[0])
    rr = np.sqrt((r**2).mean(0)); uu = np.sqrt((u**2).mean(0))
    kb = np.clip((H/dz-0.5).astype(int), 0, NZ-1)
    wet = np.zeros((NX, NZ), bool)
    for i in range(NX): wet[i, :kb[i]+1] = True
    g = gamma_of(S)
    if g is None or len(g) != NX: continue
    xrel = np.tile((np.arange(NX)/(NX-1))[:, None], (1, NZ))
    zrel = np.where(wet, -zz[None, :]/np.maximum(H[:, None], 1), np.nan)
    slope = np.abs(np.gradient(H))/(np.abs(np.asarray(d['x_km'], 'f8')[1]-np.asarray(d['x_km'], 'f8')[0])*1000)
    sl = np.tile(np.log10(np.maximum(slope, 1e-4))[:, None], (1, NZ))
    gg = np.tile(np.log10(np.maximum(g, 1e-3))[:, None], (1, NZ))
    hh = np.tile((H/1000)[:, None], (1, NZ))
    X = np.stack([xrel, zrel, sl, gg, hh], -1)
    y = (rr > 0.6*uu).astype(int)
    m = wet & np.isfinite(X).all(-1) & np.isfinite(rr) & np.isfinite(uu)
    rows.append(dict(S=S, X=X[m], y=y[m], rr=rr[m], uu=uu[m], g=g, wet=wet, rr2=rr, uu2=uu))
    rho = spearmanr(rr[m], np.tile(np.log10(np.maximum(g, 1e-3))[:, None], (1, NZ))[m])[0]
    print(f'{S:10s} 强非线性格点占比 {100*y[m].mean():5.1f}%  Spearman(|r|, log gamma)={rho:+.2f}')

print('\n--- 留一断面随机森林 ---')
aucs, imps = [], []
for i, te in enumerate(rows):
    tr = [r for j, r in enumerate(rows) if j != i]
    Xtr = np.concatenate([r['X'] for r in tr]); ytr = np.concatenate([r['y'] for r in tr])
    rf = RandomForestClassifier(n_estimators=200, min_samples_leaf=5, n_jobs=-1, random_state=0)
    rf.fit(Xtr, ytr)
    p = rf.predict_proba(te['X'])[:, 1]
    try: a = roc_auc_score(te['y'], p)
    except Exception: a = np.nan
    aucs.append(a); imps.append(rf.feature_importances_)
    print(f'  留出 {te["S"]:10s} AUC={a:.3f}  正样本 {te["y"].sum()}')
print('AUC 中位 %.3f  均值 %.3f' % (np.nanmedian(aucs), np.nanmean(aucs)))
names = ['x/L', 'z/H', '坡度', 'γ', '水深']
imp = np.mean(imps, 0)
print('特征重要性:', ', '.join(f'{n}={v:.2f}' for n, v in zip(names, imp)))
