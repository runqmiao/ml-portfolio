#!/usr/bin/env python3
"""HRET 南海北部子区 + 地形 首轮诊断（四联图）"""
import numpy as np, matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
plt.rcParams.update({'font.size':10,'axes.linewidth':0.8,
                     'font.sans-serif':['Heiti SC','Songti SC','DejaVu Sans'],
                     'axes.unicode_minus':False})

P = "/Users/miaorunqiao/mrq/mrqq/haixing/Linear_Internal_Wave_model/new/celt-residual-nn"
d = f"{P}/data/real/scs_public"
h = np.load(f"{d}/hret_scs_subset.npz")
b = np.load(f"{d}/bathy_scs_005.npz")
lat, lon = h['lat'], h['lon']
amp = h['M2_amp'] * 1000.0            # mm
q = h['quality']
depth = -b['H']                        # 水深（正）
slope0 = b['slope']
from scipy.ndimage import median_filter
slope = median_filter(np.where(np.isfinite(slope0), slope0, 0), size=3)
land = depth < 0

ocean = (~land) & np.isfinite(amp)
print('海洋格点', int(ocean.sum()), '其中 amp>0', int((ocean & (amp > 0)).sum()))

fig, ax = plt.subplots(2, 2, figsize=(13, 9.5), constrained_layout=True)
cmap = 'YlGnBu'

A = ax[0, 0]
m = np.where(ocean, np.where(amp > 0, amp, np.nan), np.nan)
im = A.pcolormesh(lon, lat, m, cmap=cmap, vmin=0, vmax=np.nanpercentile(m, 99))
A.contour(lon, lat, depth, levels=[200, 2000], colors='0.35', linewidths=[0.6, 0.9])
A.set_title('A  HRET14 M2 内潮 SSH 振幅 (mm),  灰线 200/2000 m 等深')
fig.colorbar(im, ax=A, shrink=0.85)

B = ax[0, 1]
sb = np.where(ocean, slope, np.nan)
im = B.pcolormesh(lon, lat, sb, cmap='magma_r', vmin=0, vmax=np.nanpercentile(sb, 97))
B.contour(lon, lat, depth, levels=[200, 2000], colors='0.35', linewidths=[0.6, 0.9])
B.set_title('B  地形坡度 |∇H| （无量纲）')
fig.colorbar(im, ax=B, shrink=0.85)

C = ax[1, 0]
flat = ocean & (amp > 0) & np.isfinite(slope) & (depth > 0)
C.hexbin(np.log10(slope[flat] + 1e-5), amp[flat], gridsize=45, cmap='viridis', mincnt=1)
C.set_xlabel('log10(坡度)'); C.set_ylabel('M2 振幅 (mm)')
C.set_title('C  振幅 vs 坡度（分箱中位数）')
bins = np.logspace(-2.5, 0.2, 14)
idx = np.digitize(np.log10(slope[flat] + 1e-5), np.log10(bins))
med = [np.median(amp[flat][idx == i]) for i in range(1, len(bins)) if (idx == i).sum() > 30]
xs = [np.log10(bins[i - 1] + 1e-5) for i in range(1, len(bins)) if (idx == i).sum() > 30]
C.plot(xs, med, 'w-o', lw=2, ms=5, mfc='k')
r = np.corrcoef(np.log10(slope[flat] + 1e-5), amp[flat])[0, 1]
C.text(0.03, 0.06, f'r(log坡度, 振幅) = {r:+.2f}   n={flat.sum()}', transform=C.transAxes, fontsize=10, color='w',
       bbox=dict(fc='k', alpha=0.55, ec='none', pad=3))

D = ax[1, 1]
for lab, msk, c in [('深海 H>2000 m', ocean & (depth > 2000), 'tab:blue'),
                    ('陆坡 200–2000 m', ocean & (depth <= 2000) & (depth > 200), 'tab:orange'),
                    ('浅海 <200 m', ocean & (depth <= 200) & (depth > 0), 'tab:green')]:
    if msk.sum() > 0:
        D.hist(np.clip(amp[msk & (amp > 0)], 0, 120), bins=np.arange(0, 125, 2),
               histtype='step', lw=1.8, color=c, label=f'{lab} (n={int(msk.sum())})', density=True)
D.set_xlabel('M2 振幅 (mm)'); D.set_ylabel('频率密度'); D.legend(fontsize=9)
D.set_title('D  振幅分布按水深分组')

for a in (A, B):
    a.set_xlim(103, 124); a.set_ylim(8, 26)
    a.set_xlabel('经度 (°E)'); a.set_ylabel('纬度 (°N)')

fig.suptitle('南海北部 M2 内潮（HRET14, 1/20°）与地形 首轮对照', fontsize=14)
out = f"{P}/synthetic/region/HRET_南海北部_M2.png"
import os; os.makedirs(os.path.dirname(out), exist_ok=True)
fig.savefig(out, dpi=200, facecolor='w')
print('saved', out)
