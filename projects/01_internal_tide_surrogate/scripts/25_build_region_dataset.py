#!/usr/bin/env python3
"""把 HRET / 地形 / GLORYS 层结 合成 0.05° 区域特征表"""
import numpy as np, json, os
P = "/Users/miaorunqiao/mrq/mrqq/haixing/Linear_Internal_Wave_model/new/celt-residual-nn"
d = f"{P}/data/real/scs_public"
h = np.load(f"{d}/hret_scs_subset.npz"); b = np.load(f"{d}/bathy_scs_005.npz"); s = np.load(f"{d}/strat_glorys_2016_08.npz")
lat, lon = h['lat'], h['lon']
H = -b['H']; slope = b['slope']
OM = 1.405189028e-4
def nearest(src_lat, src_lon, tgt_lat, tgt_lon):
    j = np.abs(src_lat[None,:] - tgt_lat[:,None]).argmin(axis=1)
    i = np.abs(src_lon[None,:] - tgt_lon[:,None]).argmin(axis=1)
    return np.ix_(j, i)
ii, jj = nearest(s['lat'], s['lon'], lat, lon)
c1 = s['c1'][ii, jj].astype('f8'); Nb = s['Nb'][ii, jj].astype('f8')
f = 2*7.2921e-5*np.sin(np.deg2rad(lat))[:,None]*np.ones((1,len(lon)))
# 临界性：γ = s / s_crit, s_crit = sqrt((ω²-f²)/(N²-ω²))
with np.errstate(invalid='ignore', divide='ignore'):
    sc = np.sqrt(np.maximum(OM**2 - f**2, 0) / np.maximum(Nb**2 - OM**2, 1e-12))
    gam = slope / sc
ocean = (H > 0) & np.isfinite(h['M2_amp']) & np.isfinite(gam) & np.isfinite(c1)
amp = h['M2_amp']*1000.0
rows = dict(lat=lat, lon=lon, H=H, slope=slope, c1=c1, Nb=Nb, gamma=gam,
            M2_amp=amp, M2_phase=h['M2_phase'], quality=h['quality'], ocean=ocean)
np.savez_compressed(f"{d}/region_dataset.npz", **{k: v.astype('f4') for k,v in rows.items()})
sel = ocean & (amp > 0)
out = {}
for k, v in [('log_slope', np.log10(slope + 1e-6)), ('log_gamma', np.log10(np.maximum(gam, 1e-4))),
             ('H', H), ('c1', c1), ('Nb', Nb)]:
    out[f'r_{k}_amp'] = float(np.corrcoef(v[sel], amp[sel])[0, 1])
out['n_ocean'] = int(ocean.sum()); out['n_signal'] = int(sel.sum())
out['gamma_median'] = float(np.nanmedian(gam[sel]))
out['gamma_frac_supercritical'] = float(np.mean(gam[sel] > 1))
json.dump(out, open(f"{d}/region_dataset_stats.json", "w"), indent=1)
print(json.dumps(out, indent=1))
