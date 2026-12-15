# -*- coding: utf-8 -*-
"""23_celt_rerun.py —— 用不同垂向分辨率重跑 CELT，检查解是否收敛。

流程：读 R01_results.npz 的 H_profile / X_km / N2_interpolated_values
     → 重采样到指定层数 → 写 input_<nz>.mat
     → 由 MATLAB -batch 调 CELT.m
     → 读回 output_<nz>.mat 并比较 |u| / 模态相速

用法：python scripts/23_celt_rerun.py 600 1200
"""
import os, sys, subprocess, json
import numpy as np
from scipy.io import savemat, loadmat

HERE = os.path.dirname(os.path.abspath(__file__)); PROJ = os.path.dirname(HERE)
UP = os.path.dirname(PROJ)
NPZ = os.path.join(UP, "R_results", "R01_results.npz")
WORK = os.path.join(PROJ, "results", "celt_rerun")
os.makedirs(WORK, exist_ok=True)

MATLAB = "/Applications/MATLAB_R2023b.app/bin/matlab"
NUM_MODES = 10


def build_inputs(nz_new):
    d = np.load(NPZ)
    H = d["H_profile"].ravel()                 # (1024,)
    Xkm = d["X_km"].ravel()
    z_old = d["z_out"].ravel()                 # (1800,) 正深度
    N2_old = d["N2_interpolated_values"]        # (1800, 1024)
    x_old = d["x_out"].ravel()

    X0 = Xkm * 1000.0                           # m
    x_out = x_old.copy()                        # 输出 x 保持
    z_new = np.linspace(0, z_old.max(), nz_new)

    # N2 沿深度重采样到 z_new（每个 x 列单独插值）
    N2_new = np.zeros((nz_new, H.size))
    for j in range(H.size):
        col = N2_old[:, j]
        ok = np.isfinite(col)
        if ok.sum() < 5:
            N2_new[:, j] = 0.0
            continue
        N2_new[:, j] = np.interp(z_new, z_old[ok], col[ok], left=col[ok][0], right=0.0)
    N2_new = np.clip(N2_new, 0, None)

    A0 = np.zeros(NUM_MODES); A0[1] = 0.05
    B0 = np.zeros(NUM_MODES)

    p = os.path.join(WORK, "input_%d.mat" % nz_new)
    savemat(p, {"H0": H.reshape(-1, 1), "X0": X0.reshape(-1, 1),
                "N2": N2_new, "A0": A0.reshape(-1, 1), "B0": B0.reshape(-1, 1),
                "x_out": x_out.reshape(-1, 1), "z_out": z_new.reshape(-1, 1)},
            do_compression=True)
    print("wrote", p, "N2", N2_new.shape)
    return p, nz_new


def run_matlab(inp, nz_new, matlab_path):
    out = os.path.join(WORK, "output_%d.mat" % nz_new)
    m = f"""
addpath('{os.path.join(UP)}');
S = load('{inp}');
tic;
[u,p,h,A,B,c,k,uA,uB,pA,pB] = CELT(S.H0,S.X0,S.A0,S.B0,S.N2, ...
    2*pi/(12.4*3600), 0, 10e-3, S.x_out, S.z_out);
el = toc;
save('{out}','u','p','h','A','B','c','k','uA','uB','pA','pB','el','-v7');
fprintf('DONE nz=%d  %.1f s  max|u|=%.4g\\n', {nz_new}, el, max(abs(u(:))));
"""
    mfile = os.path.join(WORK, "run_%d.m" % nz_new)
    open(mfile, "w").write(m)
    print("matlab ...")
    r = subprocess.run([matlab_path, "-batch", "run('%s')" % mfile],
                       capture_output=True, text=True, timeout=3600)
    print((r.stdout or "")[-600:])
    if r.returncode != 0:
        print("STDERR", (r.stderr or "")[-800:])
    return out if os.path.exists(out) else None


if __name__ == "__main__":
    nzs = [int(a) for a in sys.argv[1:]] or [600]
    summary = []
    for nz in nzs:
        inp, _ = build_inputs(nz)
        out = run_matlab(inp, nz, MATLAB)
        if not out:
            print("分辨率 %d 失败" % nz); continue
        r = loadmat(out)
        U = np.abs(r["u"])
        summary.append({"nz": nz, "max_u": float(np.nanmax(U)),
                        "mean_u": float(np.nanmean(U)),
                        "elapsed_s": float(np.ravel(r["el"])[0]),
                        "c1_mean": float(np.nanmean(r["c"][1, :]))
                        if r["c"].shape[0] > 1 else None})
        print("nz=%d  max|u|=%.4f  mean=%.4f  %.0fs" %
              (nz, summary[-1]["max_u"], summary[-1]["mean_u"], summary[-1]["elapsed_s"]))
    with open(os.path.join(WORK, "summary.json"), "w") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)
    print(json.dumps(summary, ensure_ascii=False, indent=2))
