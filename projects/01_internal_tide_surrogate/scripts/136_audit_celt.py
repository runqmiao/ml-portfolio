# -*- coding: utf-8 -*-
"""136_audit_celt.py —— CELT 结果统一审计：方向、入射项、反射项。

背景：CELT 的 A/B 哪一项是入射，取决于 (1) 断面哪端是深水、(2) 强迫设在 A0 还是 B0。
两者历史上被人为改过多次（notebook 里就有"深水在左"和"深水在右"两版），
所以不能靠文件名或记忆判断，必须每个文件实测。

判据：对 uA/uB 在振幅最大的一层做相位拟合。
      相位随 x 减小（斜率 < 0）→ 向浅端传播 → 入射
      相位随 x 增大（斜率 > 0）→ 向深端传播 → 反射

输出：data/celt_manifest.json
用法：136_audit_celt.py [--write]
"""
import os, sys, json, glob, argparse
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__)); PROJ = os.path.dirname(HERE)
NEW = os.path.dirname(PROJ)


def slope_along_x(field, x, z, H):
    """在振幅最大的深度层拟合相位斜率 (rad/km)。"""
    amp = np.abs(field)
    # 逐层统计，取振幅 90 分位最高的那层
    lay_amp = np.nanpercentile(np.where(z[None, :] <= H[:, None], amp, np.nan), 95, axis=0)
    lev = int(np.nanargmax(lay_amp))
    a = amp[:, lev]
    valid = np.isfinite(a) & (a > 0.3 * np.nanmax(a)) & (z[lev] <= H)
    if valid.sum() < 8:
        return np.nan, lev
    ph = np.unwrap(np.angle(field[valid, lev]))
    return float(np.polyfit(x[valid], ph, 1)[0]), lev


def audit(path):
    d = np.load(path)
    if "H_profile" not in d:
        return None
    H = d["H_profile"].astype(float)
    x = d["X_km"].astype(float) if "X_km" in d else np.arange(len(H), dtype=float)
    z = d["z_out"].astype(float)

    third = len(H) // 3
    left_deep = np.nanmean(H[:third]) > np.nanmean(H[-third:])
    orient = "左深右浅" if left_deep else "左浅右深"

    rec = dict(file=os.path.basename(path), orientation=orient,
               H_left=float(H[0]), H_right=float(H[-1]), n_x=int(len(H)))
    for key in ("uA", "uB"):
        if key not in d:
            continue
        s, lev = slope_along_x(d[key], x, z, H)
        rec[key + "_slope"] = None if np.isnan(s) else round(s, 4)
        rec[key + "_lev_m"] = float(z[lev]) if np.isfinite(lev) else None
    # 判读：负斜率=向浅传=入射
    sa, sb = rec.get("uA_slope"), rec.get("uB_slope")
    if sa is not None and sb is not None:
        if sa < 0 and sb > 0:
            rec["incident"], rec["reflected"] = "uA", "uB"
        elif sb < 0 and sa > 0:
            rec["incident"], rec["reflected"] = "uB", "uA"
        else:
            rec["incident"] = rec["reflected"] = "ambiguous"
    return rec


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--write", action="store_true")
    args = ap.parse_args()

    files = sorted(glob.glob(os.path.join(NEW, "R_results", "*_results.npz")))
    rows = []
    print("%-26s %-10s %-8s %-8s %-8s %-8s %s" %
          ("文件", "方向", "uA斜率", "uB斜率", "入射", "反射", "备注"))
    for f in files:
        try:
            r = audit(f)
        except Exception as e:
            print("%-26s 读失败: %s" % (os.path.basename(f), e)); continue
        if r is None:
            print("%-26s 无 H_profile" % os.path.basename(f)); continue
        rows.append(r)
        note = "" if r.get("incident") in ("uA", "uB") else "需人工"
        print("%-26s %-10s %-8s %-8s %-8s %-8s %s" % (
            r["file"], r["orientation"],
            r.get("uA_slope"), r.get("uB_slope"),
            r.get("incident"), r.get("reflected"), note))

    inc = {}
    for r in rows:
        inc.setdefault(str(r.get("incident")), []).append(r["file"])
    print("\n汇总：")
    for k, v in inc.items():
        print("  入射=%s : %d 个 %s" % (k, len(v), "" if k in ("uA", "uB") else v))

    if args.write:
        out = os.path.join(PROJ, "data", "celt_manifest.json")
        os.makedirs(os.path.dirname(out), exist_ok=True)
        json.dump(dict(cases=rows,
                       convention=dict(orientation="左浅右深(H[0]浅,H[-1]深)",
                                       incident_means="向浅端传播(相位斜率<0)",
                                       reflected_means="向深端传播(相位斜率>0)")),
                  open(out, "w"), ensure_ascii=False, indent=2)
        print("\n清单已写入", out)


if __name__ == "__main__":
    main()
