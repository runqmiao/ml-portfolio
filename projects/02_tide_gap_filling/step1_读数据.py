# -*- coding: utf-8 -*-
"""
============================================================
Step 1：把 MATLAB 的 .mat 读成一张"干净的表"
============================================================

【这一步在整条流水线里的位置】
  原始文件(.mat) → 【本步】干净的时间序列表(CSV) → 造缺口 → 建模 → 评估
  如果这一步错了，后面全错，而且极难排查。所以第 1 步永远只干一件事：
  "把数据变成人能看懂的、时间轴明确的表，并且把可疑的地方全打印出来。"

【本步要掌握的知识点】
  1. scipy.io.loadmat 的返回结构（dict，每个变量一个 key，附带 __header__ 等元数据）
  2. MATLAB 的两种存储格式：v5（loadmat 直接读）/ v7.3（其实是 HDF5，要 h5py 读）
  3. .mat 里的矩阵形状是列优先，读进 numpy 后经常是 (1, N) 或 (N, 1)，要用 ravel() 压平
  4. "时间戳 6 列"这种老式存储（年/月/日/时/分/秒）怎么拼成 pandas 的 DatetimeIndex
  5. NaN 在海洋数据里的含义：缺测（not available），不是数值 0，不能当 0 用
  6. 为什么必须先检查"时间轴是否连续"——有重复时刻或跳步，后面的滑窗就全废

【这一步的验收标准】
  屏幕上能打印出：行数、起止时间、步长是否唯一、每个站的缺失点数与缺失段数，
  并且成功生成 数据/水位_主表_逐小时.csv
============================================================
"""

import numpy as np
import pandas as pd
import scipy.io as sio
from pathlib import Path

# ---------- 路径处理 ----------
# __file__ 是这个脚本自己的路径。用它的好处是：不管你在哪个目录下运行
# （比如在项目的上一级目录里双击运行），路径都不会错。
BASE = Path(__file__).resolve().parent          # .../LSTM补全_从0开始
ROOT = BASE.parent                              # .../硕士1/硕士1
MAT = ROOT / "case" / "tide" / "Water_level_records_Columbia_river.mat"
OUTDIR = BASE / "数据"
OUTDIR.mkdir(parents=True, exist_ok=True)


def 拼时间轴(astoria, 列名前缀=""):
    """
    知识点：为什么不能直接用 np.datetime64 数组？
      MATLAB 老数据经常把时间拆成 6 列存（因为早年 MATLAB 没有 datetime 类型）。
      正确做法是用 pandas 的 to_datetime，把 6 列组成 DataFrame 再一次性转换：
      它内部会做进位、闰年、月末这些校验，比手算靠谱得多。

    注意：这里 6 列必须是整数。如果从 float 直接转，会出现 2003.0000001 这种
    浮点误差导致 to_datetime 报错，所以先 astype(int)。
    """
    六列 = pd.DataFrame({
        "year":   astoria[:, 0].astype(int),
        "month":  astoria[:, 1].astype(int),
        "day":    astoria[:, 2].astype(int),
        "hour":   astoria[:, 3].astype(int),
        "minute": astoria[:, 4].astype(int),
        "second": astoria[:, 5].astype(int),
    })
    return pd.to_datetime(六列), 六列


def 检查时间轴(t):
    """
    知识点：时间轴的"三查"
      查重复：同一时刻出现两次 → 滑窗会重复取样，评估偏高
      查步长：步长不一致 → 说明中间跳过了时刻（数据丢了但没标 NaN），
              这是最阴险的坑，因为你用 dropna 是查不出来的
      查首尾：确认起止时间和你理解的一致
    """
    print("\n===== 时间轴检查 =====")
    print(f"点数        : {len(t)}")
    print(f"起始        : {t.min()}")
    print(f"结束        : {t.max()}")
    print(f"是否严格递增: {t.is_monotonic_increasing}")
    print(f"重复时刻数  : {int(t.duplicated().sum())}")

    # 相邻时刻的差值，统计出现次数，看是否唯一
    步长 = pd.Series(np.diff(t.values).astype("timedelta64[s]").astype(int))
    print(f"步长取值分布: {步长.value_counts().head(5).to_dict()}  (单位：秒)")
    if 步长.nunique() == 1:
        print("结论        : 时间轴均匀无跳步 ✓")
    else:
        print(f"结论        : 存在 {步长.nunique()} 种步长，需人工确认!")


def 数缺失段(x):
    """
    知识点：为什么要数"段"而不是只数"点"
      同样缺 264 个小时，分散成 264 个孤立的点，和连成一段 264 小时的洞，
      对模型是完全不同的难度：
        - 孤立点：前后都有观测，插值就能补得很好
        - 连续段：越往中间信息越少，误差随时间增长
      所以"缺失段长度分布"是评估补全难度的核心指标。

    这段代码是纯 numpy 实现：找 NaN 的布尔数组，数连续 True 的长度。
    """
    isna = np.isnan(x)
    if not isna.any():
        return 0, []

    段长 = []
    计数 = 0
    for v in isna:
        if v:
            计数 += 1
        elif 计数:
            段长.append(计数)
            计数 = 0
    if 计数:
        段长.append(计数)
    return len(段长), 段长


def main():
    print("=" * 66)
    print("Step 1  读数据")
    print("=" * 66)

    # ---------- 1. 读 .mat ----------
    print(f"\n读取文件: {MAT.name}  ({MAT.stat().st_size / 1024:.0f} KB)")
    d = sio.loadmat(str(MAT))

    # 知识点：loadmat 返回的是一个普通 dict，里面的 key 就是 MATLAB 里的变量名，
    # 另外还有 __header__ / __version__ / __globals__ 这些元数据，遍历时要跳过。
    print("文件里的变量:")
    for k, v in d.items():
        if k.startswith("__"):
            continue
        print(f"  {k:<10} shape={getattr(v, 'shape', None)}  dtype={getattr(v, 'dtype', None)}")

    # ---------- 2. 拆出时间列和水位列 ----------
    # astoria 是 (61368, 7)：前 6 列是时间，第 7 列是水位
    ast = np.asarray(d["astoria"])
    t, _ = 拼时间轴(ast)
    检查时间轴(t)

    # 知识点：astoria 的第 7 列（索引 6）才是水位值。
    # 前面 6 列是时间，别把它们当成变量混进去——这是初学者最常见的错误。
    ast水 = ast[:, 6].astype(float)

    # ---------- 3. 把三个站组装成表 ----------
    # 知识点：Lview / Sthelen / van1 的 shape 是 (1, 61368)，是"行向量"。
    # 如果直接塞进 DataFrame，pandas 会当成 1 行 61368 列，报形状错误。
    # ravel() 把它压成一维（61368,），才能当成一列用。
    表 = pd.DataFrame({
        "Lview":   np.asarray(d["Lview"]).ravel().astype(float),
        "Sthelen": np.asarray(d["Sthelen"]).ravel().astype(float),
        "van1":    np.asarray(d["van1"]).ravel().astype(float),
        "Astoria": ast水,
    }, index=t)
    表.index.name = "time"

    # ---------- 4. 检查每个站 ----------
    print("\n===== 各站统计 =====")
    print(f"{'站点':<10}{'缺失点':>8}{'缺失率':>9}{'缺失段数':>9}{'最长段(h)':>11}"
          f"{'均值':>9}{'最小':>8}{'最大':>8}")
    for 站 in 表.columns:
        x = 表[站].values
        段数, 段长 = 数缺失段(x)
        最长 = max(段长) if 段长 else 0
        print(f"{站:<10}{int(np.isnan(x).sum()):>8}"
              f"{np.isnan(x).mean() * 100:>8.2f}%"
              f"{段数:>9}{最长:>11}"
              f"{np.nanmean(x):>9.3f}{np.nanmin(x):>8.3f}{np.nanmax(x):>8.3f}")

    # ---------- 5. Wauna 单独处理 ----------
    # 知识点：Wauna 只有 35064 点（4 年），而主表是 61368 点（7 年）。
    # 长度不一样说明它覆盖的时间段不同。这时候【千万不能】直接按行号对齐，
    # 否则会把 2007 年的水位当成 2003 年的。正确做法是单独存，等确认了
    # 它的起始时间再合并。这就是"宁可先不合并，也不要错误合并"。
    wauna = np.asarray(d["Wauna"]).ravel().astype(float)
    print(f"\nWauna 单独: {len(wauna)} 点 ≈ {len(wauna) / 8766:.1f} 年"
          f"（主表 {len(表)} 点 ≈ {len(表) / 8766:.1f} 年）")
    print("  → 长度不一致，时间起点未知，本步先单独保存，不并入主表")
    pd.DataFrame({"Wauna": wauna}).to_csv(OUTDIR / "水位_Wauna_单独_行号对齐.csv", index_label="row")

    # ---------- 6. 保存 ----------
    主表路径 = OUTDIR / "水位_主表_逐小时.csv"
    表.to_csv(主表路径)
    print(f"\n已保存: {主表路径.relative_to(ROOT)}")
    print(f"        行数 {len(表)}，列 {list(表.columns)}")

    # 顺带存一份 npy，后面脚本读起来比 CSV 快、也不会丢精度
    np.savez_compressed(OUTDIR / "水位_主表.npz",
                        time=t.values.astype("datetime64[s]"),
                        Lview=表["Lview"].values,
                        Sthelen=表["Sthelen"].values,
                        van1=表["van1"].values,
                        Astoria=表["Astoria"].values)
    print(f"已保存: {(OUTDIR / '水位_主表.npz').relative_to(ROOT)}")

    print("\n" + "=" * 66)
    print("Step 1 完成。下一步: step2_造缺口.py")
    print("=" * 66)


if __name__ == "__main__":
    main()
