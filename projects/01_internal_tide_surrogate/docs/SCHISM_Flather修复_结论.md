# SCHISM 2DV 内潮算例：Flather 边界修复记录

> 算例目录：`schism_2dv/`　二进制：`SCHISM/schism-master/build_oldio/bin/pschism_OLDIO_TVD-VL`  
> 图：`schism_2dv/诊断_Flather修复对照.png`　脚本：`scripts/06_make_uv3D_th.py`、`scripts/20_plot_flather_fix.py`

## 1. 结论先说

**边界修好了，而且跑出了斜压信号。**

- 旧配置 `ifltype=0`：1 天内 max|u| 由 0.99 冲到 **5.29 m/s**，域平均水位**单调**从 −0.88 漂到 +1.31 m（质量泵动；单宽输运 24 h 内 24 → 10,106 m²/s）。把 `Cd` 从 0.0025 加到 0.02 完全无效（峰值 5.291 vs 5.294）——问题不在摩阻。
- 新配置 `ifltype=4`（Flather）：连续跑 **1.54 天**（37 帧），max|u| 全程 ≤ **0.78 m/s**（0.25–0.6 区间振荡），域平均水位在 **+0.58 / −0.55 m** 之间正常振荡、**无漂移**。
- 末帧（1.54 天）node 400：表层 |u| = 0.184 m/s、底层 ≈ 0（底摩擦），逐节点垂向标准差 0.025（对比 |u| 均值 0.021）→ **斜压结构已经建立**，量级与 CELT 线性解的近底 0.19 m/s 可比。

所以"能不能跑"这一关过了；剩下的是"跑出来能不能用来标定 α(x)"，那是下一关（见第 4 节）。

## 2. 根因链（三层，逐层剥出来的）

| 层 | 现象 | 根因 | 确认手段 |
|---|---|---|---|
| ① `ABORT: MISC: time_series in uv3D.th.nc` | `nf90_get_var` 返回非零 | 变量实际维度顺序是 `(time, nOpenBndNodes, nLevels, nComponents)`，SCHISM 按 `(nComponents, nLevels, nOpenBndNodes, time)` 读，`count=(2,50,2,1)` 第 2 维要 50 个而该维只有 2 个 → 越界 | 用 Fortran 探针（gfortran + 本机 netcdf-fortran）直接调 `nf90_get_var`，得到 **−57 = Start+count exceeds dimension bound**；`nf90_inquire_variable` 打出真实 dimid 序列 |
| ② 改 f8 仍报同一错 | 精度猜测是错的 | `src/Core/schism_glbl.F90:386` 明确 `real(4),save,allocatable :: ath2(...)`，`floatout` 也是 `real` → 必须 **float32**；f8 反而制造类型不匹配 | 读声明；改回 f4 后错误信息不变，证明不是类型问题 |
| ③ 维度顺序"写对了"还报错 | 本机 `netCDF4-python` 写出的维度顺序，`netcdf-fortran` 读入时是**反的** | 实测同一文件：python 侧 `dims=[nComponents, nLevels, nOpenBndNodes, time]`；Fortran 侧得到 `(time=362, nOpenBndNodes=2, nLevels=50, nComponents=2)`；NETCDF4(HDF5) 与 NETCDF3 两种格式都一样 | 两边分别 dump 维度序列对比；两种格式各试一次 |

**最终写法**（`scripts/06_make_uv3D_th.py` 已固化）：

```python
ds = nc.Dataset(path, "w", format="NETCDF3_64BIT_OFFSET")   # 经典 CDF，OLDIO 构建更稳
ds.createDimension("nComponents", 2); ds.createDimension("nLevels", 50)
ds.createDimension("nOpenBndNodes", 2); ds.createDimension("time", NT)   # 定长，不用 unlimited
# 关键：声明顺序反写，Fortran 侧才等于 SCHISM 期望的 (comp, level, node, time)
ds.createVariable("time_series", "f4", ("time","nOpenBndNodes","nLevels","nComponents"))
```

`time_step` / `time` 也是 f4（`ath2` 与 `floatout` 都是 real(4)），单位秒。改完后 `bctides.in` 用 `2 3 4 0 0`（Flather），`param.nml` 用 `rnday=2`、`dramp=0`。

## 3. 修好之后的实测

| 时间(天) | 0.04 | 0.38 | 0.75 | 1.08 | 1.42 | 1.54 |
|---|---|---|---|---|---|---|
| 全域 max\|u\| (m/s) | 0.359 | 0.586 | 0.401 | 0.354 | 0.468 | 0.586 |
| 域平均水位 (m) | +0.118 | +0.329 | −0.285 | +0.130 | +0.264 | −0.220 |
| 域内水位振幅 (max−min, m) | 0.079 | 0.091 | 0.055 | 0.049 | 0.090 | — |

全程 max|u| 峰值 0.782（第 3 小时），有界、无指数增长；水位在 ±0.6 m 内振荡（bctides 里 M2 振幅 0.986 m、Q1 0.052 m，`opt=1` 单位米），无单向漂移。

边界处的表层 |u|：旧算例沿断面出现 1.1–4.7 m/s 的台阶（数值发散前兆），修复后 0.02–0.5 m/s；垂向切变从旧算例的 4.1 m/s 降到 0.1 m/s 以内。

**层序提醒**：`zcor` 的 level 0 是**海底**（−3042 m），level 49 是**海面**（−0.23 m）。底层 |u| 恒为 0 是底摩擦/无滑移，不是"没流"。这一点我第一次判读时搞反过，已改。

## 4. 下一步（按性价比排序，不是瞎调）

1. **先算一次干净的 2 天**（现在跑到 1.54 天被我手动停掉，为的是别占机器；`outputs/` 与 `outputs_v6_flather_ok_running/` 已留档）。2 天 = 3.9 个 M2 周期，够看第一斜压模态是否稳定、够算沿程衰减。
2. **给 u_bc**：Flather 的形式是 `u = u_bc + sqrt(g/H)(η_model − η_bc)`，现在 `u_bc=0`，边界只留辐射项。要控制入射能量，最便宜的做法是用同一网格先跑一个正压解取边界垂向平均 u；规范做法是引 TPXO/FES 的 M2 流速（本机没有外部数据）。
3. **双侧开口**：现在 `nope=1`（单侧开边界 + 三面墙），本质是"填充-排出"型响应，不利于内潮自由传播；断面算例理想是进出口两端都开，或至少加海绵层。
4. **算力前提**：500 单元 × 50 层，`dx=500 m, sqrt(gH)≈171 m/s → Δt≤2.9 s`，现在 dt=3 s 已经贴着 CFL。要跑 5 个周期以上必须降 CFL（粗化网格或隐式），否则单次 2 天算例就是小时级——本次实测约 1.5 天模型时间用了 1 小时墙钟（含 IO）。

## 5. 边界与局限

- **能跑 ≠ 能标定**。这 1.54 天只证明数值稳定 + 斜压结构出现；样本只有 3.9 个 M2 周期不到 + 单断面几何，**不能**拿它做 α(x) 的物理标定，也**不能**当"非线性真值"训练残差网络。
- 本次**没有**算修复后的单宽输运积分（旧算例的 10,106 m²/s 是旧配置的数字），质量守恒需要在更长算例上单独核。
- 二进制是 `build_oldio`，与仓库当前 `src/` 不完全一致（按源码推调用栈时出现过 `itag=2` 找不到调用点的矛盾），所以**结论一律以实测为准，不以源码推断为准**。
- 我手动停掉了进程（`kill -9 53520`），不是程序自己崩的；`outputs/` 末帧完整可读（37/38 帧，最后 1 帧因中断写入损坏）。
