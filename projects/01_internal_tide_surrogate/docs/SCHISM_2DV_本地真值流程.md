# SCHISM 本地 2DV 内潮算例 —— 为 CELT 残差网络提供 (x,z,t) 真值场

> 目的：给 `celt-residual-nn` 项目补上一个**物理自洽的三维场**，让残差网络有东西可学；
> 而不是只用解析合成真值（那种做法已在 `docs/压力测试_方法失效边界.md` 里跑过一遍）。
>
> 边界与局限：SCHISM 也是模型。产出只能叫**非线性数值解参照（numerical reference）**，
> 论文里绝不能写 truth / observation。

---

## 0. 为什么最终走"本地 SCHISM"，而不是 LLC4320

2026-11-23 实测结论（三条，均可复现）：

| 尝试 | 结果 | 证据 |
|---|---|---|
| `data.nas.nasa.gov/ecco/llc_4320/` 门户 | 可连通，目录只有 `grid/`、`compressed/`、`regions/` 三个子目录 | HTTP 200，页面 18–25 KB |
| `grid/DRF.data` 等网格文件 | **可以下载**，支持 Range 分段 | HTTP 200 + `content-length: 360` |
| U/V 三维流速场 | **顶层目录不存在**，`compressed/` 只有 `hFacC/…bits` 网格压缩件，分页参数无效 | `MITgcm/U.0000000001.data`、`U.0000000001.data` 均 500；`?start=10`、`?page=2` 无变化 |
| `llcreader` 包 | PyPI 无、conda-forge 无、GitHub 超时/需认证 | 三种装法全失败 |

补充一条**时间上的硬伤**：LLC4320 覆盖 2011-09 ~ 2012-11，而 TJ-A1 锚系观测是 **2015-01**，
两者不重叠 → 即使拿到也只能当统计意义参照，无法和 ADCP 逐时比对。

结论：**放弃联网找场，转本地跑**。本机已有地形与 N²（`section_..._results.npz`），
这是建 2DV 网格最贵的两块输入，等于省掉一半工作量。

---

## 1. 可行性核查（真实数值，非估计）

| 项 | 实测 |
|---|---|
| CPU / 内存 | 11 核 / 18 GB |
| 编译器 | **无 gfortran、无 brew**；`gcc` 是 Xcode 的 clang |
| 现有 SCHISM 二进制 | `file` 判定为 **ELF x86-64 Linux**（超算编的），macOS 不能跑 |
| 现有算例能否顶替 | `新建文件夹/21tide` 是 `ibtp = 0`（无温盐=正压二维），**没有内潮**，不能当参照 |
| 可用工具链 | conda-forge 有 `gfortran_osx-arm64 16.2.0` + `netcdf-fortran 4.6.4` → **可本地编** |

算力估算（前面给过的口径，保留）：2DV 窄条 250 km × 4 km、dx 500 m、垂向 50 层 ≈ 20 万自由度，
dt 60 s、10 个潮周期 = 7 440 步 → **约 0.5–2 h/轮**。瓶颈是配置不是算力。

---

## 2. 五步流程

### Step A｜装工具链 + 编译
```bash
conda create -y -n schism -c conda-forge \
    gfortran_osx-arm64 cmake netcdf-fortran netcdf-c
conda activate schism

cd ~/mrq/mrqq/SCHISM/schism-master
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release -DUSE_MPI=OFF
cmake --build build -j8
ls build/bin/          # 期望看到 pschism
```
> `USE_MPI=OFF` 是必须的：本机单机跑，MPI 只会引入 libmpi 找不到的麻烦。
> 若 cmake 报找不到 netcdf，手动指定 `-DNetCDF_DIR=$CONDA_PREFIX`。

### Step B｜2DV 网格（沿真实断面）
输入就是现成的：
- `x_out`：0 → 250.2 km（1024 点）
- `H_profile`：**554.7 → 3149 m**（真实断面水深）
- 断面方位角 **108.9°**（TJ-A1 在断面第 621 列，H = 2008 m）

做法：把 1024 点抽稀到 **dx = 500 m**（≈500 个节点），y 方向拉 4 个单元（4 km 宽），
用 `hgrid.gr3` 格式（首行 `ne nn`，接着 ne 行单元、再 nn 行节点 `id x y depth`）。
> 抽稀要沿弧长等距，不要按索引等距 —— 原断面经纬度是等分点，纬度变化会让实际间距不均匀。

### Step C｜垂向分层（N² 直接搬）
`N2_interpolated_values` 形状 **(800, 1024)**，范围 **3.7e-7 ~ 5.66e-4 s⁻²**（N 最大约 0.024 s⁻¹）。
直接按层插到 50 个 z 层上，写成 SCHISM 的初始温盐剖面（`TEM_3D.th.nc` / `SAL_3D.th.nc` 或
`ts.ic`）。**这一步是全套流程里唯一"白送"的**——不用再找 CTD，N² 已经是观测反演过的。
> 温度用 T(z) 由 N² 积分的单指数近似即可；盐度设常数 34.5 让密度梯度由温度承担，
> 这一步只是为了造出稳定的层结，不追求温盐精度。

### Step D｜开边界潮汐
断面两端各一个开边界（外海端给 M2/S2，近岸端给辐射/无反射）。
- 推荐用 **pyschism** 生成 `bctides.in`（手写格式极容易错一列就整段失效）
- 分潮振幅取南海北部陆坡常用值（M2 ≈ 0.10–0.15 m），相位可以设 0（只做相对比较）
- 用 TPXO 也可以，但本地没装 `pyTMD`，先用解析常数分潮更省事

### Step E｜跑 + 后处理 + 造残差
1. `param.nml` 关键项：`ibtp = 1`（**必须开温盐，否则没有内潮**）、`dt = 60`、`rnday = 15`
   （10 个 M2 周期 ≈ 12.4 天，留 2 天 spin-up）
   > 注意：现有 `21tide` 算例是 `ibtp = 0`、`rnday = 30`、`dt = 180`，是正压实验，不能照抄。
2. 输出 `out2d.nc` + `zcor` + `horizontalVelX/Y`（垂向每层）
3. 后处理**直接复用** `验证/adcp_正式处理/adcp_正确处理.py` 里的调和分析函数
   （5 分潮联合 LSQ；只拟合 M2 会让 S2/N2 漏进来把振幅虚高，实测 0.020 vs 0.012）
4. 真值场重建：`u_ref(x,z,t) = Σ A_i(x,z) cos(ω_i t − φ_i(x,z))`
5. 残差标签：`u_res = u_ref − u_CELT(x,z)`，CELT 侧直接读
   `section_..._results.npz` 的 `u`（注意 **`u` 方向是 (x=1024, z=800)**，别转置错）

---

## 3. 三条验收判据（不达标就别往下做）

1. **Rayleigh**：M2/S2 需 354.4 h（15 天刚好够，余量 30 h）；M2/N2 需 661.3 h（**不够**，
   所以只报 M2、S2、K1、O1，不许报 N2）
2. **能量一致性**：内潮能量应集中在断面中部陆坡（H ≈ 1000–2500 m），
   若出现在深水平底段 → 边界强迫或层结设错
3. **量级锚定**：先用 ADCP 标定过的 s = 0.066 反推 CELT 在该列的振幅（0.0126 m/s），
   SCHISM 的 M2 振幅若与它差 1 个量级以上，说明要么 A0 设错要么边界振幅设错

---

## 4. 与已有工作的接口

| 已有产物 | 在 SCHISM 流程里的角色 |
|---|---|
| `section_..._results.npz`（`H_profile`、`N2`、`u`） | 网格地形 + 层结 + 被减去的线性解 |
| `验证/adcp_正式处理/标定与17层.csv` | 量级锚定（s = 0.066） |
| `验证/adcp_正式处理/结论.json` | Rayleigh 判据与调和分析参数 |
| `docs/压力测试_方法失效边界.md` | 合成真值下的先验结论，用来对照"换成数值解会不会不一样" |

---

## 5. 已知坑

- **`ibtp = 0` 是最常见的坑**：跑出来的场只有正压潮，残差网络会学到 0。
- 手写 `bctides.in` / `vgrid.in` 格式极易错（行首注释、nope/tern 计数、层数声明），
  用 pyschism 或 `schism-master/mk/` 里的生成工具。
- `hgrid.gr3` 解析别用"单行表头"假设：首行是 `ne nn`，随后是两种长度不同的块，
  按固定行数读会 `IndexError`（已踩过）。
- 输出目录名不是 `outputs/`，SCHISM 默认 `outputs/`，但本机历史算例里有 `outputs1/`、`outputshalf/`，
  跑之前确认 `param.nml` 里的 `outputs` 设置。
- macOS 的 BSD `sed` 要 `sed -i ''`，写脚本改 `param.nml` 时注意。

---

## 6. 下一步（按顺序，可断点续做）

- [ ] A 装环境 → 编译出 `pschism`（**进行中**）
- [ ] B 生成 500 m 抽稀的 2DV `hgrid.gr3`，核对面积/水深范围与 `H_profile` 一致
- [ ] C 生成 50 层 `vgrid.in` + 初始温盐
- [ ] D 生成 `bctides.in`（M2/S2）
- [ ] E 跑 15 天，出 `out2d.nc`，画 M2 振幅断面图与 CELT 对比
- [ ] F 造 `u_res` 标签，接入 `celt-residual-nn` 训练

---

## 7. 踩坑实录（2026-11-24 实测，全部已定位到源码行）

这一节是本次真正花时间的地方，抄社区教程大概率撞同样的墙。

1. **`hgrid.gr3` 不是通用格式**。源码 `Hydro/grid_subs.F90:644` 是 `read(14,*); read(14,*) ne,np`——
   **第一行是标题（随便写），第二行才是 `ne nn`**；而且顺序是 **先 np 行节点、再 ne 行单元**。
2. **单元行必须带节点数**：`read(14,*) iegb,i34gb(iegb),(nmgb(k,iegb),k=1,i34gb(iegb))`，
   即格式为 `单元号 4 n1 n2 n3 n4`。少写这个 4 → 报 `Unknown type of element 1 1`；
   若整行按三角形读，则 `lhas_quad=F` 并报 `Hanging node`。
3. **边界段不是"段数+节点"，而是"节点总数"**：`read(14,*) nope`、`read(14,*) neta`（neta = 开边界**节点总数**），
   然后每段 `nn` + nn 行节点号；再 `read(14,*) nland`、`read(14,*) nvel`（陆边界节点总数）+ 各段。
4. **`hgrid.ll` 是必读的**（`schism_init.F90:2307`，无条件是 `status='old'`），因为潮汐势要经纬度。
   只给 `hgrid.gr3` 会直接 `Cannot open file './hgrid.ll'`。
5. **`bctides.in` 每个开边界要写两套**：水位（`amp phase`）+ 流速（`u_amp u_pha v_amp v_pha`，4 个数）。
   只写水位 → 初始化阶段读流速段时 `End of file`。流速振幅可用浅水关系 `u = η·sqrt(g/H)` 从水位换算。
6. **`drag.gr3` 在 `nchi=0` 时必读**（`schism_init.F90:3087`）：标题 + `ne nn` + np 行 `id x y Cd`。
7. **`ihfskip` 必须是 `nspool` 的整数倍**，否则 `ABORT: ihfskip/nspool /= integer`。
8. **`pschism` 至少要 1 个命令行参数**（= scribe 数）。单机没有 `mpirun` 时只能给 `0`，
   但新 I/O 模式下 **nscribes=0 不产生任何 nc 输出** → 必须用 `-DOLDIO=ON` 重编，
   得到 `pschism_OLDIO_TVD-VL`，单进程自己写 `outputs/*.nc`。
9. **`outputs/` 目录若不存在**，SCHISM 连 `fatal.error` 都写不出来，只会报
   `Cannot open file './/outputs/fatal.error'`，把真正的错误信息吞掉。**先 `mkdir -p outputs`**。
10. **conda 的 gfortran 必须把 `$CONDA_PREFIX/bin` 放进 PATH**，否则驱动会 `execvp clang failed`
    （它靠同目录的 conda-clang 做汇编/链接）。C/C++ 用系统 `/usr/bin/clang(++)`，
    conda 没有 arm64 的 clang++，硬指会 `is not a full path to an existing compiler tool`。
11. **CMake 4.x 要加 `-DCMAKE_POLICY_VERSION_MINIMUM=3.5`**，否则老 `cmake_minimum_required` 直接被拒。
12. **输入文件里不要写行内注释**（`vgrid.in` 首行 `2 !ivcor (2: SZ)` → Fortran list-directed read 会读坏，`ivcor` 变成 1，
    然后一路按 LSC² 走，`ts.ic` 的坐标语义全错，最后报 `node depth too big for ts.ic`）。
13. **`ts.ic` 的 z 是"0 = 表面、负值向下"**（`znl` 同一套坐标）。首层必须 ≤ −最大水深（本例 −3149 m），
    否则 `schism_init.F90:4485` 的 `znl(kbp) < z_r(1)` 立刻 abort。写成 σ(−1→0) 或"离底高度"都会挂。
14. **变水深断面必须用 `ics=2`（经纬度 + σ）**，否则 `ts.ic` 单一剖面在浅端越界。
    `ics=2` 时 `hgrid.gr3` 与 `hgrid.ll` 内容相同（都是经纬度）。
15. 单机跑 `pschism 0` 的实际速度：本例 432 000 步（dt=3 s、15 天）约 **16 步/s ≈ 7–8 小时**，
   输出每 1200 步（1 小时）一个 `schout_<rank>_<frame>.nc`。
