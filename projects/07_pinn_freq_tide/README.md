# PINN 解频域内潮边值问题（路线 A，进行中）

这个目录记录用 PINN 求解二维 M2 频域内潮边值问题的过程和当前状态。项目仍在推进，PINN 还没有在目标断面 S5 上收敛到可用精度（relL2 < 0.05）。文档里的数字是各轮实验的快照，后续实验会继续修改。

## 1. 问题设定

线性 Boussinesq、f = 0、二维 x–z、时间谐波 e^{−iωt}，流函数 ψ 满足（u = −ψ_z，w = ψ_x）：

    ψ_zz + (1 − N² / ω²) · ψ_xx = 0

M2 频率 ω = 2π / 44712 = 1.405257e-4 s⁻¹。无量纲化 X = (x − x0) / L ∈ [0, 1]、Z = z / Hmax ∈ [−1, 0] 后：

    (1 − N² / ω²) · (Hmax / L)² · ψ_XX + ψ_ZZ = 0

目标断面为 MITgcm 陆坡算例 S5：83 × 200 网格，dx = 2503.8 m，dz = 16.78 m，L = 205 km，H = 151–3340 m，湿点 11,278 个，N²max = 3.02e-4，全层 N² > ω²。边界条件为 z = 0 与 z = −H(x) 处 ψ = 0；x = 0 处给模态 1 的入射剖面 ψ = φ1(z)；x = L 处给一阶辐射条件 ∂xψ = i k1out ψ。

N² > ω² 使方程在 z 方向为双曲型，边值问题的残差损失没有强制收敛性，这是后续反复出现「残差小、解错」的根源。

## 2. 实验记录

### 2.1 初始尝试（S7 断面，无阻尼）

| 脚本 / 设置 | 步数 | relL2 vs FD 参考解 | 现象 |
|---|---|---|---|
| `02_pinn_solver.py`，实值，全 Dirichlet | 6,000 | 1.047 → 1.482 | pde 0.036、bc 4.5e-4 很小，corr −0.04 |
| `02b_pinn_complex.py`，复振幅 + 辐射边界 | 2,000 | 1.0003 → 1.0526 | 不收敛，pde 停在 0.6 |
| `03_sanity_flat.py`，平板解析解 | 1,500 | 0.988 → 0.952 | 平板也学不出来 |
| `04_pinn_envelope.py --flat`，相位包络 | 1,500 | 1.004 → 0.211 | 相位因子化有效 |
| `04_pinn_envelope.py`，S7 相位包络 | 4,000 | 1.000 → 0.778 | 仍不收敛 |

### 2.2 复频率阻尼 + 可微 mask（S5 断面）

把 ω 换成 ω̃ = ω(1 + i·eps)，eps = 0.1，系数变复数，方程变为椭圆型。平底解析解上 PINN 从 0.952 降到 0.039，第一次真正收敛。

换到 S5 断面后：

| 实验 | 步数 | relL2 |
|---|---|---|
| 阻尼，kx = 6，kz = 6 | 4,000 | 1.437 |
| 阻尼，kx = 12，kz = 24 | 4,000 | 1.332 |
| 阻尼 + 复 WKB 相位包络 | 4,000 | 0.839 |
| 阻尼 + 可微 mask（修 mask 求导 bug 后） | 4,000 | 0.758 |
| 阻尼 + 包络 + 可微 mask | 2,500 | 0.808 |

mask bug：`mask = Z·(Z + h(X))`。旧写法用 NumPy 预算出常数张量，autograd 漏掉 ∂_Z mask = 2Z + h 和 ∂_X mask = Z·h′(X)；平底时 h 为常数所以 06 能收敛，斜坡断面下残差是错的。改成在计算图内对 h(X) 做线性插值后，S5 的 relL2 开始单调下降。

### 2.3 第二轮与第三轮

| 尝试 | relL2 | 备注 |
|---|---|---|
| 15,000 步 schedule | 0.615 @4,000 步 | 之后 loss 掉但 relL2 反跳到 0.78 |
| σ = z/H(x) 地形追随坐标（`11`） | 0.864 @2,500 步 | 太慢，停 |
| 数据同化式：64 个 FD 点（0.57%），wd = 1 | 0.620 @6,000 步 | corr 0.83 |
| 同一批 64 点，wd = 10 | 0.570 @6,000 步 | |
| eps = 0.05 | 0.894 @3,000 步 | 更慢，停 |
| 归一化辐射 BC（`--normbc 1`） | 0.843 | 更差 |
| 监督点 64 → 564（5%），wd = 10 | **0.547** | 目前最好 |
| 边界权重 wb 100 → 1000 | 0.674 | loss 2.37 更低，relL2 更差 |
| 从 da64_wd10 续训 3,000 步，lr 2e-4 | 0.577 | loss 下降，relL2 上升 |
| 与 FD 离散一致的辐射 BC（`--bc1 disc`） | 0.577 | 轨迹与基线几乎重合 |

### 2.4 诊断

1. **相位对、幅值小**：da64_wd10 的逐列复相关在 0.98–0.999，幅值比从 0.9（列 5）掉到 0.3–0.5（列 15–50）、0.1（列 60+），沿 x 衰减过快。
2. **FD 真值自己不过关**：用 4 阶差分估计 FD 解的连续方程残差，列 3–69 的 rms 为 2.3（与 PINN 的 pde loss 3.45 同量级），列 ≥ 70 达到 rms 141，浅水段网格欠分辨并带格点噪声。FD 解在 X = 1 的连续辐射条件相对残差为 3.98，它满足的是离散 ghost 条件。
3. **loss 最小点不在 FD 解上**：按 PINN 的 loss（wb = 100）给 FD 真值打分约为 8400（pde 1721 + 100 × 67），PINN 自身收敛到 3.45 + 0.016。这解释了多次出现的「loss 降、relL2 升」。
4. **辐射 BC 被架空**：数据同化解在 x = L 处 |ψ| 已趋 0，辐射条件残差很小但没有约束力；平板算例中 |ψ| 到边界还有 0.75，辐射 BC 正常工作。

### 2.5 修正参考解（最新）

`15_fd_damped_refined.py` 在 x 向加密 4 倍（NX = 329，dx = 625.9 m），辐射边界 ghost 改为二阶精度的 exp(i k1out dx)：

| 网格 | 未知数 | 残差 | 最大幅值 |
|---|---|---|---|
| rf = 4（329 × 200） | 44,609 | 2.34e-14 | 0.994 |
| rf = 4, rz = 2（329 × 400） | 89,218 | 4.83e-14 | 0.994 |

`16_fit_sup.py` 用与 `08` 相同的网络结构直接监督拟合 rf = 4、rz = 2 的参考解，4,000 步后 relL2 为 0.0337，说明网络能表达这套参考解。用该权重给 `08` 做 warm start 的续训已经跑起来，前 1,500 步 PDE 项把 relL2 拉回 0.80。下一步要确认 PDE 约束和参考解之间的差异来自哪里，以及有没有必要继续用连续方程约束。

## 3. 文件

| 脚本 | 内容 |
|---|---|
| `01_fd_reference.py` / `01b_fd_radiation.py` | S7 断面的 FD 参考解（固壁 / 一阶辐射边界） |
| `02_pinn_solver.py` / `02b_pinn_complex.py` | 实值 / 复振幅 PINN（S7） |
| `03_sanity_flat.py` / `04_pinn_envelope.py` | 平板解析解 sanity check、复 WKB 相位包络 PINN |
| `05_plot_pilot_summary.py` | 汇总图 `docs/fig_routeA_pilot.png` |
| `06_pinn_damped_flat.py` | 复频率阻尼 PINN，平板解析解（relL2 0.039） |
| `07_fd_damped.py` | 复频率 FD 参考解（任意断面） |
| `08_pinn_damped.py` | 复频率 PINN（任意断面，可微 mask，支持稀疏监督点和续训） |
| `09_pinn_damped_envelope.py` | 复频率 + 复 WKB 相位包络 + 可微 mask |
| `10_plot_damped_attempts.py` | 汇总图 `docs/fig_damped_attempts.png` |
| `11_pinn_damped_sigma.py` | σ = z/H(x) 地形追随坐标 PINN |
| `12_plot_round2.py` | 第二轮汇总图 `docs/fig_damped_round2.png` |
| `13_diag_res.py` | 按列残差诊断 |
| `14_plot_round3.py` | 第三轮汇总图 `docs/fig_damped_round3.png` |
| `15_fd_damped_refined.py` | x 向 / z 向加密的复频率 FD 参考解 |
| `16_fit_sup.py` | 纯监督拟合参考解，检验网络表达能力并给 `08` 做 warm start |

记录文档：`docs/路线A_pilot_记录.md`（S7 初始尝试）、`docs/路线A_阻尼复频率_尝试记录.md`（S5 各轮记录与诊断）。

## 4. 数据与复现

`01`、`07`、`08`、`11`、`15` 等脚本读取 `../mitgcm-slope/sec_{断面}_lin/` 下的 MITgcm 网格与分层数据（`XC.001.001.data`、`RC.data`、`Depth.001.001.data`、`data` 里的 `Tref`）。这些算例文件不在仓库里，换机器运行时需要修改脚本里的 `MS` 路径。

典型运行顺序：

```bash
python 07_fd_damped.py --sec S5 --eps 0.1
python 08_pinn_damped.py --sec S5 --eps 0.1 --steps 4000 --device mps --tag pinn_damped_S5_e10
python 08_pinn_damped.py --sec S5 --eps 0.1 --steps 6000 --ndata 64 --wd 10 --device mps --tag pinn_damped_S5_e10_da64_wd10
python 15_fd_damped_refined.py --sec S5 --eps 0.1 --rf 4
```

依赖：PyTorch、NumPy、SciPy、Matplotlib。脚本把 `results/*.npz` 和 `results/*_model.pt` 写入 `results/`，权重和中间数组不入库，按命令重跑生成。

## 5. 当前状态

- 平底解析解 + 复频率阻尼：relL2 0.039，PINN 本身可以收敛。
- S5 断面：最好 relL2 0.547（564 个监督点，5% 数据），无监督 0.758；尚未达到可用精度。
- 已定位到参考解与连续方程不自洽的问题，修正的 4× 加密 FD 解已生成；纯监督拟合该参考解可以达到 relL2 0.0337。
- 从监督权重出发加 PDE 约束的续训仍在进行，结果尚未稳定。
- 还没有结论表明 PINN 能在该断面的频域 BVP 上达到和 FD 同量级精度。