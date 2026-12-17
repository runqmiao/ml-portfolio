# 路线 A pilot 记录：PINN 解二维 M2 内潮频域边值问题（S7 断面）

日期：2026-12-17　目录：`new/pinn-freq-tide/`

## 1. 问题设定

- 断面：MITgcm 陆坡算例 S7。网格 83×200（NX=83, NZ=200），dx=2114.5 m，dz=6.792 m，x∈[1.06, 174.45] km（L=173.39 km），H∈[652.06, 1338.07] m，湿点 10358 个。
- 频率：M2，ω = 2π/44712 = 1.405257e-4 s⁻¹。
- 方程（线性 Boussinesq、f=0、二维 x–z、时间谐波 e^{−iωt}，流函数 ψ：u=−ψ_z，w=ψ_x）：

  ψ_zz + (1 − N²/ω²)·ψ_xx = 0

  无量纲 X=(x−x0)/L∈[0,1]，Z=z/Hmax∈[−1,0]：

  (1 − N²/ω²)(Hmax/L)²·ψ_XX + ψ_ZZ = 0，　(Hmax/L)² = 6.13e-5

- 边界：z=0 与 z=−H(x) 上 ψ=0；x=0：ψ=φ1(z)（H[0] 处局地模态 1，max=1）；x=L：一阶辐射 ∂xψ = i·k1out·ψ（k1out=8.814e-5，λ=71.3 km）。k1(第 0 列)=8.355e-5（λ=75.2 km）。
- N²(z) 全 200 层都大于 ω²（N²max=7.46e-4）⇒ 方程在 z 方向是双曲型（z 可当“时间”），这是后面一切困难的根源。

说明：`mitgcm-slope/sec_S7_lin` 的 U 是多频的（FFT 主峰 12.5/16.7/25 h，单个 M2 谐波只解释 ~0.6 方差），不能当单频靶子；所以 pilot 不依赖 MITgcm 数据，改用自洽的频域 BVP + 稀疏 FD 参考解。

## 2. 参考解（稀疏 FD）

| 脚本 | x=L 边界 | 未知数 | 方程残差 | \|ψ\|max | 备注 |
|---|---|---|---|---|---|
| `01_fd_reference.py` | 固壁 ψ=0 | 10120 | 9.4e-14 | 3.286 | 驻波型干涉 |
| `01b_fd_radiation.py` | 一阶辐射 | ~10225 | 1.26e-13 | 2.915 | rms 0.873 |

输出：`results/fd_reference_S7.npz`、`results/fd_rad_S7.npz`（含 psi, xc, zc, H, wet, kbot, n2, phi, om, k1out, dx, dz）。

## 3. PINN 尝试一览（M3 Pro，MPS，torch 2.15）

公共设置：Fourier features（X 取 1..kx、Z 取 1..kz 的 sin/cos）+ 3×128 Tanh MLP；硬 mask ψ = Z(Z+h(X))·NN 保证 z=0 与 z=−H 的 ψ=0；Adam + cosine。

| 脚本 / 设置 | 步数 | relL2 vs 参考解 | 现象 |
|---|---|---|---|
| `02_pinn_solver.py` 实值、全 Dirichlet、wb=100 | 6000 | 1.047 → 1.482 | pde 0.036、bc 4.5e-4 很小，但场跟 FD 对不上（corr −0.04）：收敛到错误解 |
| `02b_pinn_complex.py` 复振幅 (a,b) + 辐射边界 | 2000 | 1.0003 → 1.0526 | 不收敛，pde 停在 ~0.6（|pred|max 1.68） |
| `03_sanity_flat.py` 平板等深 + 常 N² 解析解（无相位因子） | 1500 | 0.9879 → 0.9519 | 连解析解也学不出 ⇒ 不是地形的问题 |
| `04_pinn_envelope.py --flat` 平板 + WKB 相位因子化 | 1500 | 1.0038 → 0.2004 → 0.2111 | 相位因子化有效：0.95 → 0.21 |
| `04_pinn_envelope.py` S7 相位包络 | 4000 | 1.0001 → 0.736 → 0.7783 | 有改善，仍不收敛；复相关 0.65，|pred|max 1.84（FD 2.91） |

平板解析解：ψ = sin(π(Z+1))·e^{i·k1·L·X}，N²=4e-4 时 k1=1.6497e-5，k1L=2.86。
相位包络的写法：ψ = e^{iθ(X)}·mask·(u+iv)，θ'(X)=L·k1(x)，k1(x) 由每列局地 Sturm–Liouville 特征值给出；θ 端点 14.79 rad。

## 4. 诊断

1. **双曲型 BVP 的残差没有区分度**。N²>ω² 时 z 是类时方向，残差小量不意味着解对：6000 步时 pde 0.036、bc 4.5e-4，relL2 却 1.48。PINN 的均方残差损失对这类问题是“近视”的。
2. **平板 sanity 也失败（0.95）**，所以先别怪地形 / 网格，得先解决优化本身。
3. **相位因子化确实能把解变“慢”**。对 FD 解得模态 1 系数 a1(x) 后乘 e^{−iθ}：|a1| 只在均值 ±15% 内缓变，arg a1 总变化 0.27 rad。相位包络把平板 relL2 从 0.95 拉到 0.21，S7 从 1.0 拉到 0.74。
4. **但 S7 仍停在 0.78**：loss 从 2.18 降到 1.19 的同时 relL2 从 0.75 升到 0.78 —— 残差更小的解越来越偏离 FD 解。
5. 数值层面：残差里两项量级 ~π²·ψ 且对精确解精确抵消（大数相减），Adam 在 relL2~0.2 以后推不动。

## 5. 结论与下一步

- 路线 A pilot 到此：频域内潮 BVP 的 PINN 没跑通，最好 relL2 0.78，离可用（<0.05）还远。
- 若继续 A：a) 改良态设定（加 Rayleigh 阻尼/黏性 → 复频率，方程椭圆化；或 z 当时间做 causal/marching 训练）；b) 换弱形式（VPINN）损失；c) 混合方案（FD 提供粗解/去奇异）。
- 路线 C（复现 2506.14236 的 KdV 内孤立波 PINN）：一维、时间演化、有解析孤立波，预期容易出正结果。路线 B（PINO / 粗场→细场）接现有 SCHISM 数据。

## 6. 文件

```
pinn-freq-tide/
  01_fd_reference.py         FD 参考解（全 Dirichlet）
  01b_fd_radiation.py        FD 参考解（辐射边界）
  02_pinn_solver.py          实值 PINN（全 Dirichlet）
  02b_pinn_complex.py        复振幅 PINN（辐射边界）
  03_sanity_flat.py          平板解析解 sanity（无相位）
  04_pinn_envelope.py        相位包络 PINN（--flat 走平板）
  05_plot_pilot_summary.py   汇总图
  results/                   fd_*.npz, pinn_*.npz, pinn_env_s7.log
  docs/fig_routeA_pilot.png  汇总图（2×3）
```