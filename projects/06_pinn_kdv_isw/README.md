# PINN 复现：两层流体 KdV 内孤立波（正演与反演）

对应论文：Kang, Li, Tan, Wang, Li, Zhao, Xiang, Fan, "Physics-Informed Neural Networks for the Korteweg-de Vries Equation for Internal Solitary Wave Problem: Forward Simulation and Inverse Parameter Estimation", arXiv:2506.14236 (2025)。

本目录复现论文的两组实验：用 PINN 从 η(x,t) 反演两层流体参数，以及学习从 (ρ, h1, a) 到孤立波解 η(X) 的解算子。实验过程中发现 Case (b) 的反问题存在一对双解，论文没有提到这一点。

**从零教学 notebook**：[`notebooks/从零复现PINN解KdV内孤立波.ipynb`](notebooks/从零复现PINN解KdV内孤立波.ipynb)（33 个单元，内核 `celt_env`）。结果目录按 `KDV_RESULTS` → `ROOT/results` → 上级 `results` 自动查找。

## 1. 方程与设定

两层流体、刚性盖，界面位移 η(x,t) 满足 KdV 方程：

    η_t + c0 η_x + c1 η η_x + c2 η_xxx = 0

    c0 = sqrt(g h1 h2 (ρ1−ρ2) / (ρ1 h2 + ρ2 h1))
    c1 = −(3 c0 / 2) · (ρ2 h1² − ρ1 h2²) / (ρ2 h2 h1² + ρ1 h1 h2²)
    c2 = (c0 / 6) · (ρ2 h2² h1 + ρ1 h1² h2) / (ρ2 h1 + ρ1 h2)

随波坐标 X = x − ct 下的精确解为 η = a sech²(X / λ)，其中 λ = sqrt(12 c2 / (a c1))，c = c0 + a c1 / 3。

复现口径：h2 = 1，ρ1 = 1，ρ2 = ρ，h1 = r。Case (b) 真值 r = 4.13、ρ = 0.977、a = −0.77，对应 c0 = 0.4303、c1 = −0.4863、c2 = 0.3004、λ = 3.103、c = 0.555。解析解代入 KdV 的有限差分残差为 4.5e-8。

PINN 设置与论文一致：4 隐藏层 × 20 神经元 Tanh，权重 w_pde = 0.1、w_bc = 1、w_data = 10，计算域 x ∈ [−20, 20]、t ∈ [0, 4]，数据 256 × 201 共 51,456 点，反问题训练 25,000 步 Adam。

## 2. 文件

| 脚本 | 内容 |
|---|---|
| `01_inverse_pinn.py` | 反问题 Case (b)：从 η(x,t) 数据同时反演 h1/h2 与 ρ，25,000 步 Adam |
| `02_operator_kdv.py` | 解算子学习 G: (ρ, h1, a) → η(X)，训练 100 / 1000 组参数，并在论文 Table 1 的 5 组参数上测试 |
| `03_plot_repro.py` | 汇总图 `docs/fig_kdv_repro.png` |

## 3. 结果

### 3.1 反问题 Case (b)

| 运行 | 初值 (r, ρ) | 步数 | 终值 r | 终值 ρ | 场 relL2 |
|---|---|---|---|---|---|
| run1 | (2.0, 0.95) | 25,000 | 1.3678（错 66.9%） | 0.9562（错 2.1%） | 0.0023 |
| run2 | (3.8, 0.975) | 15,000 | 4.0638（错 1.60%） | 0.9772（错 0.02%） | 0.0033 |

run2 收敛到真值附近，ρ 误差 0.02%，h1/h2 误差 1.6%（论文报 <1%，本次没有压到那么低）。run1 收敛到了另一组参数解。

### 3.2 Case (b) 的双解

解方程 (λ(r, ρ), c(r, ρ)) = (λ_true, c_true) 有两组解：

- (4.13, 0.977)：论文真值，h1/h2 在论文声明的范围 [4, 10] 内；
- (1.3622, 0.95575)：另一支，代入自己的 c0、c1、c2 计算 KdV 残差为 1.7e-8，h1/h2 = 1.36 落在论文声明的范围之外。

η(x,t) 只由 (λ, c, a) 决定，这两组参数给出的场完全相同，PINN 落在哪一支取决于初值。从 (2.0, 0.95) 出发会落到另一支；论文 Figure 4(b) 的轨迹最终到达真值支。若要从远处初值复现 "<1%"，需要加 h1/h2 ≥ 4 的范围约束，或者把初值放在真值支附近。

### 3.3 解算子学习（论文 Table 1 的 5 组测试参数）

| 训练组数 | 本文 MAE | 论文 MAE |
|---|---|---|
| 100 | 3.1e-4 – 5.5e-4 | 1.2e-3 – 6.6e-3 |
| 1000 | 2.2e-4 – 5.0e-4 | 4.4e-4 – 7.5e-4 |

本文网络为 4 × 64 Tanh，没有做论文的 pseudo sequence generator，直接输入 (ρ, h1, a, X)。

结果图见 `docs/fig_kdv_repro.png`：前两幅为两次反问题的参数迭代轨迹，第三幅为算子学习 MAE 与论文对照，后三幅为 run2 的场切片和误差场。

## 4. 适用范围

- 算例使用 KdV 解析解，属于合成数据，没有使用实测或数值模式数据。
- KdV 是单频、单向、弱非线性的两层流体模型，不覆盖强非线性、复杂地形或连续层结。
- 解算子只在论文给定的参数范围 ρ ∈ [0.9, 1]、h1/h2 ∈ [4, 10]、a ∈ [−0.4, −0.05] 内测试过。
- 反问题的双解说明仅凭 η(x,t) 无法唯一确定 (h1/h2, ρ)，需要额外约束或初值信息。

## 5. 复现

```bash
python 01_inverse_pinn.py --steps 25000 --device mps --tag inv_caseb
python 01_inverse_pinn.py --steps 15000 --r_init 3.8 --rho_init 0.975 --device mps --tag inv_caseb_init2
python 02_operator_kdv.py --nsets 100 --steps 20000 --device mps --tag op_100
python 02_operator_kdv.py --nsets 1000 --steps 20000 --device mps --tag op_1000
python 03_plot_repro.py
```

依赖：PyTorch、NumPy、Matplotlib。脚本把结果写入 `results/*.npz`，权重和中间数组不入库，按上述命令重跑即可生成。CPU 也能运行，MPS 是脚本默认值。