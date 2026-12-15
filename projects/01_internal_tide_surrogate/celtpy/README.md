# CELT，Python 版

`CELT`（Coupling Equations for Linear Tides，Kelly, Jones & Nash 2013）的 Python
移植，外加一项实质改进：垂直粘性 `nu` 可以是空间变化的，也可以直接给定观测
推出来的沿程衰减率 `α(x)`。

原实现是 Sam Kelly 的 `CELT.m`（433 行，2015-08-21）。本包用它做逐点校验
（群速、波数在三万多个断面值上与 MATLAB 对齐到 1e-10），并修掉了原解法的一个
数值问题（见下）。

## 为什么不用原版

1. MATLAB 在本机起不来（MathWorks 服务库被改写，错误 5201）。
2. 原版把整个问题装进一个 `2·Nm·Nx` 阶方阵一次求逆。**这个矩阵的条件数随台阶
   数指数增长**：用 600 m 平底（真解 `A=A0, B=0`）测试，100 台阶还正常，
   150 台阶 `|A|` 塌到 3e-4，200 台阶塌到 1e-30。你原来那份 TJ-A1 结果是
   1024 个台阶，净能量通量沿程漂移 **+30.6%**。
3. 本包默认 `method="march"`：逐台阶推进，把深端入射幅 `B0` 作为唯一未知向量
   打靶解一次，每个局部都是 2Nm×2Nm，精度不再随台阶数退化。同一平底算例
   `|A|=1.0000`，净通量精确守恒。

## 装什么、怎么调

只依赖 `numpy` / `scipy`。把 `celtpy/` 放进 `sys.path` 即可：

```python
import numpy as np
from celtpy import celt

sol = celt(H, X, A0, B0, N2,
           omega=2*np.pi/(12.4*3600), f=0.0,
           nu=1e-2,
           x=x_out, z=z_out,
           nmodes=10,
           alpha_extra=None)      # (Nm, Nx+1) [1/m] 或 callable(x)
```

输入约定与 MATLAB 完全一致：

| 变量 | 形状 | 含义 |
|---|---|---|
| `H` | `(Nx+1,)` | 每个平台的水深（正） |
| `X` | `(Nx,)` | 台阶位置（m） |
| `A0`, `B0` | `(Nm,)` | 左/右边界入射的模态复振幅 |
| `N2` | `(Nx+1, Nz)` | 层结，第 0 行是**表层**，列是断面 |
| `omega`, `f` | 标量 | 频率、惯性频率（rad/s） |
| `nu` | 标量或 `(Nx+1,)` | 垂直粘性（m²/s），数组即空间变化 |
| `x`, `z` | `(nx,)`,`(nz,)` | 输出网格，`z` 向下为正 |

返回：`u, p`（复振幅，`(nx, nz)`）、`A, B`（`(Nm, Nx+1)`）、`c, k`、`h`、
`alpha`、`flux_net`。模式 0 是正压模态，不计入 `u`、`p`（与 MATLAB 一致）。

## α(x) 怎么接进去

原式的阻尼因子是 `exp(-dx/c · nu · (1-f²/ω²) · (N²-ω²)/c²)`，等价于沿程积分

```
α_n(x) = nu(x) · (1-f²/ω²) · (N²(x) - ω²) / c_n(x)²   +   α_extra,n(x)
Aeps   = exp( -∫ α_n dx )
```

`nu` 为标量、`alpha_extra=None` 时逐位退化成 MATLAB 原式；给出 `alpha_extra`
就换成观测约束的耗散。`celtpy.diagnostics` 里还有净通量、反射/透射/散射比。

## 三条使用提醒

1. **别在 >150 台阶时用 `method="global"`**，那是复刻 MATLAB 的求逆，会失精。
2. 近底取样不要超过 σ≈0.995H：台阶离散化会让速度结构在最后一格掉到 0
   （MATLAB 原版同样如此）。
3. 判"模型是否守恒"要看**净通量**（`flux_net`），不是 `|A|²+|B|²` 的总量。

## 引用

Kelly, S. M., N. L. Jones, and J. D. Nash (2013): A coupled model for Laplace's
tidal equations in a fluid with one horizontal dimension and variable depth.
*J. Phys. Oceanogr.*, **43**, 1780–1797.
