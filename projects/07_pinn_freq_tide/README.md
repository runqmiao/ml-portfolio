# PINN 解频域内潮边值问题（路线 A）

用 PINN 求解二维 M2 频域内潮方程。前 5 轮一直卡在 relL2 0.5–1.4；第 6 轮把 loss 从 ‖Aψ − b‖² 换成预条件残差 ‖P(Aψ − b)‖²（P 取 A 的 ILU 近似逆）之后，S5 断面降到 0.0405；后来把硬边界 mask 按列归一化（`--masknorm 1`）又降了一大截，eps 从 0.1 一路试到 0（无阻尼）四个 eps 全过线（目标 relL2 < 0.05）：0.1→0.0208、0.05→0.0171、0.02→0.0234、0→0.0329。生成模型（0.0225）、R-NW5 断面（0.0226）也过。第 11 轮扩到三维（S5 断面 × y 周期延拓 8 列 + 地形沿 y ±15% 扰动）：ILU 12000 步 relL2 0.0331（exact 4000 步 0.0241）。路线 B（频域 PINO，2× 粗网格 FD → 细网格，25 个断面 5 折）留出平均误差 0.0792 → 0.0545，见 `docs/路线B_PINO粗到细_pilot.md`。第 13–15 轮：γ 反演换抛物线牛顿步（3000 步 γ=0.9985）并扩成 4 层 γ(z)；3D 的 ILU 换成 drop 5e-4 后 3000 步到 0.0408；路线 B 跨 ε（0.1→0.05）零样本 0.1060、混合 ε 训练 0.1025。第 16 轮：3D 的 drop 5e-4 跑 12000 步到 0.0210（低于 exact 4000 步的 0.0241）；NY=16 把 ILU fill 放到 100（drop 3e-4，q=0.071，92.7M nnz）后 3000 步 relL2 0.0302；路线 B 补齐跨 ε 3×3 迁移矩阵（e05→e10 反向 0.0840 失败、ε=0.02 零样本与从头失效、3ε 混合 e02 0.2497）和跨 m 零样本（m=3 0.1159、m=4 0.1684，25/25 改善）。第 17 轮：3D 跨地形扰动幅度（amp=0.05/0.15/0.30）零样本全失效（a15 模型→a05 0.0735、→a30 0.1870，前者还不如 2D 平移基线 0.0295），三个 amp 域内都能到 0.032–0.047，热启动微调 1500 步到 0.0439（a30）/ 0.0272（a05）；NY=16 跑 12000 步到 0.0191，过了 0.02 线。第 18 轮：地形形状（沿 y 波数翻倍 ky=2，同 amp=0.15）零样本同样失败（a15 模型→ym2 0.1365、反向 0.1214，都不如 2D 铺 y 基线 0.102/0.093），ym2 域内 3000 步 0.0359、a15→ym2 微调 1500 步 0.0357；多地形混合训练（a05+a30，sum/alt 各 lr）约 1000 步后发散，热启动混合微调停在 0.146 折中态，顺序微调 a15→a05→a30 后 a05/a15 回退到 0.232/0.180。第 19 轮：把地形作为输入条件（节点级 hh=H3/Hmax、anom=H3/H(x)−1、amp 标量，nin=38）做条件化 3D PINN，{a05,a30} 联合训练 sum 3000 步 0.0645/0.0824（均值 0.0734，越过无条件折中下界 0.108）；零样本 a15 0.0757（2D 铺 y 基线 0.0934 的 −19%，域内 0.0408），amp 扫描 a10–a25 为 0.066–0.088 较平（amp≤0.10 不如基线，amp≥0.15 优于基线）；未见过地形形状 ym2（0.1002≈基线）和 amp 外推（{a05,a15}→a30 0.1898）都失败；只给 amp / 只给局部特征的消融训练在 ~1500 步发散，长训（12000 步）/续训（lr 2e-4）也在 relL2 0.07–0.10 附近失稳。

**从零教学 notebook**：[`notebooks/从零复现PINN解频域内潮.ipynb`](notebooks/从零复现PINN解频域内潮.ipynb)（56 个单元、10 张图，内核 `celt_env`）。结果目录按 `TIDE_RESULTS` → `ROOT/results` → 上级 `results` 自动查找。

## 1. 问题设定

线性 Boussinesq、f = 0、二维 x–z、时间谐波 e^{−iωt}，流函数 ψ 满足（u = −ψ_z，w = ψ_x）：

    (ω̃² − N²) · ψ_xx + ω̃² · ψ_zz = 0

M2 频率 ω = 2π / 44712 = 1.405257e-4 s⁻¹；ω̃ = ω(1 + i·eps) 是加了 Rayleigh 阻尼的复频率（eps 取 0.1、0.05、0.02 或 0），把 z 向双曲型的方程变成椭圆型。

网格是 MITgcm 陆坡算例的 83 × 200 网格（dx ≈ 2.5 km，dz ≈ 16.8 m，湿点约 1.1 万），N² 取算例 Tref 差分，N²/ω² ∈ [8, 1.5e4]，全层 N² > ω²。

两套边界条件：

- **入射（A 型）**：x = 0 给第一模态入射剖面 ψ = φ1(z)；x = L 给一阶辐射条件 ∂xψ = i·k1out·ψ；z = 0 与 z = −H(x) 处 ψ = 0。场从深端（约 3.2 km）向浅端（约 151 m）传播变形。`07_fd_damped.py` / `21_pinn_precond.py`。
- **生成（B 型）**：z = 0 给 ψ = Q（常数，正压潮输运），z = −H 给 ψ = 0；x = 0 辐射 ∂xψ = −i·k1·ψ，x = L 辐射 ∂xψ = +i·k1out·ψ。正压潮过地形生成的内潮向两端辐射。`26_gen_fd.py` / `27_gen_pinn_precond.py`。

## 2. 方法：预条件残差 PINN

离散后方程写成复稀疏线性方程组 Aψ = b（n ≈ 1.1 万，5 点格式，边界条件已写进对应的算子行）。

网络：输入 (X, Z) 加 6×6 阶 Fourier 特征（sin/cos 2πkX、2πkZ），4 层 tanh MLP（hidden 128），输出 (Re ψ, Im ψ)，再乘硬边界 mask = Z·(Z + H/Hmax)，保证 z = 0 与 z = −H 处 ψ = 0。浅水列这个 mask 只有 h²/4 ≈ 5e-4（h = H/Hmax），网络输出要放大几百倍才给得出 ψ~0.1，浅水端学不动；`--masknorm 1` 把每列 mask 除以 h²/4 归一到峰值 1。Adam，lr 1e-3，余弦退火，3000 步，MPS 上约 35 s。

两种 loss：

- 普通残差：L = (1/n)·‖Aψθ − b‖²。在这套算子上不管用（relL2 一直 0.88–1.48）。A 是不定且非正规的算子（N²/ω² 跨 3 个量级），残差小和解的误差小之间没有关系，loss 的最小点不在 FD 解上。
- 预条件残差：L = (1/n)·‖P(Aψθ − b)‖²，P = ILU(A)⁻¹（scipy `spilu`，drop_tol 1e-4，fill_factor 50）。

因为 L 对 ψ 是二次型，梯度可以直接在 numpy 里写成

    ∇θ L = (2/n)·Re⟨ Aᴴ Pᴴ P r , ∂ψθ/∂θ ⟩,   r = Aψθ − b

所以每步用 numpy 算 w = Aᴴ Pᴴ P r，再让 torch 里一个等价的线性打分 loss_s = 2·scale·Re Σ conj(w)·ψθ 反传（它的梯度与 L 完全一致），L 本身在 numpy 里算出来打印。scale 在第一步取 1/L0。

预条件效果（S5，eps=0.1，入射模型，同一网络同一起点）：

| P | steps | relL2 | 备注 |
|---|---|---|---|
| none | 4000 | 0.9476 | 普通残差 |
| jac（对角缩放） | 4000 | 0.9836 | |
| ILU drop 1e-2, fill 20 | — | 发散 109.5 | ‖P⁻¹A − I‖ ≈ 0.80，ILU 太粗 |
| ILU drop 1e-4, fill 50 | 3000 | **0.0405** | ‖P⁻¹A − I‖ ≈ 4.8e-3 |
| exact（splu） | 4000 | 0.0349 | P = A⁻¹，退化成监督拟合，作对照 |

## 3. 结果

四个配置（ILU drop 1e-4, fill 50；目标 relL2 < 0.05）：

| 配置 | 旧 mask（ILU） | mask 归一化（ILU） | none 基线 |
|---|---|---|---|
| 入射 S5，eps=0.1 | 0.0405（3000 步） | **0.0208**（3000 步） | 0.9476（4000 步） |
| 生成 S5，eps=0.1 | **0.0225**（3000 步） | — | 0.8996（3000 步） |
| 入射 S5，eps=0.05 | 0.0349（12000 步） | **0.0171**（12000 步） | — |
| 入射 S5，eps=0.02 | 0.0547（12000 步） | **0.0234**（12000 步） | — |
| 入射 S5，eps=0（无阻尼） | — | **0.0329**（30000 步） | — |
| 入射 R-NW5，eps=0.1 | **0.0226**（3000 步） | — | 0.8810（3000 步） |
| 3D（S5×8 列，±15% 扰动），eps=0.1 | — | **0.0331**（ILU 12000 步） | —（exact 4000 步 0.0241） |

- 生成模型额外看斜压分量：总场 0.0225 时斜压（内潮）relL2 0.0362，exact 0.0321。
- eps=0.05：3000 步 schedule 只到 0.0604，旧 mask 12000 步到 0.0349（exact 0.0351）；mask 归一化后 12000 步 0.0171。
- eps=0.02 旧 mask 卡在 0.0547（exact 0.0546，说明和预条件无关）：误差集中在浅水端最后 10 列（i=82 逐列 relL2 0.985），是 mask 量级问题；mask 归一化后 0.0234。
- eps=0：旧 mask 没跑过；mask 归一化下 12000 步 0.0613（ILU）/ 0.0546（exact），30000 步 0.0329。阻尼不是必须的。
- R-NW5 断面：3943 m → 178 m，L = 327.7 km，dx = 3972 m，未知点 10942；换成这个更深更长的地形，同样的参数直接过。
- 3D（第 11 轮）：S5 断面沿 y 周期延拓 NY=8（Ly=20 km，dy=dx），地形 H3 = H(x)·[1+0.15·sin²(π(x−x0)/L)·cos(2πj/8)]，未知点 88,676。FD 真值里 y 非对称部分占 7.7%。3D 的 ILU 质量比 2D 差 1.5 个数量级（‖M⁻¹Ax−x‖/‖x‖：2D 5.5e-3，3D NY=8 0.13，NY=16 3.20，drop 1e-4 崩到 1.79/1.4e43；y-Fourier 块预条件 4.17 不可用）。PINN：ILU 3000 步 0.0931，12000 步 0.0331（1093 s），exact 4000 步 0.0241；非对称部分误差 0.23（ILU 12000）。
- 可微反演 demo（第 12 轮）：S5 ε=0.1，湿点随机 5%（554 点）观测，反演 N² 缩放 γ（真值 1）。γ 从 0.70 → 0.9904（场 relL2 0.0267）、从 1.30 → 1.0108（0.0294），12000 步；固定 γ=0.7 的对照卡在 relL2 0.51，固定 γ=1 是 0.0211。γ 用中心差分梯度更新（每 100 步，δ=0.01）。
- 路线 B（频域 PINO，2× 粗网格 → 细网格）：25 个断面 5 折留出，粗插值基线 mean 0.0792 / median 0.0693 → 小 UNet（w=12，271k 参数，1200 步）0.0545 / 0.0466；加细网格普通残差（λ=3e-4）0.0546 / 0.0459、加 ILU 预条件残差（λ=3e-3）0.0547 / 0.0491，都没有增益。最好点在 400–500 步（~0.050），1200 步轻度过拟合。R01 断面 0.1831→0.17 仍是难例。
- 路线 B 第二轮：粗化倍数 2×/3×/4× 的基线 mean 0.0792 / 0.1538 / 0.2082 → UNet data-only 0.0545 / 0.1133 / 0.1450（相对降幅 31% / 26% / 30%），3–4× 仍有效，绝对值随 m 变大。
- 第 13 轮（反演加速 + 分层 γ）：γ 更新换三点抛物线牛顿步后，γ0=0.7/1.3 在 3000 步到 0.9985 / 1.0002（relL2 0.0233 / 0.0235），GD 12000 步只有 0.9904 / 1.0108（0.0267 / 0.0294）；到 |γ−1|<1% 从 ~12000 步缩到 ~1000 步。4 层 γ(z)（节点 k=0/20/50/100，GN 敏感度步）平真值 → [0.988, 1.012, 0.969, 1.102]（0.0215），形状真值 [1.5, 1, 0.7, 0.7] → [1.49, 1.01, 0.67, 0.81]（0.0209）；最底节点敏感度弱（0.015）。
- 第 14 轮（3D 预条件）：COLAMD ILU drop 5e-4 fill 50（q=0.086, nnz 21.8M）3000 步 **0.0408**（基线 drop 1e-3：0.0931；用时 283 s vs 260 s），3000 步过 0.05 线。反例：(k,i,j) NATURAL ILU fill 150 的 q=0.066 更小，3000 步却停在 0.6010；block-Jacobi 0.514 / z-line 0.589 / union-mask y-Fourier 7.35 / block-GS 发散。
- 第 15 轮（路线 B 跨 ε，ε=0.1 → 0.05）：ε=0.05 粗插值基线 0.1258 → e10 模型零样本 0.1060（22/25）、e05 从头 1200 步 0.1151、e10→e05 微调 300 步 0.1194、**混合 ε 训练（50 断面）0.1025**（22/25）；混合模型在 ε=0.1 上 0.0521（原 0.0545）。
- 第 16 轮（3D）：NY=8 drop 5e-4 fill 50 跑 12000 步 **0.0210**（1125 s；3000 步 0.0318；基线 drop 1e-3 12000 步 0.0331；exact 4000 步 0.0241）。NY=16（n=177,352）：COLAMD ILU fill 50 时 drop 1e-3→5e-4 的 q 从 3.196 变 4.709（fill 截断），fill 100 后 5e-4→0.134、3e-4→**0.0710**（nnz 92.7M，两因子 ~3 GB，建 103 s）；3000 步 relL2 **0.0302**（816 s；500 0.0738 → 1000 0.0500 → 1500 0.0342 → 2999 0.0302），比 NY=8 同预算 0.0318 略好。
- 第 16 轮（路线 B 跨 ε/跨 m）：跨 ε 3×3（行=训练 ε 模型，列=测试 ε，均值 relL2）e10 模型 0.0545 / 0.1060 / 0.2673；e05 模型 0.0840 / 0.1151 / 0.2695；e02 模型 0.1505 / 0.1729 / 0.2717（粗插值基线 0.0792 / 0.1258 / 0.2726）。e05→e10 反向零样本 0.0840 比基线差 6%；ε=0.02 零样本 0.2673–0.2695、从头 0.2717 几乎无收益，**3ε 混合（75 断面）0.2497**（−8%；e10 0.0645、e05 0.1045）。跨 m 零样本：m=2 模型测 m=3 0.1159（域内 0.1133，基线 0.1538）、m=4 0.1684（域内 0.1450，基线 0.2082），均 25/25 改善。
- 第 17 轮（3D 跨地形）：amp=0.05/0.15/0.30 三个地形（y 非对称占比 0.0287/0.0781/0.1346；2D 平移基线 0.0295/0.0934/0.2457）。域内 3000 步：a05 0.0319、a15 0.0408、a30 0.0474。零样本 3×3（行=训练模型，列=测试地形）：a05 模型 0.0319 / 0.0789 / 0.2500；a15 模型 0.0735 / 0.0408 / 0.1870；a30 模型 0.2386 / 0.1861 / 0.0474 → 零样本全部失效；a15 的 12000 步模型零样本 0.0705 / 0.0210 / 0.1842 也一样。热启动微调（`33_pinn_3d.py --init`，1500 步）：a15→a30 0.0439、a15→a05 0.0272（均略好于同地形从头 3000 步）。
- 第 17 轮（NY=16）：3e-4/fill100 ILU 跑 12000 步 **0.0191**（4265 s，含并发；9000 步 0.0200，10500 步 0.0192）；对照 NY=8 5e-4 12000 步 0.0210、exact 4000 步 0.0241、基线 12000 步 0.0331。
- 第 18 轮（3D 地形形状 ky=2）：`32_fd_3d.py --ymode 2 --amp 0.15` → ym2（n=88,676，y 非对称 0.0616，2D 铺 y 基线 0.1019）。域内 3000 步 **0.0359**；a15 模型零样本→ym2 0.1365（s12000 模型 0.1478）、ym2 模型零样本→a15 0.1214（asym 1.5–2.2）；a15→ym2 微调 1500 步 **0.0357**。
- 第 18 轮（多地形混合，`53_pinn_3d_mix.py`）：{a05,a30} sum lr1e-3 → 0.235@500 → 83.6@1000 发散；alt lr1e-3 → 125.7@2999；alt lr5e-4 → 1.88@2999；sum lr2e-4 → 0.247@1000（停）。初始两任务梯度余弦 0.529；两解相对差 δ=0.215 → 折中下界 δ/2≈0.108。a15 模型热启动混合微调（alt lr2e-4，1500 步）a05/a30 0.080/0.212（均值 0.146，a15 退到 0.080）。顺序微调 a15→a05→a30：a30 0.0431，a05 0.2318、a15 0.1804（灾难性遗忘）。
- 第 19 轮（3D 地形条件化，`56_pinn_3d_cond.py` / `57_eval_3d_cond.py`）：输入 = 35 维 Fourier + `hh=H3/Hmax` + `anom=H3/H(x)−1` + `amp`（`--cond full`，nin=38）。{a05,a30} 联合训练：alt lr5e-4 3000 步 0.0989/0.1110（均值 0.1050）；**sum lr5e-4 3000 步 0.0645/0.0824（0.0734）**，低于无条件折中下界 δ/2≈0.108。零样本：a15 **0.0757**（sym 0.0650 / asym 0.4968；2D 基线 0.0934、无条件零样本最优 0.0789、单地形域内 0.0408）；ym2 0.1002（基线 0.1019，无收益）；{a05,a15} sum 模型留出 a30 **0.1898**（无条件 0.1870，外推失败）。amp 扫描（sum s3000 模型）：a05 0.0645 / a10 0.0656 / a15 0.0757 / a20 0.0861 / a25 0.0881 / a30 0.0824；2D 基线 `base2d_amp_scan.npz` 0.0295/0.0603/0.0934/0.1332/0.1845/0.2457。消融：`--cond amp` 0.1468@1000 → 12.20@1500 发散；`--cond local` 0.2286@1000 → 24.07@1500 发散。长训：sum 12000 步 0.0771@3000 → 0.1026@3500 → 26.59@4000 发散；s3000 续训 lr2e-4 0.0638@1000 → 0.0803@2000 → 0.1795@2500 发散。推理期特征替换探针（`59_cond_feature_probe.py`，a15）：原样 0.0757、amp→0.05 0.0730、amp→0.175 0.0882、amp→0.30 0.1688、去 anom 0.0909、压平地形 0.0864、去全部条件 0.5157。

图：`docs/fig_damped_round6.png`（预条件对比）、`fig_damped_round8.png`（生成模型）、`fig_damped_round9.png`（eps 扫描 + 换断面）、`fig_damped_round10.png`（eps→0 + mask 归一化）、`fig_damped_round11.png`（3D）、`fig_routeB_pino.png`（路线 B PINO）、`fig_routeB_scaling.png`（路线 B 第二轮）、`fig_inversion_gamma.png`（反演 demo）、`fig_inversion_round13.png`（牛顿步 + 4 层 γ(z)）、`fig_round14_precond.png`（3D 预条件）、`fig_routeB_cross_eps.png`（跨 ε）、`fig_round16_routeB.png`（跨 ε 3×3 矩阵 + e02 + 跨 m）、`fig_round16_3d.png`（NY=8 12000 步 + NY=16 预条件）、`fig_round17_cross_amp.png`（3D 跨地形 amp 0.05/0.15/0.30）、`fig_round17_ny16.png`（NY=16 12000 步）、`fig_round18_generalization.png`（ky=2 地形形状 + 多地形混合训练）、`fig_round19_cond.png`（地形条件化 3D PINN：训练曲线 / 零样本 / amp 扫描 / 消融 / 特征替换探针）、`fig_mode_diag.png`（模态诊断）。

## 4. 失败的尝试（前 5 轮与第 7 轮，简表）

| 尝试 | relL2 |
|---|---|
| 无阻尼（S7）：实值 / 复振幅 / 相位包络 / 平板 | 0.78–1.48 |
| 阻尼平板解析解 | 0.039（成功） |
| 阻尼 S5：Fourier 阶数、包络、可微 mask、σ 坐标、eps=0.05、normbc、wb=1000、bc1 disc | 0.76–1.44 |
| 数据同化（564 个 FD 点，5%） | 0.5473 |
| 加密参考解 / 监督 warm-start / 纯监督 | 0.0337–0.0366（说明网络表达得下这套解） |
| 离散残差 PINN（loss 零集就是 FD 解） | 0.589–2.146 |
| PIELM 最小二乘 | 0.86–0.87 |
| 时域：FD 参考解 vs 频域 Dirichlet 解 | 0.0046（FD 对） |
| 时域 PINN（强迫项 / BC penalty / BC+因果） | 0.969–1.002（塌缩到 ψ ≈ 0） |

## 5. 文件

| 脚本 | 内容 |
|---|---|
| `01_fd_reference.py` / `01b_fd_radiation.py` | S7 断面的 FD 参考解（固壁 / 一阶辐射边界） |
| `02_pinn_solver.py` / `02b_pinn_complex.py` | 实值 / 复振幅 PINN（S7） |
| `03_sanity_flat.py` / `04_pinn_envelope.py` | 平板解析解 sanity check、复 WKB 相位包络 PINN |
| `05_plot_pilot_summary.py` | 汇总图 `docs/fig_routeA_pilot.png` |
| `06_pinn_damped_flat.py` | 复频率阻尼 PINN，平板解析解 |
| `07_fd_damped.py` | 复频率 FD 参考解（任意断面，`--sec`、`--eps`） |
| `08_pinn_damped.py` | 复频率 PINN（早期版本，可微 mask、稀疏监督点、续训） |
| `09_pinn_damped_envelope.py` | 复频率 + 复 WKB 相位包络 + 可微 mask |
| `10_plot_damped_attempts.py` | `docs/fig_damped_attempts.png` |
| `11_pinn_damped_sigma.py` | σ = z/H(x) 地形追随坐标 PINN |
| `12_plot_round2.py` / `14_plot_round3.py` | 第 2 / 3 轮图 |
| `13_diag_res.py` | 按列残差诊断 |
| `15_fd_damped_refined.py` / `16_fit_sup.py` | 加密参考解 / 纯监督拟合 |
| `17_plot_round4.py` / `20_plot_round5.py` | 第 4 / 5 轮图 |
| `18_pinn_discrete.py` | 离散残差 PINN |
| `19_pielm_ls.py` | PIELM 最小二乘 |
| `21_pinn_precond.py` | **预条件残差 PINN，入射模型（主脚本）** |
| `22_td_fd.py` | 时域 FD（初值问题） |
| `23_plot_round6.py` | 第 6 轮图 |
| `24_td_pinn.py` / `24_td_pinn_v1.py` | 时域 PINN 两种写法 |
| `25_plot_round7.py` | 第 7 轮图 |
| `26_gen_fd.py` | 正压潮生成模型 FD 参考解 |
| `27_gen_pinn_precond.py` | **预条件残差 PINN，生成模型** |
| `28_plot_round8.py` / `29_plot_round9.py` | 第 8 / 9 轮图 |
| `30_diag_modes.py` | 模态诊断（mode1 占比、u 变号、λ1∝H）→ `docs/fig_mode_diag.png` |
| `31_plot_round10.py` | 第 10 轮图（eps→0 + mask 归一化） |
| `32_fd_3d.py` | 3D 频域 FD 真值（S5 × NY 列，沿 y 地形扰动，`--ny 8/16 --amp 0.15`） |
| `33_pinn_3d.py` | **3D 预条件残差 PINN**（21 的 3D 版，`--precond ilu/exact`，`--iludrop/--ilufill`，`--order orig/kij`） |
| `34_plot_round11.py` | 第 11 轮图（`docs/fig_damped_round11.png`） |
| `35_build_b_dataset.py` | 路线 B 数据集：25 断面细网格真值 + m× 粗网格插值 → `results/b_dataset_e10.npz`（`--eps 0.05`、`--m 3/4`） |
| `36_pino_unet.py` | **路线 B PINO**（UNet 粗→细，data-only / data+PDE 残差，5 折；`--data`、`--init` 微调） |
| `37_plot_pino.py` | 路线 B 图（`docs/fig_routeB_pino.png`） |
| `38_plot_routeB_round2.py` | 路线 B 第二轮图（`docs/fig_routeB_scaling.png`：预条件物理项 + 2×/3×/4× 粗化） |
| `39_invert_gamma.py` | 可微反演 demo：稀疏观测（5%）反演层结缩放 γ（N²→γN²）；`--gmode newton` 抛物线牛顿步 |
| `40_plot_inversion.py` | 反演 demo 图（`docs/fig_inversion_gamma.png`） |
| `41_invert_profile.py` | 垂向分层 γ(z) 反演（4 节点，Gauss–Newton 敏感度步，`--knots/--ginit/--gtrue`） |
| `42_eval_cross_eps.py` | 路线 B 跨 ε 零样本评估（e10 权重 → e05 数据） |
| `43_mix_dataset.py` | e10 / e05 数据集交错合并（50 断面）→ `results/b_dataset_mix.npz` |
| `44_plot_inversion_round13.py` | 第 13 轮图（`docs/fig_inversion_round13.png`） |
| `45_plot_round14_precond.py` | 第 14 轮图（`docs/fig_round14_precond.png`） |
| `46_plot_routeB_cross_eps.py` | 第 15 轮图（`docs/fig_routeB_cross_eps.png`） |
| `47_mix3_dataset.py` | e10 / e05 / e02 三套数据集交错合并（75 断面）→ `results/b_dataset_mix3.npz` |
| `48_plot_round16_routeB.py` | 第 16 轮路线 B 图（`docs/fig_round16_routeB.png`） |
| `49_plot_round16_3d.py` | 第 16 轮 3D 图（`docs/fig_round16_3d.png`） |
| `50_eval_3d_cross.py` | 3D PINN `_model.pt` 跨地形评测（输出 relL2 + sym/asym 分解） |
| `51_plot_round17_cross_amp.py` | 第 17 轮跨地形图（`docs/fig_round17_cross_amp.png`） |
| `52_plot_round17_ny16.py` | 第 17 轮 NY=16 12000 步图（`docs/fig_round17_ny16.png`） |
| `53_pinn_3d_mix.py` | 3D PINN 多地形混合训练（`--files a,b`，`--mode sum/alt`，各 amp 独立 A/ILU） |
| `54_plot_round18.py` | 第 18 轮图（`docs/fig_round18_generalization.png`：ky=2 + 混合训练） |
| `55_diag_mix_grad.py` | 混合训练诊断：两任务初始梯度余弦、sum 模式 lr 对比（300 步） |
| `56_pinn_3d_cond.py` | **3D 地形条件化 PINN**（`--cond full/local/amp/none`，`--files a,b`，`--mode sum/alt`） |
| `57_eval_3d_cond.py` | 条件化 3D PINN 跨地形零样本评测（`--cond` 同训练，输出 rel/sym/asym） |
| `58_plot_round19_cond.py` | 第 19 轮图（`docs/fig_round19_cond.png`：训练 / 零样本 / amp 扫描 / 消融 / 特征探针） |
| `59_cond_feature_probe.py` | 推理期特征替换探针（改 amp / anom / hh 通道，看条件化模型依赖哪些输入） |

记录文档：`docs/路线A_pilot_记录.md`（S7 初始尝试）、`docs/路线A_阻尼复频率_尝试记录.md`（S5 各轮记录与诊断，§1–§24）、`docs/路线B_PINO粗到细_pilot.md`（路线 B，B1–B7）。

## 6. 数据与复现

脚本读 `../mitgcm-slope/sec_{断面}_lin/` 下的 MITgcm 网格与分层数据（`XC.001.001.data`、`RC.data`、`Depth.001.001.data`、`hFacC.001.001.data`、`data` 里的 `Tref`）。这些算例文件不在仓库里，换机器运行时需要改 `MS` 路径。

典型运行：

```bash
python 07_fd_damped.py --sec S5 --eps 0.1
python 21_pinn_precond.py --sec S5 --eps 0.1 --precond ilu --steps 3000
python 21_pinn_precond.py --sec S5 --eps 0.05 --precond ilu --steps 12000
python 07_fd_damped.py --sec R-NW5 --eps 0.1
python 21_pinn_precond.py --sec R-NW5 --eps 0.1 --precond ilu --steps 3000
python 26_gen_fd.py --sec S5 --eps 0.1
python 27_gen_pinn_precond.py --sec S5 --eps 0.1 --precond ilu --steps 3000
python 32_fd_3d.py --sec S5 --eps 0.1 --ny 8 --amp 0.15
python 33_pinn_3d.py --file fd3d_S5_e10_ny8_a15 --precond ilu --steps 12000
python 35_build_b_dataset.py
python 35_build_b_dataset.py --m 3 --out b_dataset_e10_m3.npz
python 36_pino_unet.py --fold 0 --mode pino --lam 3e-4 --steps 1200 --width 12
python 36_pino_unet.py --data b_dataset_e10_m3.npz --fold 0 --mode data --steps 1200 --width 12
python 36_pino_unet.py --fold 0 --mode pino --phys pre --lam 3e-3 --steps 1200 --width 12
python 39_invert_gamma.py --gamma0 0.7 --steps 12000 --kupd 100 --egamma 0.05
python 39_invert_gamma.py --gamma0 0.7 --steps 3000 --kupd 100 --gmode newton
python 41_invert_profile.py --steps 4000 --kupd 150 --knots 0,20,50,100 --ginit "1,1,1,1" --gtrue "1.5,1.0,0.7,0.7"
python 33_pinn_3d.py --file fd3d_S5_e10_ny8_a15 --precond ilu --iludrop 5e-4 --ilufill 50 --steps 3000
python 35_build_b_dataset.py --eps 0.05 --out b_dataset_e05.npz
python 42_eval_cross_eps.py --data b_dataset_e05.npz --weights "pino_data_f{fold}_s1200_w12.pt" --out eval_cross_e10_to_e05.npz
python 43_mix_dataset.py
python 36_pino_unet.py --data b_dataset_mix.npz --fold 0 --mode data --steps 1200 --width 12
python 33_pinn_3d.py --file fd3d_S5_e10_ny8_a15 --precond ilu --iludrop 5e-4 --ilufill 50 --steps 12000 --tag pinn3d_ilu5e4_ny8_s12000
python 35_build_b_dataset.py --eps 0.02 --out b_dataset_e02.npz
python 47_mix3_dataset.py
python 42_eval_cross_eps.py --data b_dataset_e10.npz --weights "pino_data_e05_f{fold}_s1200_w12.pt" --out eval_cross_e05_to_e10.npz
python 33_pinn_3d.py --file fd3d_S5_e10_ny16_a15 --precond ilu --iludrop 3e-4 --ilufill 100 --steps 3000 --tag pinn3d_ilu3e4f100_ny16_s3000
python 33_pinn_3d.py --file fd3d_S5_e10_ny16_a15 --precond ilu --iludrop 3e-4 --ilufill 100 --steps 12000 --tag pinn3d_ilu3e4f100_ny16_s12000
python 32_fd_3d.py --sec S5 --eps 0.1 --ny 8 --amp 0.30
python 32_fd_3d.py --sec S5 --eps 0.1 --ny 8 --amp 0.05
python 33_pinn_3d.py --file fd3d_S5_e10_ny8_a30 --precond ilu --iludrop 5e-4 --ilufill 50 --steps 3000 --tag pinn3d_ilu5e4_ny8_a30_s3000
python 50_eval_3d_cross.py --data fd3d_S5_e10_ny8_a30 --model pinn3d_ilu5e4_ny8_s3000_model.pt --tag eval3d_a15s3000_on_a30
python 33_pinn_3d.py --file fd3d_S5_e10_ny8_a30 --precond ilu --iludrop 5e-4 --ilufill 50 --steps 1500 --init pinn3d_ilu5e4_ny8_s3000_model.pt --tag pinn3d_ft_a15toa30_s1500
python 32_fd_3d.py --sec S5 --eps 0.1 --ny 8 --amp 0.15 --ymode 2
python 33_pinn_3d.py --file fd3d_S5_e10_ny8_a15_ym2 --precond ilu --iludrop 5e-4 --ilufill 50 --steps 3000 --tag pinn3d_ilu5e4_ny8_ym2_s3000
python 50_eval_3d_cross.py --data fd3d_S5_e10_ny8_a15_ym2 --model pinn3d_ilu5e4_ny8_s3000_model.pt --tag eval3d_a15s3000_on_ym2
python 33_pinn_3d.py --file fd3d_S5_e10_ny8_a15_ym2 --precond ilu --iludrop 5e-4 --ilufill 50 --steps 1500 --init pinn3d_ilu5e4_ny8_s3000_model.pt --tag pinn3d_ft_a15to_ym2_s1500
python 53_pinn_3d_mix.py --files fd3d_S5_e10_ny8_a05,fd3d_S5_e10_ny8_a30 --steps 3000 --iludrop 5e-4 --ilufill 50 --tag pinn3d_mix_a05a30_s3000
python 53_pinn_3d_mix.py --files fd3d_S5_e10_ny8_a05,fd3d_S5_e10_ny8_a30 --steps 1500 --lr 2e-4 --mode alt --iludrop 5e-4 --ilufill 50 --init pinn3d_ilu5e4_ny8_s3000_model.pt --tag pinn3d_mixft_a15init_a05a30_s1500
python 33_pinn_3d.py --file fd3d_S5_e10_ny8_a30 --precond ilu --iludrop 5e-4 --ilufill 50 --steps 1500 --init pinn3d_ft_a15toa05_s1500_model.pt --tag pinn3d_seq_a15_a05_a30_s1500
python 32_fd_3d.py --sec S5 --eps 0.1 --ny 8 --amp 0.10
python 32_fd_3d.py --sec S5 --eps 0.1 --ny 8 --amp 0.20
python 32_fd_3d.py --sec S5 --eps 0.1 --ny 8 --amp 0.25
python 56_pinn_3d_cond.py --files fd3d_S5_e10_ny8_a05,fd3d_S5_e10_ny8_a30 --steps 3000 --cond full --mode sum --iludrop 5e-4 --ilufill 50 --tag pinn3d_cond_a05a30_sum_s3000
python 56_pinn_3d_cond.py --files fd3d_S5_e10_ny8_a05,fd3d_S5_e10_ny8_a30 --steps 3000 --cond full --mode alt --iludrop 5e-4 --ilufill 50 --tag pinn3d_cond_a05a30_s3000
python 56_pinn_3d_cond.py --files fd3d_S5_e10_ny8_a05,fd3d_S5_e10_ny8_a15 --steps 3000 --cond full --mode sum --iludrop 5e-4 --ilufill 50 --tag pinn3d_cond_a05a15_sum_s3000
python 56_pinn_3d_cond.py --files fd3d_S5_e10_ny8_a05,fd3d_S5_e10_ny8_a30 --steps 3000 --cond amp --mode sum --iludrop 5e-4 --ilufill 50 --tag pinn3d_condamp_a05a30_sum_s3000
python 56_pinn_3d_cond.py --files fd3d_S5_e10_ny8_a05,fd3d_S5_e10_ny8_a30 --steps 3000 --cond local --mode sum --iludrop 5e-4 --ilufill 50 --tag pinn3d_condlocal_a05a30_sum_s3000
python 57_eval_3d_cond.py --data fd3d_S5_e10_ny8_a15 --model pinn3d_cond_a05a30_sum_s3000_model.pt --tag evalcond_a05a30sum_on_a15
python 57_eval_3d_cond.py --data fd3d_S5_e10_ny8_a15_ym2 --model pinn3d_cond_a05a30_sum_s3000_model.pt --tag evalcond_a05a30sum_on_ym2
python 57_eval_3d_cond.py --data fd3d_S5_e10_ny8_a10 --model pinn3d_cond_a05a30_sum_s3000_model.pt --tag evalcond_a05a30sum_s3_on_a10
python 57_eval_3d_cond.py --data fd3d_S5_e10_ny8_a30 --model pinn3d_cond_a05a15_sum_s3000_model.pt --tag evalcond_a05a15sum_on_a30
python 59_cond_feature_probe.py --data fd3d_S5_e10_ny8_a15 --model pinn3d_cond_a05a30_sum_s3000_model.pt
python 58_plot_round19_cond.py
```

依赖：PyTorch、NumPy、SciPy、Matplotlib。`results/*.npz`、`*_model.pt` 和日志不入库，按命令重跑生成。

## 7. 当前状态（2026-12-19）

- 预条件残差 PINN（P = ILU）在「入射」和「生成」两套边值问题、两个断面（S5、R-NW5）、eps = 0.1/0.05/0.02/0 上都到了 relL2 0.017–0.033（mask 归一化后）；同一网络、同一套超参。
- 3D（S5×8 列，±15% 地形扰动）drop 5e-4 12000 步到 0.0210（exact 4000 步 0.0241，基线 drop 1e-3 12000 步 0.0331）。NY=16（S5×16 列，177,352 未知点）用 fill 100 / drop 3e-4 的 ILU（q=0.071，92.7M nnz）12000 步到 **0.0191**（3000 步 0.0302）。跨地形扰动幅度（amp 0.05/0.15/0.30）：零样本全失效（0.0735–0.250），域内 3000 步 0.0319–0.0474，热启动微调 1500 步 0.0272–0.0439；地形形状（ky=2）：零样本 0.1365 / 反向 0.1214，域内 3000 步 0.0359，微调 1500 步 0.0357。多地形混合（a05+a30，sum/alt lr 1e-3–2e-4）约 1000 步后发散，热启动混合微调停在 0.146 折中态（δ/2≈0.108），顺序微调后遗忘（a05 0.232）。地形条件化（第 19 轮，输入加 hh/anom/amp）：{a05,a30} sum 3000 步 0.0645/0.0824（0.0734，越过 δ/2）；零样本 a15 **0.0757**（2D 基线 0.0934、域内 0.0408），amp 扫描 0.066–0.088 较平（amp≥0.15 优于 2D 基线，≤0.10 不如）；ym2 未见形状 0.1002≈基线、{a05,a15}→a30 外推 0.1898 均失败；只给 amp / 只给局部特征的消融 ~1500 步发散，长训（12000 步）与续训（lr 2e-4）在 relL2 0.07–0.10 附近失稳；特征替换探针显示模型依赖 hh/anom（去全部条件 0.516）。
- 路线 B（粗网格频域 FD → 细网格，25 断面 5 折）：2× 留出 mean relL2 0.0792 → 0.0545（data-only）；PDE 残差物理项（普通 0.0546 / ILU 预条件 0.0547）无增益；3×/4× 粗化 0.1538 → 0.1133、0.2082 → 0.1450。跨 ε：0.1→0.05 零样本 0.1060、混合 ε 0.1025；反向 0.05→0.1 零样本 0.0840 失败；ε=0.02 零样本 / 从头都失效，3ε 混合 0.2497。跨 m 零样本（m=2 模型测 3/4）：0.1159 / 0.1684（25/25 改善）。
- 普通残差 PINN（none）在这些配置上都是 0.88–0.95，对照组很干净。
- 局限：路线 A 的 3D 单地形零样本不迁移（换 amp 或换沿 y 地形形状都要微调 1500 步或用 `--init` 热启动），一个无条件网络装不下多个地形（混合训练发散、顺序微调遗忘）；地形条件化网络能联合训 {a05,a30}（0.0734）且内插 a15 0.0757，但未见形状 ym2（0.1002）与 amp 外推（0.1898）仍失败，只给 amp 或只给局部特征的消融和长训/续训在 relL2 0.07–0.10 附近失稳（未定位原因，也没试梯度裁剪/学习率衰减等稳定化手段）；训练里 ILU 稳定但有振荡峰（NY=16 5500 步 0.0539）；单次前向求解 PINN 比 FD 稀疏直接解慢（35 s–5 min vs 秒级，NY=16 12000 步约 71 min）。反演：标量 γ 换牛顿步后 3000 步 0.0233（换掉了「最后 1% 几千步」），4 层 γ(z) 的最底节点不可辨识（敏感度 0.015）；只做了 S5、5% 观测一个配置。路线 B：单次 1200 步、w=12；跨 ε 的 e05→e10 反向和 ε=0.02 单 ε 失效，3ε 混合对 e02 只有 −8%；微调只试了 300 步/lr 3e-4 一组超参；R01 是三个方案都啃不动的难例。