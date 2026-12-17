# 项目作品集

七个与海洋、地球物理和工程时序相关的机器学习项目（01–06 已完成，07 进行中）。代码、脚本和结果图都在 `projects/`，方法与文献笔记在 `docs/`。每个项目都能单独跑，数据与权重不进仓库，获取方式写在各自的 README 里。

| # | 项目 | 问题 | 主要结果 |
|---|---|---|---|
| 01 | 内潮代理模型（CELT + 残差网络） | 物理场代理 / 时空重建 | 留出断面 R² 0.945 |
| 02 | LSTM 潮位缺测补全 | 时间序列插补 | 长缺口 RMSE 1.014 → 0.51±0.03 m |
| 03 | F3 地震相语义分割 | 图像语义分割 | 外推块 mIoU 0.830 |
| 04 | BMS 时序异常检测与边缘部署 | 异常检测 + 部署 | 段级召回 0.978；INT8 14.7 ms/帧 |
| 05 | NOAA 公开数据复现 | 补全 + 空间重构 | 87 天缺口 4.7 cm；SST RMSE 0.164 ℃ |
| 06 | PINN 复现 KdV 内孤立波 | 物理约束神经网络 / 反问题 | 反演 ρ 误差 0.02%，场 relL2 0.0033 |
| 07 | PINN 解频域内潮边值问题（进行中） | 边值问题 PINN | 平底解析解 relL2 0.039；S5 断面 0.547 |

---

## 01 内潮代理模型：CELT 骨架 + 残差网络

**数据**：南海北部 28 条二维断面，真值来自 SCHISM 2DV 非线性解（`projects/01_internal_tide_surrogate/results/sections_map.png` 是断面分布）。

**方法**：CELT 线性内潮模型给出粗解，网络只学粗解与非线性真值之间的残差。第一代用 U-Net 做断面超分，第二代改为 LSTM 沿断面推理，两代都保留在同一仓库里。

**结果**

- 完全留出断面 r09：teacher-forced R² 0.945（CELT 基线 −1.038）。
- 自由运行会漂移，约 2–3 天内可用，因此定位是"逐帧喂入骨架的修正器"，不能当可自积分的替代模式。
- 六个方案被证伪，负结果和对应脚本都留在 `docs/` 与 `results/` 里。

<img src="docs/assets/01_sections_map.png" width="820" alt="南海北部断面分布">

入口：[`projects/01_internal_tide_surrogate/README.md`](projects/01_internal_tide_surrogate/README.md)

---

## 02 LSTM 潮位缺测补全

**数据**：Columbia River 河口 7 年逐时水位，共 61,368 点；做法是在序列上人为挖缺口（有真值可比），另留真实缺口做一致性检验。

**方法**：6 分潮调和外推负责天文潮，LSTM 只学残差，一次前向输出整段缺口（direct multi-horizon），不做递归。

**结果**

- 长缺口 RMSE 1.014 → **0.51±0.03 m**（同配置 3 次重复；单次最好 0.477 m，R² 0.439）。
- 短缺口 0.207 m，SMAPE 20.5%，峰值匹配 97.1%，M2 相位差 +1.1°。
- 单通道在长缺口上打不过纯调和（0.540 vs 0.532），三通道靠邻站才拉开差距。

<img src="docs/assets/02_block_fill.png" width="860" alt="91 天缺口补全对比">

入口：[`projects/02_tide_gap_filling/README.md`](projects/02_tide_gap_filling/README.md) · 模型卡：[`MODEL_CARD.md`](projects/02_tide_gap_filling/MODEL_CARD.md)

---

## 03 F3 地震相语义分割

**数据**：Netherlands F3 Interpretation Dataset（Zenodo 1471548，CC-BY 4.0），北海 F3 区块叠后数据，10 个层序单元。

**方法**：U-Net 与 ResNet18 编码器对照，评估按空间块切分，另列出随机切分作对比。

**结果**

- 外推块 mIoU **0.830**；深度查表基线 0.557（完全不看图像）。
- 随机切分 0.975 属于切分泄漏，不作为对外结果。
- 正交方向 crossline 零样本 0.870，联合训练 0.890。

<img src="docs/assets/03_split_compare.png" width="820" alt="不同数据切分下的 mIoU 对照">

入口：[`projects/03_f3_facies_segmentation/README.md`](projects/03_f3_facies_segmentation/README.md)

---

## 04 BMS 时序异常检测与边缘部署

**数据**：用 61,368 h 实测时序（来自 02 的潮位序列）做电池电压/温度序列的代理，按"挖洞—补全"构造异常样本。

**方法**：三步——按部署口径重测延迟/体积/内存与 INT8 精度；LSTM-AE 重构误差做异常检测并给阈值-召回曲线；掩码自监督预训练 + 少样本微调。

**结果**

- 段级召回 0.978，点级 F1 0.541。
- U-Net INT8 静态量化：单帧 14.7 ms、模型 0.40 MB；LSTM 整块 ONNX：0.47 ms。
- 单线程口径下全部低于 100 ms；整链路常驻内存 158–458 MB。

<img src="docs/assets/04_edge_budget.png" width="900" alt="边缘预算：延迟、体积、常驻内存">

入口：[`projects/04_bms_anomaly_detection/README.md`](projects/04_bms_anomaly_detection/README.md)

---

## 05 NOAA 公开数据：潮位补全与海温场重构

两个用公开数据的独立项目，共用一套"先立物理基线，再上网络"的流程。

**P1 潮位补全**：NOAA CO-OPS 岛屿站水位，7 天缺口误差 2.8 cm，87 天 4.7 cm；log-log 外推（4.6 cm）与实测（4.71 cm）相差 0.1 cm。

<img src="docs/assets/05_gap_fill.png" width="820" alt="72 小时缺口补全对比">

**P2 海温场重构**：NOAA OISST v2.1，南海 0.25° 日平均，方块遮挡 30% 时 RMSE **0.535 → 0.164 ℃**。

<img src="docs/assets/05_sst_reconstruct.png" width="900" alt="南海海温场重构：真值、输入、重建、误差">

入口：[`projects/05_noaa_public_data/README.md`](projects/05_noaa_public_data/README.md)

---

## 06 PINN 复现：两层流体 KdV 内孤立波

**数据**：KdV 解析孤立波解 η = a sech²(x − ct / λ)，脚本内直接生成，不依赖外部数据。

**方法**：按 arXiv:2506.14236 的设置搭建 4 层 × 20 神经元 Tanh PINN，完成两组实验：从 η(x,t) 反演 h1/h2 与 ρ；学习从 (ρ, h1, a) 到 η(X) 的解算子（4 × 64 网络）。

**结果**

- 反问题 Case (b) 从 (3.8, 0.975) 出发：r = 4.0638（误差 1.60%）、ρ = 0.9772（误差 0.02%）、场 relL2 0.0033。
- 从 (2.0, 0.95) 出发会落到另一支解 (1.3678, 0.9562)，场 relL2 0.0023。这两组参数给出相同的 η(x,t)，论文没有提到这一对双解。
- 解算子学习：100 组训练 MAE 3.1e-4–5.5e-4（论文 1.2e-3–6.6e-3），1000 组 2.2e-4–5.0e-4（论文 4.4e-4–7.5e-4）。

<img src="docs/assets/06_kdv_repro.png" width="920" alt="KdV 内孤立波 PINN 复现结果">

入口：[`projects/06_pinn_kdv_isw/README.md`](projects/06_pinn_kdv_isw/README.md)

---

## 07 PINN 解频域内潮边值问题（进行中）

**数据**：MITgcm 陆坡算例 S5 断面的网格与层结（83 × 200，H = 151–3340 m），FD 参考解由脚本生成。算例文件不在仓库里。

**方法**：求解二维 M2 频域内潮方程 ψ_zz + (1 − N²/ω²)ψ_xx = 0。方程在 z 方向为双曲型，尝试用复频率阻尼（ω → ω(1 + 0.1i)）把它变成椭圆型，配合可微 mask 与稀疏监督点训练 PINN。

**结果**

- 平底解析解 + 复频率阻尼：relL2 0.039，PINN 可以收敛。
- S5 断面：无监督 0.758；加入 5% 监督点后最好 0.547，尚未达到可用精度。
- 诊断发现原 FD 参考解在浅水段不满足连续方程，误差主导了 loss；已生成 x 向 4× 加密的参考解，纯监督拟合 relL2 0.0337，PDE 约束续训仍在进行。

<img src="docs/assets/07_damped_round3.png" width="900" alt="频域内潮 PINN 第三轮实验结果与残差诊断">

入口：[`projects/07_pinn_freq_tide/README.md`](projects/07_pinn_freq_tide/README.md)

---

## 知识库

`docs/` 下是配套的文字材料，供查文献背景和方法细节。

| 文档 | 内容 |
|---|---|
| [`01_四项目理解地图.md`](docs/01_四项目理解地图.md) | 每个项目的四层说明、数字速查、常见问题 |
| [`03_文献地图.md`](docs/03_文献地图.md) | 内潮、时序补全、地震相分割的文献脉络 |
| [`04_资料地图与项目结合.md`](docs/04_资料地图与项目结合.md) | 公开数据集与项目选题的对应关系 |
| [`05_两项目详细讲解.md`](docs/05_两项目详细讲解.md) | 内潮代理与潮位补全的完整推导 |
| [`06_海底地貌识别_文献综述.md`](docs/06_海底地貌识别_文献综述.md) | 海底地貌识别方向的综述 |
| [`小论文/`](docs/小论文/00_总览与阅读顺序.md) | 四个项目各一篇叙事 + 一篇教学，共 9 篇 |

## 复现

```bash
# 把七个源项目重新同步进本仓库（幂等，按编号）
bash tools/sync_projects.sh          # 全部
bash tools/sync_projects.sh 02 04    # 指定项目
```

原始 NetCDF、tif、npz 与模型权重不进仓库；每个项目 README 写明了数据来源、生成脚本和运行入口。

## 许可

代码 MIT，文档 CC BY-NC-SA 4.0，见 [`LICENSE`](LICENSE)。