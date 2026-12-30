# 海洋与工程数据 × 机器学习 · 项目库与知识库

[![License](https://img.shields.io/badge/license-MIT-2f6f8f.svg)](LICENSE)
[![Docs](https://img.shields.io/badge/docs-CC%20BY--NC--SA%204.0-6b7f8c.svg)](docs/README.md)
[![Python](https://img.shields.io/badge/python-3.10%2B-3b6ea5.svg)]()
[![PyTorch](https://img.shields.io/badge/PyTorch-2.x-ee4c2c.svg)]()

八个项目：内潮代理模型、LSTM 潮位缺测补全、F3 地震相分割、BMS 时序异常检测、NOAA 公开数据复现、PINN 复现 KdV 内孤立波、PINN 解频域内潮边值问题、海洋视觉感知（SAR 船舶检测、SAR 内波检测、海上视频多目标跟踪）。每个项目目录里有独立 README，写清数据、方法、结果和适用范围。

带结果图的总览页见 [PORTFOLIO.md](PORTFOLIO.md)。数据和权重不进仓库，各项目 README 给出下载或生成方式。

---

## 1. 八个项目

| # | 目录 | 项目 | 问题类型 | 主要结果 |
|---|---|---|---|---|
| 01 | [`projects/01_internal_tide_surrogate`](projects/01_internal_tide_surrogate/) | 内潮代理模型（CELT + 残差网络） | 物理场代理 / 时空重建 | r09 留出断面 teacher-forced **R² 0.945**（CELT 基线 −1.038）；自由运行 2–3 天内可用 |
| 02 | [`projects/02_tide_gap_filling`](projects/02_tide_gap_filling/) | LSTM 潮位缺测补全 | 时间序列插补 | 长缺口 RMSE **1.014 → 0.51±0.03 m**（递归 → 整块，3 次重复；单次最好 0.477）；加入缺口内邻站残差 + 流量降水后 **0.090 m**、短缺口 0.094 m（见 `external_covariates/`） |
| 03 | [`projects/03_f3_facies_segmentation`](projects/03_f3_facies_segmentation/) | F3 地震相语义分割 | 图像语义分割 | 外推块 mIoU **0.830**（深度查表基线 0.557）；跨方向零样本 0.870 |
| 04 | [`projects/04_bms_anomaly_detection`](projects/04_bms_anomaly_detection/) | BMS 异常检测与边缘部署 | 时序异常 + 部署 | 段级召回 **0.978**；U-Net INT8 静态量化 **14.7 ms/帧、0.40 MB** |
| 05 | [`projects/05_noaa_public_data`](projects/05_noaa_public_data/) | 公开数据双项目（P1 潮位补全 / P2 海温场重构） | 补全 + 空间重构 | 7 天缺口 **2.8 cm**、87 天 4.7 cm；SST 重构 RMSE **0.535 → 0.164 ℃** |
| 06 | [`projects/06_pinn_kdv_isw`](projects/06_pinn_kdv_isw/) | PINN 复现：两层流体 KdV 内孤立波 | 物理约束神经网络 / 反问题 | 反演 ρ 误差 **0.02%**、h1/h2 1.60%、场 relL2 0.0033；算子 MAE 3.1e-4–5.5e-4（100 组） |
| 07 | [`projects/07_pinn_freq_tide`](projects/07_pinn_freq_tide/) | PINN 解频域内潮边值问题 | 边值问题 PINN | 预条件残差 + mask 归一化后 S5 断面 relL2 **0.0171–0.0329**（eps 0–0.1）；3D NY=16 **0.0191**；路线 B 留出 mean 0.0545 |
| 08 | [`projects/08_marine_vision`](projects/08_marine_vision/) | 海洋视觉感知（SAR 船舶 / SAR 内波 / 海上视频 MOT） | 目标检测 + 多目标跟踪 | SAR 船舶混合训练 HRSID AP50 **0.869**、SSDD **0.973**；SAR 内波 test AP50 **0.807**；SMD 类别无关 AP50 0.539、跟踪 MOTA 0.23 / IDF1 0.54 |

每个项目目录里有独立 README（问题、数据、方法、结果、适用范围、复现入口），本文只做索引。

**从零教学 notebook**（每个项目 `notebooks/` 下，内核 `celt_env`，都带执行输出）：01 `从零做CELT残差模型`、02 `从零完成潮位缺测补全`、03 `从零完成地震相分割`、04 `从零补齐BMS算法三件套`、05 `从零完成潮位补全项目` + `从零完成海温场重构`、06 `从零复现PINN解KdV内孤立波`、07 `从零复现PINN解频域内潮`、08 `从零完成SAR船舶检测` + `从零完成SAR内波检测` + `从零完成海上视频检测与跟踪` + `ONNX导出与推理延迟测试`。

---

## 2. 三个共同点

1. **物理先验 + 网络残差**：内潮用 CELT/SCHISM 骨架，潮位用 6 分潮调和，网络学习剩余的残差，模型最差退化为物理基线；PINN 两个项目直接用 PDE 残差约束网络。
2. **先定评测口径**：数据切分、误差口径、对照基线写在跑模型之前。仓库里记录了踩到的口径问题：调和拟合漏常数项、掩码语义写反（True=考题）、随机切分让相邻测线泄漏、拿残差误差直接与整场误差比较。
3. **负结果一并保留**：0.5 个百分点的差异按噪声处理，不写成涨点；不成立的方案和正结果一起留在仓库里。

---

## 3. 知识库（`docs/`）

参考笔记、文献梳理和方法说明放在这里，与代码同仓库，方便对照数字。

| 文件 | 内容 | 用途 |
|---|---|---|
| [`docs/01_四项目理解地图.md`](docs/01_四项目理解地图.md) | 每个项目的四层说明（一句话 / 三句话 / 30 秒 / 3 分钟）、数字速查、常见问题 | 快速回顾 |
| [`docs/03_文献地图.md`](docs/03_文献地图.md) | 每个方法对应的文献、本项目相对文献的差异、还缺什么 | 写论文、查依据 |
| [`docs/04_资料地图与项目结合.md`](docs/04_资料地图与项目结合.md) | 课程、书、论文与项目的对应关系 | 补基础 |
| [`docs/05_两项目详细讲解.md`](docs/05_两项目详细讲解.md) | LSTM 潮位与 CELT 内潮从头到尾的完整推导 | 深入讨论前 |
| [`docs/06_海底地貌识别_文献综述.md`](docs/06_海底地貌识别_文献综述.md) | 海底地貌识别方向的文献梳理 | 方向调研 |
| [`docs/小论文/`](docs/小论文/) | 四个项目各一篇叙事 + 一篇教学，共 9 篇 | 作品集、复现指导 |
| [`projects/06_pinn_kdv_isw/README.md`](projects/06_pinn_kdv_isw/README.md) | KdV 内孤立波 PINN：反问题、双解现象、解算子学习 | PINN 复现 |
| [`projects/07_pinn_freq_tide/README.md`](projects/07_pinn_freq_tide/README.md) | 频域内潮 PINN：预条件残差、mask 归一化、3D 条件化、反演与路线 B | 边值问题记录 |
| [`projects/08_marine_vision/README.md`](projects/08_marine_vision/README.md) | 海洋视觉感知：SAR 船舶检测、SAR 内波检测、海上视频检测与跟踪的三份记录 | 视觉任务汇总 |

---

## 4. 目录结构

```
ml-portfolio/
├── projects/
│   ├── 01_internal_tide_surrogate/   # 内潮代理：CELT 残差 + 多断面 LSTM
│   │   ├── src/ scripts/ docs/ results/ notebooks/   # 代码、实验文档、结果图、从零教学 notebook
│   ├── 02_tide_gap_filling/          # 潮位补全：调和 + LSTM 残差 + 共形区间
│   │   ├── src/ app.py predict.py step*.py notebooks/
│   ├── 03_f3_facies_segmentation/    # F3 分割：三种切分口径对照
│   │   ├── src/ notebooks/ results/
│   ├── 04_bms_anomaly_detection/     # BMS：边缘预算 + LSTM-AE + 自监督
│   │   ├── 01_边缘预算.py 02_异常检测.py 03_自监督预训练.py results/onnx
│   ├── 05_noaa_public_data/          # 公开数据：P1 潮位补全 + P2 SST 重构
│   │   ├── p1_潮位补全/ p2_SST重构/ src/ figures/ outputs/ notebooks/
│   ├── 06_pinn_kdv_isw/              # PINN 复现 KdV 内孤立波：反演 + 解算子
│   │   ├── 01_inverse_pinn.py 02_operator_kdv.py docs/ notebooks/
│   ├── 07_pinn_freq_tide/            # 频域内潮 PINN：预条件残差 + 3D 条件化 + 路线 B
│   │   ├── 01_fd_reference.py … 59_cond_feature_probe.py docs/ notebooks/
│   └── 08_marine_vision/             # 海洋视觉感知：SAR 船舶 / SAR 内波 / 海上视频 MOT
│       ├── sar_ship_detection/ sar_internal_wave/ maritime_video_mot/
├── docs/                              # 知识库（见上一节）
└── README.md
```

---

## 5. 数据与复现

**数据不进仓库**（F3 与公开数据两项约 4 GB，内潮项目的 SCHISM 算例另有十几 GB），每个项目 README 写了下载地址与重建脚本。

| 项目 | 数据来源 | 重建方式 |
|---|---|---|
| 01 内潮代理 | 自建 SCHISM 2DV 算例（本地生成） | `docs/01_全流程拆解与跟练.md` Step 0–9 |
| 02 潮位补全 | Columbia River 河口 5 站逐时水位（主站 Lview，61,368 h） | `step1_读数据.py` 起按序号执行 |
| 03 F3 分割 | Zenodo 1471548（CC-BY 4.0） | `src/dl_f3.sh` + `src/train.py` |
| 04 BMS | 复用潮位项目 61,368 h 实测序列，注入 46 个异常事件 | `01_边缘预算.py` → `02_异常检测.py` → `03_自监督预训练.py` |
| 05 公开数据 | NOAA CO-OPS / OISST v2.1 / NCEP R1 | `一键复现.sh` |
| 06 PINN KdV | KdV 解析孤立波解（脚本内生成，无外部数据） | `01_inverse_pinn.py`、`02_operator_kdv.py` |
| 07 频域内潮 PINN | MITgcm 陆坡算例 S5 的网格与层结（`../mitgcm-slope/sec_S5_lin`） | `07_fd_damped.py`、`15_fd_damped_refined.py` 生成 FD 参考解；算例文件需自备 |
| 08 海洋视觉感知 | SSDD、HRSID、S1-IW-2023、SMD | 各子项目 README 的 `scripts/` 与 `src/`：下载、转 YOLO、训练和评估 |

依赖写在各自项目的 `requirements.txt` 里；01、02 在 Apple Silicon（MPS）和 CPU 上都跑过。

---

## 6. 数字口径

同一个项目在仓库里会出现多个数字，各自对应不同的测试集或统计方式，不能混着引用：

- 01 内潮：R² 0.945 是 teacher-forced 口径；自由运行 R² 为 0.27–0.69，适用 2–3 天内的推进。
- 02 潮位：短缺口 0.207 m 和长缺口 0.51±0.03 m 来自两套不同的缺口样本，不能取平均；递归 1.014 m 是在同一套长缺口样本上的基线。0.477 m 是单次运行的最好值，三次重复为 0.483 / 0.546 / 0.498，对外报 0.51±0.03。 0.090 m 是加入缺口内邻站残差、USGS 流量与降水协变量后的单种子结果（LSTM + 邻站 + 流量降水，R² 0.980），前提是单站故障时这些协变量在缺口期仍可观测；多站同时缺测时退回 0.477–0.51 m 的单站整块模型。
- 03 F3：0.975 来自随机切分，0.830 是外推块的结果，两者相差 0.145，其中既有相邻测线自相关带来的偏高，也有测试块本身更难的因素。
- 05 公开数据：P1 的 2.8 cm / 4.7 cm 是已知缺口内的补全误差，任务是在历史缺测时段插值，不涉及未来预报。短缺口上它不如“调和 + 插值”，这由数据本身的特点决定。
- 06 PINN KdV：反问题两次运行从不同初值出发，分别落到两个给出同一 η(x,t) 的参数解，两个结果都要带初值说明，不能只引用其中一个。算子学习 MAE 只在论文给定的 5 组测试参数上统计。
- 07 频域内潮：relL2 都是相对 FD 参考解算的。2D 主结果 0.0171（eps=0.05，mask 归一化）到 0.0329（eps=0，30000 步）对应不同阻尼与训练步数；3D NY=16 的 0.0191 是 12000 步单次结果；路线 B 的 0.0545 是 25 个断面 5 折留出的平均误差；条件化 3D 的 0.0734（a05+a30 联合）和零样本 a15 0.0757 只在 S5×8 列、指定地形集合上验证过，未见地形形状与幅度外推仍失效。
- 08 海洋视觉：SAR 船舶的 0.869/0.973 是混合训练 20 轮的 HRSID test AP50 与 SSDD test AP50，单域微调回测 SSDD 会掉到 0.753；SAR 内波的 0.807 是 50 epoch 基线在 COCO test 口径的 AP50，100 epoch 只在 YOLO 内部 val 上涨、COCO test 降到 0.769；海上视频的 5 类 mAP50 0.133 和类别无关 AP50 0.539 是两套口径，跟踪汇总 0.23 来自自写简化 CLEAR MOT，只用于项目内对比。

---

## 7. 维护约定

- 一个项目一个目录，目录名 `编号_英文短名`，编号即阅读顺序。
- 原始项目仍在各自目录里跑（数据和权重都在那），本仓库是发布快照；改完用 `bash tools/sync_projects.sh 02` 这样按编号同步，再提交。
- 每个项目必须有 README，至少写清：问题、数据、方法、结果（带口径）、适用范围（哪里不成立）、复现入口。
- 数据（`data/`）、权重（`*.pt`）、中间数组（`*.npz`/`*.npy`）、大图（`*.pdf` 历史件）一律不入库。
- 新增实验先写进项目 `docs/` 的实验台账，再改代码；负结果同样提交。

---

## 8. 许可

- **代码**：MIT（见 [`LICENSE`](LICENSE)）。可自由使用、修改、分发，保留版权声明即可。
- **文档与图件**（`docs/`、各项目 `README` 与方法说明）：CC BY-NC-SA 4.0。非商业使用，转载或改编请署名并以相同方式共享。

引用本项目的方法或数字，请注明出处。