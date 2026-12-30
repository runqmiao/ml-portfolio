# 更新记录

## v1.3.1 — 2026-12-30

- 02 LSTM 潮位补全新增 `external_covariates/`：三邻站残差 + USGS 流量 + 7 日降水协变量的长缺口优化实验，含脚本、结果表、对比图与说明。
- 长缺口 RMSE 从整块三通道 0.477 m 降到 0.090 m（R² 0.980），短缺口 0.094 m；补充前提与局限说明。
- 根 README、`PORTFOLIO.md`、`docs/README.md` 与 `docs/assets/02_covariates.png` 同步更新。

## v1.3.0 — 2026-12-30

- 新增 `projects/08_marine_vision`：海洋视觉感知三个子项目（SAR 船舶检测、SAR 内波检测、海上视频检测与多目标跟踪）的源码、教学 notebook、文档、结果摘要与配图。
- 清理三个子项目 README / docs / notebook 中的非项目表述，并将文档命令里的本机绝对路径改为通用命令。
- 根 README、`PORTFOLIO.md`、`docs/README.md` 扩展到八个项目，新增 `docs/assets/08_marine_ship.png`、`08_marine_wave.png`、`08_marine_mot.png`。
- `tools/sync_projects.sh` 增加 08 海洋视觉的三子项目同步与结果摘要筛选。

## v1.2.0 — 2026-12-19

- 更新 `projects/07_pinn_freq_tide` 到完成版：同步 59 个脚本、README 与 docs 图件（此前为 16 个脚本的进行中快照）。
- 07 项目补充第 6–19 轮内容：预条件残差 PINN（ILU）、mask 归一化、3D 与 NY=16、地形条件化 3D、路线 B 频域 PINO、稀疏观测反演。
- 主要数字：2D S5 断面 relL2 0.0171–0.0329（不同 eps / 步数），3D NY=16 0.0191，路线 B 5 折留出 mean 0.0545，地形条件化 {a05,a30} 0.0734、零样本 a15 0.0757。
- 根 README、`PORTFOLIO.md`、`docs/README.md` 同步更新，配图换为 `docs/assets/07_precond_masknorm.png`、`docs/assets/07_round19_cond.png`。

## v1.1.0 — 2026-12-17

- 新增 `projects/06_pinn_kdv_isw`：复现 arXiv:2506.14236 的两层流体 KdV 内孤立波 PINN（反问题 Case (b)、双解现象、解算子学习）。
- 新增 `projects/07_pinn_freq_tide`：频域内潮边值问题 PINN（路线 A）的实验脚本与记录，项目进行中，当前最好 relL2 0.547，尚未收敛。
- 两个新项目补充 README、requirements、.gitignore，并在各自目录初始化 Git。
- `tools/sync_projects.sh` 支持 06、07 两个新项目。
- 根 README、`PORTFOLIO.md` 扩充为七个项目，新增 `docs/assets/06_kdv_repro.png`、`docs/assets/07_damped_round3.png` 两张配图。

## v1.0.1 — 2026-12-16

- 新增 `PORTFOLIO.md`：五个项目的作品集页，含断面分布、缺口补全、切分对照、边缘预算、海温重构五组结果图。
- 新增 `docs/assets/` 配图目录。
- 重绘 BMS 边缘预算图，去掉 100 ms 门槛标线与标注；同步更新 notebook 内的图。
- 若干文档措辞调整。
- 新增本文件。

## v1.0.0 — 2026-12-16

首次发布。

- 五个项目纳入同一仓库：内潮代理模型、LSTM 潮位缺测补全、F3 地震相分割、BMS 时序异常检测与边缘部署、NOAA 公开数据复现。
- 每个项目保留 README、脚本、结果图与模型卡；原始数据、权重、NetCDF/tif 不入库。
- `docs/` 收入四项目理解地图、文献地图、资料地图、两项目详细讲解、海底地貌识别综述，以及四个项目各一篇叙事与教学小论文。
- `tools/sync_projects.sh` 支持按编号把源目录重新同步进仓库。
- 代码采用 MIT 许可，文档采用 CC BY-NC-SA 4.0。
