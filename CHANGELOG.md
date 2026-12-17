# 更新记录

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
