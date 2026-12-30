# 海洋视觉感知：SAR 船舶检测、SAR 内波检测与海上视频多目标跟踪

这个目录包含三个海洋场景的视觉任务，模型都是 YOLO11s（Ultralytics），训练和评估在 Apple M3 Pro 的 MPS 上完成。三个子项目各自独立准备数据、训练和评估，指标都按 COCO 口径（pycocotools bbox）计算，数字后面注明数据集划分、口径和局限。

| 子项目 | 任务与数据 | 主要结果 | 目录 |
|---|---|---|---|
| SAR 船舶检测 | SSDD 基线 → HRSID 零样本/微调 → 两数据集混合训练 | 混合训练：HRSID test AP50 0.869 / AP50-95 0.556，SSDD test AP50 0.973 / AP50-95 0.668 | [`sar_ship_detection/`](sar_ship_detection/README.md) |
| SAR 内波检测 | S1-IW-2023 单类内波检测，YOLO11s 50 epoch 基线与 100 epoch 延长实验 | 主口径 test AP50 0.807 / AP50-95 0.508；100 epoch 在 YOLO 内部 val 涨、COCO test 反降 | [`sar_internal_wave/`](sar_internal_wave/README.md) |
| 海上视频检测与跟踪 | SMD 视频级划分，5 类检测 + ByteTrack / BoT-SORT 跟踪 + ONNX 导出 | test 5 类 mAP50 0.133，类别无关 AP50 0.539；跟踪汇总 MOTA 0.23 / IDF1 0.54；BoT-SORT 船载序列 MOTA 0.761 / IDF1 0.883 | [`maritime_video_mot/`](maritime_video_mot/README.md) |

## 各任务要点

### 1. SAR 船舶检测（SSDD → HRSID）

- **同分布基线**：YOLO11s 在 SSDD 官方 test（232 张 / 546 框）上 AP50 0.967、AP50-95 0.635；近岸子集 AP50 0.893，远海 0.993。
- **跨域**：SSDD 权重直接测 HRSID test（1121 张 / 3601 框）AP50 0.658、AP50-95 0.383，密集港区小目标漏检明显。
- **微调与遗忘**：在 HRSID train 上微调 20 轮后 HRSID test AP50 0.863 / AP50-95 0.560；同一权重回测 SSDD test 降到 AP50 0.753 / AP50-95 0.446。
- **混合训练**：SSDD train 812 + HRSID train 3922 一起训练 20 轮，HRSID AP50 0.869 / AP50-95 0.556，SSDD AP50 0.973 / AP50-95 0.668，两个域都保住了。
- **局限**：SSDD 基线训到 50/100 轮手动停止；微调和混合训练都是单种子、固定学习率，没有做混合比例、冻结 backbone 或 OBB/TTA 的消融。

![混合训练与单域微调对比](sar_ship_detection/figures/fig13_mixed_vs_single_domain.png)

### 2. SAR 内波检测（S1-IW-2023）

- **主结果**：50 epoch 基线在 COCO 口径 test（74 张 / 108 框）上 AP50 0.807、AP50-95 0.508、AP75 0.561；单内波图 AP50 0.884，多内波图 0.779。
- **阈值分析**：conf 扫描显示 F1 最优点在 0.25（P 0.764 / R 0.778 / F1 0.771）；阈值 0.5 时 P 0.925 / R 0.574。
- **延长训练**：续训到 100 epoch 后 YOLO 内部 val mAP50-95 从 0.473 升到 0.529，但同一批权重换回 COCO test 口径 AP50-95 从 0.508 降到 0.454。项目保留 50 epoch 作为默认模型，没有把这次续训当作稳定涨点。
- **失败样例**：4 张典型图表现为漏检、两个相邻波包合并、一个波包被拆成多个框；与海面杂波、低对比度和波包形态有关。

![50 与 100 epoch 口径对比](sar_internal_wave/figures/fig08_e100_comparison.png)

### 3. 海上视频目标检测与多目标跟踪（SMD）

- **检测**：SMD 63 个有标注视频按视频级划分 44 / 9 / 10，YOLO11s 训练 20 轮早停。test 5 类 mAP50 0.133；类别无关 AP50 0.539，vessel 单类 AP50 0.539。差距来自 buoy、small_boat 等长尾小目标和 ferry、speed_boat 类间混淆。
- **跟踪**：4 个 15 fps 序列，按统一的 IoU≥0.5 逐帧匹配评估 ByteTrack 与 BoT-SORT；汇总 MOTA 0.23、MOTP 0.74、IDF1 0.54，BoT-SORT 在船载序列上 MOTA 0.761、IDF1 0.883、零 IDSW。
- **关闭 mosaic 续训对照**：test 类别无关 AP50 0.539 → 0.584、阈值 F1 0.471 → 0.487，但 5 类 mAP 基本持平，val 5 类 AP50 从 0.436 降到 0.271，IDSW 变差，结果按正负两面保留。
- **ONNX 部署**：导出成功，opset 17，NMS 后 15 框一致，原始输出平均绝对误差 4.17e-05；本机 CPU 单帧 77.6 ms（PyTorch）对 75.3 ms（ONNX Runtime），约 1.03×，没有明显加速。
- **局限**：跟踪指标用自写简化 CLEAR MOT（IoU 匹配、MOTP 用 IoU 而非距离），只适合项目内对比；跟踪汇总受检测漏检影响大。

![关闭 mosaic 续训对比](maritime_video_mot/figures/fig09_smd_nomosaic8_comparison.png)

## 仓库保留内容

- 每个子项目保留 `src/`、`scripts/`、`figures/`、`notebooks/`、`docs/`、`README.md`，以及 `results/` 下的评估摘要、阈值和跟踪 JSON。
- 原始数据、训练权重、`results/runs/`、预测框大 JSON、demo 视频和 ONNX 模型没有提交，仓库只保留复现脚本和结果摘要。
- 三份教学 notebook 已经执行并带输出，可按各自 README 里的命令重新运行；`docs/教学全流程.md` 是对应的文字讲解。