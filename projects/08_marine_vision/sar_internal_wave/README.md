# SAR 海洋内波检测：S1-IW-2023（YOLO11s 基线 + 100 epoch 延长实验）

面向海洋遥感视觉感知的**内波（internal wave）检测**项目：在公开数据集 **S1-IW-2023**（Sentinel-1 SAR，2014–2023，全球内波，CC BY 4.0）上训练 YOLO11s 检测基线，按 COCO 口径给出 val / test / 分层指标，并做失败样例分析。任务形式与通用 CV 目标检测完全一致，数据与误差分析结合物理海洋背景（内波波包、条纹、低对比度与类内波干扰）。

> 环境：`python`（Python 3.11 / torch 2.15 MPS / ultralytics 8.4.254 / pycocotools）

## 结果速览

**1）数据与任务（S1-IW-2023，官方划分）**

| split | 图片数 | 内波框 | 每图框数（均值 / 最大） | 框中位宽×高（px） | 框面积 / 图面积中位数 |
|---|---:|---:|---:|---:|---:|
| train | 593 | 814 | 1.37 / 5 | 418 × 759 | 28.8% |
| val | 75 | 111 | 1.48 / 4 | 401 × 790 | 29.3% |
| test | 74 | 108 | 1.46 / 3 | 413 × 732 | 29.6% |

- 全部 742 张接近 **1024×1024**（741 张 1024×1024 + 1 张 1023×1024）、RGB（SAR 灰度图转存），**无 MD5 重复**、无缺失文件、三个 split 文件名无重叠；每张图至少 1 个内波框。
- 标注为 COCO 格式，`categories` 只有 1 类 `internal wave`；`bbox` 与矩形 `segmentation` 外接框重合，用来包住内波波包区域。**框都很大**（中位边长 ~550 px），COCO 的 small / medium 分项无样本（输出 `-1`），看 **AP50 / AP75 / AP50-95** 即可。
- 83% 的框是竖向（高 > 宽），少数横向/近方形（`fig02`）。

**2）COCO 口径主结果**（conf=0.001，NMS IoU=0.7，max_det=300，imgsz=640）

| 子集 | 图数 | GT 框 | 预测框 | AP@.5:.95 | AP50 | AP75 |
|---|---:|---:|---:|---:|---:|---:|
| val_all | 75 | 111 | 5480 | 0.449 | 0.770 | 0.437 |
| test_all | 74 | 108 | 5084 | **0.508** | **0.807** | **0.561** |
| test_single（单内波图） | 42 | 42 | 2965 | 0.572 | 0.884 | 0.689 |
| test_multi（多内波图） | 32 | 66 | 2119 | 0.480 | 0.779 | 0.491 |
| test_tall（竖条主导） | 58 | 84 | 3352 | 0.528 | 0.821 | 0.578 |
| test_wide（横条主导） | 10 | 12 | 1299 | 0.529 | 0.738 | 0.720 |

- **单内波图明显好于多内波图**：AP50 0.884 vs 0.779，AP50-95 0.572 vs 0.480；多波包场景容易出现框合并/碎片化（见 `fig06`）。
- 竖条 vs 横条整体相当，但横条样本只有 10 张 / 12 框，数值波动大，只能当参考。
- 固定阈值下的检测精度（自写 IoU 匹配，IoU≥0.5）：conf≥0.25 时 TP 84 / FP 26 / FN 24，P = 0.764、R = 0.778、F1 = 0.771、匹配框平均 IoU = 0.803；conf≥0.5 时 P = 0.925、R = 0.574、F1 = 0.709。阈值扫描显示 **F1 最优工作点就在 conf=0.25**（`fig07`、`results/threshold_analysis.json`）；默认展示阈值建议 0.25–0.35，0.5 以上偏保守。
- Ultralytics 验证输出速度：MPS 推理约 **8.9 ms / 张**（imgsz=640）。

**3）训练与收敛**

- 模型：YOLO11s（COCO 预训练 `weights/yolo11s.pt`，约 9.4M 参数 / 21 GFLOPs）
- 训练：`src/train_yolo.py`，50 epochs，imgsz 640，batch 16，MPS，AdamW（`optimizer=auto`，lr≈0.002 + warmup 3 epoch），seed 0、deterministic、关 AMP；增强关 HSV，开 fliplr/flipud 0.5、mosaic 1.0（最后 10 epoch 关 mosaic）；patience 20
- 实跑：**1796.75 s（29.9 min）**，无早停，**best epoch 50**（验证集 P 0.819 / R 0.694 / mAP50 0.812 / mAP50-95 0.473）
- 曲线仍在上升（`fig03`）：50 轮只是可复现的基线，**不是极限**；后续已做 100 epoch 延长实验（见下方第 4 节）。

**4）延长训练实验（50 → 100 epoch，续训 50 轮）**

从 50 epoch 的 `best.pt` 续训 50 轮（总计 100）：`lr0=0.0008`、`lrf=0.01`、`warmup_epochs=1`、`close_mosaic=5`，并修正了 Ultralytics `optimizer="auto"` 会忽略 `--lr0` 的问题（显式指定 `AdamW`）。完整记录见 `results/runs/yolo11s_s1iw_640_e100/` 与 `results/eval_yolo11s_s1iw_640_e100/`，对比图见 `fig08`，失败样例复核见 `fig09`。

| 口径 / 子集 | baseline 50 ep | E100 | 变化 |
|---|---:|---:|---:|
| YOLO 内部 val mAP50-95（max_det=300） | 0.473 | **0.529** | +0.056 |
| YOLO 内部 test mAP50-95（max_det=300） | 0.539 | **0.551** | +0.013 |
| COCO val AP50-95（maxDets=100） | 0.449 | 0.449 | 0.000 |
| **COCO test AP50-95（maxDets=100，主口径）** | **0.508** | 0.454 | −0.054 |
| COCO test AP50 | **0.807** | 0.769 | −0.038 |
| COCO test AP75 | **0.561** | 0.473 | −0.088 |
| test 单内波 / 多内波 AP50-95 | 0.572 / 0.480 | 0.532 / 0.414 | 均下降 |
| test 竖条 / 横条 AP50-95 | 0.528 / 0.529 | 0.489 / 0.345 | 均下降 |

- E100 的最佳验证 checkpoint 出现在续训第 26 轮（累计 76 轮，val mAP50-95 0.529 > baseline 0.473），**YOLO 内部指标看是涨了**；但换回与基线完全相同的 COCO 口径（`maxDets=100`），val 持平、test 反而下降，且所有 test 分层都降。结论：**E100 的“提升”对评估口径敏感，不能算稳健涨点；项目默认模型仍用 50 epoch 基线**。
- 原因线索：E100 的预测框数量更多（test 5084 → 6206），在每图 100 框上限下更容易被低分 FP 挤掉；同时 val 只有 75 图 / 111 框，按 val 选 checkpoint 噪声大。这件事本身是很好的实验记录：**换 checkpoint 选择口径前先固定评估协议**。
- 失败样例复核（`fig09`，conf≥0.25）：453/742 仍然漏检，739 仍然把两框合并；465 碎片化从 4 框降到 3 框，问题没有实质解决。

![S1-IW-2023 样例](figures/fig01_s1iw_samples.png)
![S1-IW-2023 数据体检](figures/fig02_s1iw_stats.png)
![训练曲线](figures/fig03_training_curves.png)
![测试预测样例](figures/fig04_test_predictions.png)
![测试分层指标](figures/fig05_subset_metrics.png)
![失败样例](figures/fig06_failure_cases.png)
![置信度阈值分析](figures/fig07_threshold_analysis.png)
![50→100 epoch 对比](figures/fig08_e100_comparison.png)
![E100 失败样例复核](figures/fig09_e100_failure_cases.png)
![单图推理 demo](results/demo_inference/451_pred.jpg)

## 数据

| 项目 | 内容 |
|---|---|
| 数据集 | **S1-IW-2023 Dataset (Ocean Internal Wave Dataset)**，Zenodo record [11090328](https://zenodo.org/records/11090328)，DOI `10.5281/zenodo.11090328`，CC BY 4.0 |
| 原始文件 | `IW_Image.zip`（464,254,883 B）+ `Annotation.zip`（36,787 B） |
| 图像 | `data/raw/IW_Image/1.jpg … 742.jpg`，1024×1024，RGB（灰度三通道相同） |
| 标注 | `data/raw/Annotation/instances_{train,val,test}.json`，COCO bbox + 矩形 polygon，单类 `internal wave` |
| 划分 | 官方 train 593 / val 75 / test 74；**test 只用于最终报数** |
| 下载 | `scripts/download_s1iw.py`：Zenodo 单连接只有 ~25–40 KB/s，用 16 线程 Range 分块下载 + 校验大小，约 7 分钟拉完（实测 432 s） |

**数据体检关键发现**（`src/eda.py` → `results/eda_summary.json`、`figures/fig01–02`）

- 742 张全部 1024×1024，`train` 中 592 张 1024×1024、1 张 1023×1024（不影响，标注归一化按各自宽高处理）。
- 每图框数：train 1–5（均值 1.37），val 1–4（1.48），test 1–3（1.46）。
- 框面积占比分布很宽：最小 0.75%，最大 98.35%，中位 28.8% → 既有“整幅图都是内波”的大框，也有窄条小框。
- 无 MD5 重复图；split 之间无文件名重叠；图像与标注完全对齐（无缺图）。
- 注意：数据集**没有海域/经纬度/成像时间元数据**，所以“南海 vs 安达曼海”的跨海域分层暂时做不了；若后续想补，需要回到原始 Sentinel-1 产品（Zenodo 页面/论文只给数据 DOI，没有逐图来源表）。

## 方法

- **数据转换**（`src/prepare_dataset.py`）：COCO bbox → YOLO HBB 归一化标签，图片用符号链接，输出 `data/processed/s1iw_yolo/{images,labels}/{train,val,test}` + `s1iw.yaml` + `splits.json`。
- **模型**：YOLO11s（`src/train_yolo.py`），1 类，输出 HBB。
- **训练超参**：见上方“训练与收敛”；主配置与船舶项目保持一致，便于跨项目对比。
- **评估**（`src/eval_coco.py`）：pycocotools `bbox` 口径，`conf=0.001`、`iou=0.7`、`max_det=300`、`imgsz=640`；同时输出 val/test 全量 + test 分层（单/多内波、竖条/横条）。
- **可视化**（`src/visualize.py`）：训练曲线、6 张 test 预测样例（3 单 + 3 多）、分层指标柱状图、4 张失败样例。
- **阈值分析**（`src/threshold_analysis.py`）：test 上按 0.02–0.95 扫描 conf，贪心 IoU=0.5 匹配算 P/R/F1/匹配 IoU，画阈值曲线与 PR 曲线（`fig07`）；F1 最优 conf=0.25（0.771）。
- **单图推理**（`src/demo_inference.py`）：输出带框图 + `predictions.json`，示例：`451.jpg` 预测 2 框（conf 0.67 / 0.31）。

## 失败样例与物理视角的误差分析

`fig06` 选了 4 张典型失败图（conf≥0.25）：

| 图片 | 现象 | 可能原因（结合 SAR 成像/内波形态） |
|---|---|---|
| 453.jpg | GT 1，预测 0 | 海面杂波/明暗斑块强，内波条纹对比度低，模型更保守 |
| 742.jpg | GT 1，预测 0 | 内波包很小、很淡（右下角），在 640 下进一步缩小后丢失 |
| 465.jpg | GT 1，预测 4 | 同一波包被拆成多块：波包内部条纹间距大 / 方向变化，模型切成若干子区域 |
| 739.jpg | GT 2，预测 1 | 两个相邻波包/波群被合并成一个大框：它们空间上紧邻、方向一致 |

可继续做的分析：
- **置信度阈值曲线**：test 上 P/R 随阈值变化（0.25 → P 0.764/R 0.778；0.5 → P 0.925/R 0.574），用于选业务阈值。
- **物理可解释性**：对预测框内的条纹做方向估计（结构张量 / Radon 变换），输出波峰线方向和波包尺度；这是后续“检测 → 物理参数”的加分点。

## 复现命令

```bash
cd sar_internal_wave
PY=python

# 1) 下载（已下好可跳过）
$PY scripts/download_s1iw.py --workers 16

# 2) 数据体检 & 转 YOLO
$PY src/eda.py
$PY src/prepare_dataset.py

# 3) 训练基线（约 30 min，MPS 单进程）
$PY src/train_yolo.py --epochs 50 --imgsz 640 --batch 16 --device mps

# 3b) 延长训练 50→100 epoch（从基线 best.pt 续训，约 32 min）
$PY src/train_yolo.py --model results/runs/yolo11s_s1iw_640/weights/best.pt \
  --epochs 50 --name yolo11s_s1iw_640_e100 --lr0 0.0008 --lrf 0.01 \
  --warmup-epochs 1 --close-mosaic 5 --patience 30 --batch 16 --imgsz 640 --device mps

# 4) COCO 评估（val + test + 分层）
$PY src/eval_coco.py --weights results/runs/yolo11s_s1iw_640/weights/best.pt --tag yolo11s_s1iw_640
$PY src/eval_coco.py --weights results/runs/yolo11s_s1iw_640_e100/weights/best.pt --tag yolo11s_s1iw_640_e100

# 5) 图 + 失败样例 + 阈值分析 + 延长训练对比
$PY src/visualize.py
$PY src/threshold_analysis.py
$PY src/eval_extended.py

# 6) 单图推理 demo
$PY src/demo_inference.py --weights results/runs/yolo11s_s1iw_640/weights/best.pt \
  --source data/raw/IW_Image/451.jpg --conf 0.25 --out results/demo_inference
```

## 踩坑记录

1. **Zenodo 单连接极慢**：curl 单线程约 25–40 KB/s，444 MB 要 3 小时以上，并且 `--max-time` 重试会从头开始。`scripts/download_s1iw.py` 用 16 线程 Range 分块（每块 4 MB、失败重试 5 次、最后拼装并校验 464,254,883 字节）压到 7 分钟左右；下载后删掉了分块目录。
2. **COCO image_id 不要重新编号**：分层评估时子集过滤如果重新编号 image_id，预测与 GT 对不上会全错；`src/eval_coco.py` 保留原始 `image_id`，用 `keep_ids` 过滤。
3. **全部框都是 large**：S1-IW 的框中位边长约 550 px，COCO 的 AP_small / AP_medium 无样本（`-1`），写报告不要把它当成 0。
4. **val 只有 75 张 / 111 框**：单轮 val mAP 抖动大，早停/选模型噪声大；test 只做最终报数，不参与调参。
5. **best epoch = 50**：50 轮结束时 val mAP 还在升，说明预算偏短；如果要拿更好数字，优先延长训练而不是继续调小参数。
6. **warmup 期指标塌到 0**：`optimizer=auto` 给 AdamW lr≈0.002，第 2–3 epoch 验证分类损失爆到 14.4 / 3432.7，mAP 接近 0；第 7 轮（mAP50 0.079）后逐步恢复并稳定上升。属高学习率 + warmup 的训练动态，不需要怀疑标签；若重训可把 `lr0` 降到 8e-4。
7. **MPS deterministic 警告**：`scatter_reduce_mps` / `index_put_with_accumulate_mps` 无 deterministic 实现，只是 warning，训练/评估正常完成。
8. **预测框 JSON 与评估口径一致**：`eval_coco.py` 显式传 `conf=0.001, iou=0.7, max_det=300`（`model.predict` 默认 `iou=0.5, max_det=1000` 会得到不同框数）。
9. **本机 MPS 只跑一个进程**：训练/评估不要并发；训练结束后已确认 `ps` 无残留（PID 12138 已退出）。
10. **`optimizer="auto"` 会忽略 `--lr0`**：第一次续训时日志明确打印 ignoring lr0 并强制 AdamW lr=0.002，训练约 20 分钟后停止；现 `train_yolo.py` 在传入 `--lr0` 时强制 `optimizer="AdamW"`，日志确认 `AdamW(lr=0.0008, momentum=0.937)`。废弃 run 保留在 `results/runs/_aborted_yolo11s_s1iw_640_e100_autolr/`。
11. **评估口径要锁死**：YOLO 内部 val（`max_det=300`）与 pycocotools COCO（`maxDets=100`）在低 conf 下会给出不同 AP；E100 在 YOLO 内部 val 从 0.473 涨到 0.529，但 COCO test 从 0.508 掉到 0.454。项目主表统一用 `eval_coco.py` 的 COCO 口径，比较模型时不要混用两套数字。

## 后续改进（按性价比排序）

1. ~~延长训练到 100 epoch~~ **已做，结论见第 4 节**：按 COCO 口径没有稳健涨点，暂不再堆 epoch；下一步试 `imgsz=1024`（batch 8）或更强增强，并且本次续训显示 val 太小、checkpoint 选择噪声大，若要再调参应使用固定多 seed 或 K 折。
2. **imgsz=1024**：原始图像 1024，640 会缩掉细节（742.jpg 的小/淡内波包就是典型漏检）；MPS 内存要降到 batch 8。
3. **分割分支**：数据集自带 polygon（虽然当前是矩形），可做 U-Net / SegFormer 的像素级分割对照，补充分割任务对照；也可把检测框转成弱监督 mask 做波包范围细化。
4. **方向/物理参数回归**：在检测框内用结构张量/Radon 估计主条纹方向与波长，把“内波检测”升级为“内波参数提取”。
5. **难负样本**：引入船尾迹、溢油、风条纹、低风速暗斑图（可从 SSPDD/溢油数据或原始 Sentinel-1 裁切）做负样本训练，降低误检。
6. **部署**：ONNX 导出 + onnxruntime CPU 时延（接在船舶项目后面，一起补充部署侧时延测试）。

## 目录结构

```
sar_internal_wave/
├── README.md
├── notebooks/从零完成SAR内波检测.ipynb   # 可运行教学演示（已执行，11 个代码单元）
├── docs/教学全流程.md                     # 教学文字版（0–11 节 + 分层练习）
├── data/
│   ├── raw/{IW_Image,Annotation,*.zip}    # 原始数据（zip 可删）
│   └── processed/s1iw_yolo/               # YOLO 格式 + s1iw.yaml + splits.json
├── src/
│   ├── eda.py                             # 数据体检 + fig01/02
│   ├── prepare_dataset.py                 # COCO → YOLO
│   ├── train_yolo.py                      # YOLO11s 基线训练
│   ├── eval_coco.py                       # COCO 评估 + 分层
│   ├── visualize.py                       # 训练曲线 / 预测样例 / 分层柱状图 / 失败样例
│   ├── threshold_analysis.py              # 置信度阈值扫描 + PR/阈值曲线
│   ├── eval_extended.py                   # 50→100 epoch 对比图 + 失败样例复核
│   └── demo_inference.py                  # 单图/目录推理 demo
├── scripts/download_s1iw.py               # 多线程 Range 下载
├── weights/yolo11s.pt                     # COCO 预训练权重
├── figures/fig01–fig09                    # 数据/训练/评估/失败样例/阈值分析/延长实验
└── results/
    ├── eda_summary.json
    ├── threshold_analysis.json            # 阈值扫描结果（best F1 / key thresholds / sweep）
    ├── runs/yolo11s_s1iw_640/             # 基线 best.pt / last.pt / results.csv / plots
    ├── runs/yolo11s_s1iw_640_e100/        # 延长训练 best.pt / last.pt / results.csv / plots
    ├── eval_yolo11s_s1iw_640/             # eval_summary.json/md、preds_{val,test}.json
    ├── eval_yolo11s_s1iw_640_e100/        # 延长训练同口径评估
    ├── demo_inference/451_pred.jpg + predictions.json
    └── logs/                              # 训练 / 评估 / 可视化 / 阈值分析日志
```