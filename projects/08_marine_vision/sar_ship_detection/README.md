# SAR 船舶检测：SSDD → HRSID（YOLO11s 基线 + 跨域微调 + 混合训练）

面向海洋遥感视觉感知的船舶检测项目：在 **SSDD**（SAR Ship Detection Dataset）上训练 YOLO11s 基线并按 COCO 口径评估；用 **HRSID** 做跨数据集零样本检验；在 HRSID 上微调并回测 SSDD，量化「域适应 vs 遗忘」；最后用 **SSDD+HRSID 混合训练** 把两个域同时保住。附可运行教学 notebook 与教学文档。

> 环境：`python`（Python 3.11 / torch 2.15 MPS / ultralytics 8.4.254）

## 结果速览

**1）同分布测试（SSDD 官方 test，232 张 / 546 GT，COCO 口径）**

| 子集 | 图数 | GT 框 | AP@.5:.95 | AP50 | AP75 | AP_small | AP_medium | AP_large | AP50_small |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| test_all | 232 | 546 | 0.635 | 0.967 | 0.756 | 0.606 | 0.700 | 0.565 | 0.971 |
| test_inshore | 46 | 172 | 0.539 | 0.893 | 0.613 | 0.504 | 0.632 | 0.547 | 0.900 |
| test_offshore | 186 | 374 | 0.674 | 0.993 | 0.814 | 0.646 | 0.730 | 0.637 | 0.995 |
| test_nodup | 222 | 502 | 0.637 | 0.968 | 0.757 | 0.604 | 0.704 | 0.566 | 0.971 |

- `test_nodup`：去掉 10 张与 train 精确重复（MD5 相同）的测试图后的干净子集，指标与全量几乎一致 → 重复图未显著抬高分数。
- Ultralytics `val` 交叉核对（同权重、同 232 张）：P = 0.940，R = 0.916，mAP50 = 0.968，mAP50-95 = 0.640；M3 Pro（MPS）单张推理 12.8 ms。
- **近岸明显更难**：AP50 0.893 vs 远海 0.993，AP_small 0.504 vs 0.646（港区杂波、岸线干扰、目标更密）。

**2）跨数据集：零样本 vs HRSID 微调（HRSID test，1121 张 / 3601 GT）**

| 权重 | AP@.5:.95 | AP50 | AP75 | AP_small | AP_medium | AP_large | AP50_small |
|---|---:|---:|---:|---:|---:|---:|---:|
| SSDD 权重（零样本） | 0.383 | 0.658 | 0.402 | 0.238 | 0.571 | 0.223 | 0.505 |
| HRSID 微调后 | 0.560 | 0.863 | 0.610 | 0.406 | 0.745 | 0.544 | 0.777 |
| Δ | +0.177 | +0.205 | +0.208 | +0.168 | +0.173 | +0.321 | +0.271 |

- 零样本域差异显著：AP50 从 0.967 掉到 0.658，AP75 从 0.756 掉到 0.402；小目标 AP_small 仅 0.238。
- HRSID 微调配置：从 SSDD `best.pt` 初始化，HRSID train 3922 训、val 561 选模，AdamW `lr0=8e-4` 余弦退火，batch 16 / imgsz 640，20 轮（77.2 min，MPS），**best epoch 17：val mAP50 0.8665 / mAP50-95 0.5602**。
- `fig10` 同图对比：两张密集港区（GT 107 / 95）在 conf≥0.25 下从预测 32 / 3 个变成 132 / 126 个；稀疏场景（GT 2）保持 2 个。

**3）遗忘：微调权重回测 SSDD test（232 张）**

| 权重 | AP@.5:.95 | AP50 | AP75 | AP_small | AP_medium | AP_large | AP50_small |
|---|---:|---:|---:|---:|---:|---:|---:|
| SSDD 基线权重 | 0.635 | 0.967 | 0.756 | 0.606 | 0.700 | 0.565 | 0.971 |
| HRSID 微调权重 | 0.446 | 0.753 | 0.459 | 0.406 | 0.535 | 0.426 | 0.745 |
| Δ | −0.189 | −0.214 | −0.297 | −0.200 | −0.165 | −0.139 | −0.226 |

- 微调后 SSDD 子集：inshore AP50 0.518（原 0.893）、offshore AP50 0.877（原 0.993）。
- 结论：单域微调把 HRSID 拉回 AP50 0.863，但 SSDD 上出现明显灾难性遗忘；于是有了下面的混合训练。

**4）混合训练：SSDD 812 + HRSID 3922 一起训（init = SSDD `best.pt`，其余超参与微调相同，20 轮 / 91.4 min / best epoch 20）**

| 模型 | HRSID test AP50 | HRSID test AP@.5:.95 | SSDD test AP50 | SSDD test AP@.5:.95 |
|---|---:|---:|---:|---:|
| SSDD 基线 | 0.658（零样本） | 0.383 | 0.967 | 0.635 |
| HRSID 单域微调 | 0.863 | 0.560 | 0.753（遗忘） | 0.446 |
| **混合训练** | **0.869** | **0.556** | **0.973** | **0.668** |

HRSID test 全项（混合）：AP50-95 0.556 / AP50 0.869 / AP75 0.605 / AP_small 0.404 / AP_medium 0.735 / AP_large 0.538 / AP50_small 0.782（1121 图 / 3601 GT / 36999 det）。
SSDD test 全项（混合 vs 基线）：test_all 0.668 vs 0.635（AP50 0.973 vs 0.967，AP75 0.777 vs 0.756，AP_small 0.626 vs 0.606，AP_medium 0.742 vs 0.700，AP_large 0.650 vs 0.565）；近岸 0.593 vs 0.539（AP50 0.914 vs 0.893）；远海 0.694 vs 0.674（AP50 0.988 vs 0.993）；去重 0.667 vs 0.637。

- 混合训练把“此消彼长”变成“两个域同时保住”：HRSID 与单域微调基本持平（AP50 +0.006），SSDD 不但没忘还略高于原始基线（AP50-95 +0.032，近岸 AP50 +0.021）。
- 混合 val（677 = SSDD 116 + HRSID 561）best epoch 20：mAP50 0.8806 / mAP50-95 0.5717；混合 val 数字不能与单域 val 直接比。
- `fig14`：同一张 SSDD 近岸图（GT 24），HRSID 单域微调 0 个预测框，混合训练 24 个全中；两张 HRSID 密集港区图混合训练 134 / 125 个框，与单域微调 132 / 126 个基本一致。

![SSDD 训练曲线](figures/fig04_training_curves.png)
![SSDD 测试预测样例](figures/fig05_test_predictions.png)
![SSDD 子集指标](figures/fig06_subset_metrics.png)
![HRSID 零样本样例](figures/fig07_hrsid_zeroshot_examples.png)
![SSDD 同分布 vs HRSID 零样本对比](figures/fig08_cross_dataset_metrics.png)
![HRSID 微调训练曲线](figures/fig09_hrsid_ft_training_curves.png)
![同一批图：零样本 vs 微调](figures/fig10_hrsid_zeroshot_vs_finetuned.png)
![四组指标总表](figures/fig11_cross_dataset_summary.png)
![混合训练曲线](figures/fig12_mixed_training_curves.png)
![混合 vs 单域：两个 test](figures/fig13_mixed_vs_single_domain.png)
![同图：单域微调 vs 混合训练](figures/fig14_mixed_vs_ft_examples.png)

## 数据

| 数据集 | 规模 | 说明 |
|---|---|---|
| SSDD（已用） | 1160 张，2587 框 | 官方 train 928（按 seed=42 再切 812 train / 116 val），官方 test 232（含 inshore 46 / offshore 186；另有 images/test 46 张 inshore 重复池） |
| HRSID（已用：零样本 + 微调 + 混合） | 5604 张 800×800，16951 框 | train 3922（11629 框）/ val 561（1721 框）/ test 1121（3601 框）；YOLO HBB 标注，单类 ship；small 56.0% / medium 42.4% / large 1.6% |
| mixed_hbb（已用：混合训练） | train 4734（13430 框）/ val 677（1961 框） | SSDD 812 + HRSID 3922（train）、SSDD 116 + HRSID 561（val）；文件名加 `ssdd__` / `hrsid__` 前缀防撞名；test 不合并 |

数据来源：`ZJ-Song-Lab/SAR-datasets` GitHub Release v1.0 的 `SSDD.zip`、`HRSID.zip`（经 `gh-proxy.com` 镜像 + 多线程 Range 下载，见 `scripts/`）。原始 zip 已清理（解压目录完整保留，需重下可按来源再取）。

**SSDD 体检关键发现**（`results/eda_summary.md`、`figures/fig01–03`）

- 1160 张均为 RGB，其中 1126 张 R=G=B；尺寸 214–668 × 190–526（中位 500×333）。
- 框尺寸偏小：train 中位边长 24.5 px，small 63.4% / medium 34.2% / large 2.4%；近岸 test 每图 3.74 框（远海 2.01 框）。
- **精确重复（MD5）22 组 / 47 张，12 组跨 split**（train–test 10 组、train–val 2 组），且重复图之间标注不一致（`fig03`）→ 评估中单列 `test_nodup` 做对照。

## 方法

- **模型**：YOLO11s（COCO 预训练 `weights/yolo11s.pt`，9.41M 参数，21.4 GFLOPs）
- **SSDD 基线训练**（`src/train_yolo.py`）：imgsz 640，batch 16，MPS，AdamW lr 0.002，seed 0，deterministic，关 AMP；增强关 HSV，开 fliplr/flipud 0.5、mosaic 1.0（最后 10 epoch 关 mosaic）；patience 30
- **SSDD 实际训练**：跑到 epoch 50 手动停止（计划 100），耗时约 39 min；验证集最优 **epoch 44，mAP50-95 = 0.6751，mAP50 = 0.9776**；epoch 50 时 mAP50-95 = 0.674，曲线已趋平（`fig04`）
- **HRSID 微调**（`src/train_hrsid.py`）：init = SSDD `best.pt`；HRSID train 3922 / val 561；AdamW `lr0=8e-4`、`lrf=0.05`、cos_lr、warmup 1 epoch；imgsz 640、batch 16、mosaic 1.0 + `close_mosaic=5`；20 epochs（无早停），77.2 min，best epoch 17（`fig09`）
- **混合训练**（`src/prepare_mixed.py` + `src/train_mixed.py`）：`data/processed/mixed_hbb/`（train 4734 / val 677），init = SSDD `best.pt`，其余超参与 HRSID 微调完全一致（唯一变量是训练数据）；20 epochs，91.4 min，best epoch 20（`fig12`）
- **评估**（`src/eval_coco.py`、`src/eval_hrsid.py`）：pycocotools `bbox` 口径，`conf=0.001`、NMS IoU 0.7、`max_det=300`、imgsz 640；另用 Ultralytics `val`（`src/val_ultralytics.py`）生成 PR/F1 曲线与混淆矩阵
- **推理 demo**：`src/demo_inference.py`（单图/目录 → 带框图 + `predictions.json`）

## 教学材料

| 材料 | 路径 | 内容 |
|---|---|---|
| 可运行教学 notebook（已执行带输出） | `notebooks/从零完成SAR船舶检测.ipynb` | 12 节：任务→数据体检→划分→YOLO 前向→训练曲线→手算 IoU/AP→近岸分析→零样本域偏移→微调与遗忘→**8.4 混合训练**→**现场推理演示**→踩坑→练习→小结 |
| 教学全流程文档 | `docs/教学全流程.md` | 与 notebook 对应的文字讲解：每步“该看到什么数、错了是什么症状”、踩坑清单（10 条）、分层练习、常见问题；含 8.5 混合训练 |

重跑 notebook：

```bash
python -m nbconvert --to notebook --execute --inplace \
  --ExecutePreprocessor.kernel_name=celt_env --ExecutePreprocessor.timeout=600 \
  "notebooks/从零完成SAR船舶检测.ipynb"
```

## 目录结构

```
sar_ship_detection/
├── README.md
├── notebooks/从零完成SAR船舶检测.ipynb   # 教学演示（可执行）
├── docs/教学全流程.md                     # 教学文字版
├── data/
│   ├── raw/SSDD/  raw/HRSID/              # 原始解压数据
│   └── processed/ssdd_hbb/  hrsid_hbb/  mixed_hbb/   # 符号链接 + yaml / splits.json / mixed_stats.json
├── weights/yolo11s.pt                     # COCO 预训练权重
├── src/
│   ├── prepare_dataset.py                 # SSDD 划分 812/116、建符号链接与 yaml
│   ├── prepare_hrsid.py                   # HRSID 符号链接 + hrsid.yaml
│   ├── prepare_mixed.py                   # SSDD+HRSID 合并 train 4734 / val 677 → mixed_hbb
│   ├── eda_ssdd.py                        # SSDD 体检 + fig01–03 + eda_stats
│   ├── train_yolo.py                      # SSDD 基线训练
│   ├── train_hrsid.py                     # HRSID 微调（init = SSDD best.pt）
│   ├── train_mixed.py                     # SSDD+HRSID 混合训练（init = SSDD best.pt）
│   ├── eval_coco.py                       # SSDD COCO 评估（全量/近岸/远海/去重）
│   ├── eval_hrsid.py                      # HRSID 跨数据集评估（分块预测）
│   ├── val_ultralytics.py                 # Ultralytics val（PR 曲线/混淆矩阵）
│   ├── demo_inference.py                  # 单图/目录推理 demo
│   ├── visualize_results.py               # fig04–06
│   ├── visualize_hrsid.py                 # fig07–08
│   ├── visualize_hrsid_ft.py              # fig09–11
│   └── visualize_mixed.py                 # fig12–14
├── scripts/                               # 镜像多线程下载脚本
├── figures/                               # fig01–fig14
└── results/
    ├── eda_summary.md / eda_stats.json
    ├── runs/yolo11s_ssdd_640/             # SSDD 基线
    ├── runs/yolo11s_hrsid_ft_640/         # HRSID 微调
    ├── runs/yolo11s_mixed_640/            # SSDD+HRSID 混合
    ├── eval_yolo11s_test/                 # SSDD 基线 → SSDD test
    ├── eval_yolo11s_hrsid_zeroshot/       # SSDD 基线 → HRSID test
    ├── eval_yolo11s_hrsid_ft/             # HRSID 微调 → HRSID test
    ├── eval_yolo11s_hrsid_ft_on_ssdd/     # HRSID 微调 → SSDD test（遗忘）
    ├── eval_yolo11s_mixed/                # 混合 → HRSID test
    ├── eval_yolo11s_mixed_on_ssdd/        # 混合 → SSDD test
    ├── val_ultralytics/yolo11s_test/      # PR/F1 曲线、混淆矩阵（SVG + png/）
    └── logs/                              # 训练与评估日志
```

## 复现

```bash
PY=python
cd sar_ship_detection

# 数据（需先按 scripts/ 下载并解压 SSDD/HRSID）
$PY src/prepare_dataset.py               # SSDD → data/processed/ssdd_hbb
$PY src/prepare_hrsid.py                 # HRSID → data/processed/hrsid_hbb
$PY src/prepare_mixed.py                 # 混合 → data/processed/mixed_hbb
$PY src/eda_ssdd.py                      # 体检 + fig01–03

# 训练（MPS 单进程前台跑；不要重复提交后台任务）
$PY src/train_yolo.py                    # SSDD 基线（实际停在 50 epoch）
$PY src/train_hrsid.py --epochs 20       # HRSID 微调（init = SSDD best.pt）
$PY src/train_mixed.py --epochs 20       # 混合训练（init = SSDD best.pt）

# 评估
$PY src/eval_coco.py --weights results/runs/yolo11s_ssdd_640/weights/best.pt --tag yolo11s_test
$PY src/val_ultralytics.py --weights results/runs/yolo11s_ssdd_640/weights/best.pt --name yolo11s_test
$PY src/eval_hrsid.py --weights results/runs/yolo11s_ssdd_640/weights/best.pt --tag yolo11s_hrsid_zeroshot
$PY src/eval_hrsid.py --weights results/runs/yolo11s_hrsid_ft_640/weights/best.pt --tag yolo11s_hrsid_ft
$PY src/eval_coco.py --weights results/runs/yolo11s_hrsid_ft_640/weights/best.pt --tag yolo11s_hrsid_ft_on_ssdd
$PY src/eval_hrsid.py --weights results/runs/yolo11s_mixed_640/weights/best.pt --tag yolo11s_mixed
$PY src/eval_coco.py --weights results/runs/yolo11s_mixed_640/weights/best.pt --tag yolo11s_mixed_on_ssdd

# 图与推理 demo
$PY src/visualize_results.py && $PY src/visualize_hrsid.py && $PY src/visualize_hrsid_ft.py && $PY src/visualize_mixed.py
$PY src/demo_inference.py --weights results/runs/yolo11s_mixed_640/weights/best.pt \
  --source data/raw/HRSID/images/test/P0114_3600_4400_7200_8000.jpg --conf 0.25
```

## 踩坑记录

- **下载**：SSDD 官方 Google Drive 超时、Baidu 需客户端、HuggingFace 不可达；最终用 GitHub Release 镜像 + 多线程 Range 下载（`scripts/download_file.py`），zip MD5 校验通过。
- **yaml 的 val 误指 test**：`prepare_dataset.py` 早期版本把 `val` 写成 `images/test`，评估前已改回 `images/val`（116 张）。
- **HRSID 一次性预测 1121 张**：Ultralytics 在 MPS 预热阶段报 `RuntimeError: Invalid buffer size: 13.68 GiB`；改成分块（64 张/块）+ `torch.mps.empty_cache()` 后正常。
- **matplotlib 字体**：DejaVu Sans 在本机 findfont 失败，统一设 `font.sans-serif = ["Hiragino Sans GB", "Arial Unicode MS", "Heiti TC"]`，`mathtext.fontset = "stix"`。
- **预测样例 stem 必须来自 test**：`visualize_results.py` 取样例曾包含 train 的 `001112/001113`，改为 test 内固定的 6 张（近岸 2 + 远海 2 + 多船 2）。
- **MPS 确定性**：`deterministic=True` 仍有 `scatter_reduce_mps` 等非确定算子告警，同 seed 允许极小抖动，不宣称逐位可复现。
- **predict 默认参数和评估口径不同**：`model.predict` 默认 `iou=0.5, max_det=1000`，评估脚本用 `iou=0.7, max_det=300`；同一张密集港区图框数会从 113 变成 132。`demo_inference.py` 与教学 notebook 已显式传 `iou=0.7, max_det=300`。
- **子集预测的 image_id 错位**：`preds_test.json` 的 `image_id` 按全量 232 张 SSDD test 排序编号，画近岸子集时若用 46 张近岸图建映射会 `KeyError: 47`；`visualize_mixed.py` 已改为用全量 test 列表建映射。
- **后台评测不要重复提交**：训练后自动评测曾重复提交两份，两个 `eval_coco.py` 并发抢 MPS 卡死、等待循环也不退出（导致本机卡顿并触发 watchdog 重启）。本机长任务只保留一份，结束后 `ps` 核对进程为 0。

## 结论与局限

1. SSDD 同分布上 YOLO11s 基线已接近饱和（AP50 0.967，AP50-95 0.635）；近岸是主要短板（AP50 比远海低 0.10，AP_small 低 0.14）。
2. HRSID 零样本 AP50 0.658 / AP50-95 0.383，密集港区小目标大面积漏检 → 域偏移成立。
3. HRSID 微调后 test AP50 0.863 / AP50-95 0.560（+0.205 / +0.177），AP_large 提升最大（+0.321），AP_small 提升最小（+0.168）。
4. 微调权重回测 SSDD：AP50 0.967 → 0.753、AP50-95 0.635 → 0.446，**遗忘明显**；单域微调是 trade-off。
5. **混合训练**（SSDD 812 + HRSID 3922，20 轮）：HRSID AP50 0.869 / AP50-95 0.556 与单域微调持平；SSDD AP50 0.973 / AP50-95 0.668，**反超原始基线**，近岸 AP50 0.914（基线 0.893）——两个域同时保住。
6. 局限：SSDD 基线只跑了 50/100 轮；微调与混合都是单种子、20 轮、固定学习率，没有做过采样比例/冻结 backbone/多源的消融；未做 OBB、TTA/切片推理与 ONNX 部署。

## 下一步（可选）

- 消融混合比例：SSDD 过采样 2×（约 1:2.4）或 HRSID 抽子集，对比 1:4.8 的近岸 AP_small。
- 近岸难例挖掘：切片推理（SAHI）/输入 800、P2 检测头，专攻 AP_small。
- 旋转框（SSDD OBB 标注已就位）对比 HBB。
- 可选：ONNX 导出 + INT8 量化，补齐部署侧时延数据。