# 海上视频多目标检测与跟踪（SMD：YOLO11s + ByteTrack / BoT-SORT）

> 定位：通用**视频感知（目标检测 + 多目标跟踪）**项目。数据使用海上视觉基准 **SMD（Singapore Maritime Dataset）**，全流程覆盖原始标注解析 → 视频级划分 → 检测训练/COCO 评估 → 多目标跟踪/CLEAR MOT 评估 → 演示视频。

## 1. 结果速览

**数据**：81 个原始视频（1920×1080，30 fps），63 个有标注，31,496 个有目标标注帧、234,044 个原始框、533 条轨迹；按视频划分为 44 / 9 / 10 个视频，抽帧得到检测集 1,465 / 480 / 519 张（960×540），跟踪测试集 4 个序列（15 fps，共 1,014 帧、9,660 个 GT 框）。

**检测**（YOLO11s，COCO 预训练，25 epoch 计划、早停于第 20 轮，best.pt 为第 5 轮，MPS 约 30 分钟）：

| 口径（COCO，maxDets=100） | val | test |
|---|---:|---:|
| 5 类 mAP50-95 | 0.203 | 0.057 |
| 5 类 mAP50 | 0.436 | 0.133 |
| **类别无关（class-agnostic）AP50** | **0.741** | **0.539** |
| 类别无关 AP50-95 | 0.337 | 0.220 |
| 类别无关 AR100 | 0.507 | 0.407 |

- test 5 类分项：`vessel` AP50 0.539 / AP50-95 0.237；`ferry` 0.115 / 0.048；`speed_boat` 0.009 / 0.003；`buoy` 与 `small_boat` 均为 0。
- test 分层（5 类 AP50）：岸基 0.153、船载 0.400、近红外 0.117；clear 0.151、haze 0.165。
- conf 阈值扫描（micro，IoU=0.5 贪心匹配）：最优 F1 0.471 @ conf=0.35（P 0.491 / R 0.453）；conf=0.25 时 P 0.423 / R 0.481。
- **诚实结论**：5 类 mAP 被长尾类别（buoy / small_boat）与类间混淆拖得很低；模型实际上主要学会了定位并识别 `vessel`，其他 4 类在 test 上几乎失效。把类别合并成“单目标”后类别无关 AP50 达到 0.539，说明**定位能力尚可，分类与长尾是主要短板**。

**跟踪**（4 个测试序列，IoU=0.5，类别无关；conf=0.25；跟踪 GT 来自官方 TrackGT）：

| 跟踪器 | MOTA↑ | MOTP(IoU)↑ | IDF1↑ | IDSW↓ | Precision↑ | Recall↑ |
|---|---:|---:|---:|---:|---:|---:|
| ByteTrack | 0.228 | 0.740 | 0.545 | 80 | 0.640 | 0.541 |
| BoT-SORT (`with_reid=False`, GMC=sparseOptFlow) | 0.234 | 0.745 | 0.542 | 71 | 0.641 | 0.548 |

| 序列 | 帧数 | GT 框 | ByteTrack MOTA / IDF1 / IDSW | BoT-SORT MOTA / IDF1 / IDSW |
|---|---:|---:|---|---|
| MVI_0799_VIS_OB（船载） | 300 | 280 | 0.625 / 0.659 / 8 | **0.761 / 0.883 / 0** |
| MVI_1448_VIS_Haze（岸基雾天） | 302 | 2,310 | 0.542 / 0.728 / 7 | 0.557 / 0.744 / 6 |
| MVI_1463_NIR（近红外） | 159 | 2,779 | 0.184 / 0.494 / 15 | 0.181 / 0.477 / 17 |
| MVI_1609_VIS（岸基多小船） | 253 | 4,291 | 0.062 / 0.473 / 50 | 0.060 / 0.451 / 48 |

- 船载、雾天序列跟踪效果明显更好（MOTP ≈ 0.71–0.80，IDF1 0.66–0.88）；密集小目标（MVI_1609，每帧约 17 个框）与近红外序列被检测召回/ID 切换拖垮，MOTA 仅 0.06–0.18。
- BoT-SORT 在船载序列上 MOTA 0.761、IDF1 0.883、0 次 IDSW，明显优于 ByteTrack：相机运动补偿（GMC）对船载抖动场景有效。全量汇总 BoT-SORT 的 MOTA / MOTP / IDSW 略好，IDF1 基本持平。
- 指标为自写 CLEAR MOT 简化实现（逐帧匈牙利匹配 + 全局 ID 匹配），细节和局限见 §5。

**第二轮改进实验：关闭 mosaic 续训 8 轮（`nomosaic8`，默认仍用基线）**

动机：基线因 `patience=15` 在第 20 轮早停，`close_mosaic=5` 的第 21–25 轮没跑到。于是从基线 `last.pt`（第 20 轮）续训 8 轮关闭 mosaic（`mosaic=0, warmup_epochs=0, AdamW lr0=0.0003, lrf=0.01, patience=100, batch 16, imgsz 640, MPS 约 11 分钟`），run 为 `results/runs/yolo11s_smd_640_nomosaic8/`，内部最优为第 2 轮（mAP50-95 0.150 / mAP50 0.316）。

| 指标（COCO，maxDets=100） | 基线 best（ep5） | nomosaic8 best（ep2） | 变化 |
|---|---:|---:|---:|
| test 5 类 AP50-95 / AP50 | 0.057 / 0.133 | 0.057 / 0.135 | 基本持平 |
| test 类别无关 AP50-95 / AP50 | 0.220 / 0.539 | **0.246 / 0.584** | **+0.026 / +0.045** |
| test 类别无关 AR100 | 0.407 | 0.393 | -0.014 |
| test 预测框数（n_det） | 44,315 | 22,150 | 框更少、更保守 |
| test 阈值最优 micro F1 | 0.471 @0.35（P 0.491 / R 0.453） | **0.487 @0.50**（P 0.573 / R 0.424） | +0.016 |
| val 5 类 AP50-95 / AP50 | 0.203 / 0.436 | 0.131 / 0.271 | 明显下降 |
| val 类别无关 AP50-95 / AP50 | 0.337 / 0.741 | **0.387 / 0.792** | +0.050 / +0.051 |

- test 每类 AP50：`vessel` 0.539→**0.563**、`small_boat` 0→**0.067**；`ferry` 0.115→0.043、`speed_boat` 0.009→0.001、`buoy` 仍为 0。5 类 mAP 没涨，说明**关闭 mosaic 主要改善定位排序与类别无关口径，没有解决类别判别和长尾**。
- test 分层（5 类 AP50）：岸基 0.153→0.144、船载 0.400→0.342、近红外 0.117→0.126；clear 0.151→0.137、haze 0.165→0.167。val 5 类大跌而 test 类别无关上升，也再次说明 9 个验证视频选 checkpoint 噪声很大。
- 用 nomosaic8 权重重跑跟踪（conf=0.25）：ByteTrack 汇总 MOTA 0.228→0.226、IDF1 0.545→0.529、IDSW 80→111；BoT-SORT 汇总 MOTA 0.234→**0.238**、IDF1 0.542→**0.547**、IDSW 71→100。船载序列 BoT-SORT 提升明显（MOTA 0.761→0.807、IDF1 0.883→0.904、0 IDSW），但密集小船 MVI_1609 的 IDSW 48→85，拖累汇总。**结论：保留基线为默认模型，nomosaic8 作为对照实验留痕**；结果保存在 `results/nomosaic8/`，对比图见 `figures/fig09_smd_nomosaic8_comparison.png`。

## 2. 数据与类别体系

原始目录（解压整理后）：

```
data/raw/smd/
  VIS_Onshore/{Videos,ObjectGT,TrackGT,HorizonGT}   40 视频，36 有标注（可见光岸基）
  VIS_Onboard/{Videos,ObjectGT,TrackGT,HorizonGT}   11 视频，4 有标注（可见光船载）
  NIR/{Videos,ObjectGT,TrackGT,HorizonGT}            30 视频，23 有标注（近红外）
  Explanation of GT files.pdf
```

| 项 | 数值 |
|---|---:|
| 原始视频 / 有标注视频 | 81 / 63 |
| 分辨率 / 帧率 | 1920×1080 / 30 fps（全部） |
| 有目标标注帧 / 原始框 / 轨迹 | 31,496 / 234,044 / 533 |
| 原始类别 Top3 | Vessel/ship 166,688；Other 31,611；Ferry 10,645 |
| 条件标注 | clear 37、haze 4、nir_clear 22（无 rain 标注视频） |

**5 类体系**：`ferry(0), buoy(1), vessel(2), speed_boat(3), small_boat(4)`，映射 `{1:0, 2:1, 3:2, 4:3, 5:4, 6:4, 7:4}`（`small_boat` = Boat + Kayak + Sail boat）；忽略 8 Swimming person（0 框）、9 Flying bird/plane、10 Other。

为什么合并：7 类方案下 `Boat` 只在 6 个视频里出现（train 仅 3 框）、`Kayak` 只在 2 个视频、`Sail boat` 全部落在 train，按视频划分后 val/test 缺类，每类 AP 不可靠；合并为 `small_boat` 后三类都有覆盖，但 train 仅 263 框、val 仅 46 框，仍是最长尾的类别。

**视频级固定划分**（`results/split.json`，避免同一视频相邻帧泄漏）：

- train 44 个（VIS_Onshore 26 / VIS_Onboard 2 / NIR 16）
- val 9 个：`MVI_1617_VIS, MVI_1614_VIS, MVI_1613_VIS, MVI_1486_VIS, MVI_1583_VIS, MVI_0790_VIS_OB, MVI_1524_NIR, MVI_1545_NIR, MVI_1523_NIR`
- test 10 个：`MVI_1609_VIS, MVI_1587_VIS, MVI_1474_VIS, MVI_1584_VIS, MVI_1448_VIS_Haze, MVI_0799_VIS_OB, MVI_1463_NIR, MVI_1541_NIR, MVI_1527_NIR, MVI_0895_NIR_Haze`

**检测集**（960×540，抽帧 stride：train 15 / val 10 / test 10，即 2 fps / 3 fps / 3 fps）：

| split | 视频 | 图 | 框 | 空标签图 | vessel | ferry | speed_boat | small_boat | buoy |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| train | 44 | 1,465 | 7,639 | 2 | 6,452 | 423 | 409 | 263 | 92 |
| val | 9 | 480 | 3,691 | 30 | 3,142 | 196 | 235 | 46 | 72 |
| test | 10 | 519 | 5,136 | 12 | 3,971 | 247 | 255 | 496 | 167 |

**跟踪集**（`data/processed/tracking/test/`，stride=2，15 fps，960×540，MOT 风格 `gt/gt.txt`，列 `frame,id,x,y,w,h,conf,class_id,vis`）：

| 序列 | 子集 | 帧数 | 轨迹 | GT 框 | 类别（框数） |
|---|---|---:|---:|---:|---|
| MVI_1609_VIS | VIS_Onshore | 253 | 19 | 4,291 | vessel 2,024 / ferry 506 / small_boat 1,761 |
| MVI_1448_VIS_Haze | VIS_Onshore | 302 | 9 | 2,310 | vessel 1,605 / speed_boat 705 |
| MVI_0799_VIS_OB | VIS_Onboard | 300 | 5 | 280 | vessel 195 / speed_boat 85 |
| MVI_1463_NIR | NIR | 159 | 19 | 2,779 | vessel 2,760 / buoy 19 |

## 3. 方法与复现

```bash
cd "海洋视觉感知_2026-12/maritime_video_mot"
PY=python

# 1) 下载/解压 SMD、EDA（已完成，见 scripts/download_smd.py、src/eda_smd.py）
$PY src/prepare_dataset.py            # 生成检测集、跟踪集、split.json、dataset_summary.json

# 2) 检测训练（本机 MPS；AdamW lr0=0.001、batch 16、imgsz 640、patience 15、close_mosaic 5）
$PY src/train_yolo.py --epochs 25 --name yolo11s_smd_640 --lr0 0.001 --lrf 0.01 \
    --warmup-epochs 1 --close-mosaic 5 --patience 15 --batch 16 --imgsz 640 --device mps

# 3) 检测评估（COCO 口径 + 每类 AP + 分层 + 类别无关口径）
$PY src/eval_detection.py --weights results/runs/yolo11s_smd_640/weights/best.pt --tag yolo11s_smd_640

# 4) 跟踪评估（ByteTrack / BoT-SORT；4 个序列，约 40 秒）
$PY src/track_and_eval.py --weights results/runs/yolo11s_smd_640/weights/best.pt --conf 0.25

# 5) 生成图与演示视频（fig03–fig08 + MVI_1609_VIS_bytetrack.mp4）
$PY src/visualize.py

# 6) 第二轮：从 last.pt 关闭 mosaic 续训 8 轮 + 评估 + 对比图
$PY src/train_yolo.py --model results/runs/yolo11s_smd_640/weights/last.pt \
    --epochs 8 --name yolo11s_smd_640_nomosaic8 --lr0 0.0003 --lrf 0.01 \
    --warmup-epochs 0 --close-mosaic 0 --mosaic 0 --patience 100 --batch 16 --imgsz 640 --device mps
$PY src/eval_detection.py --weights results/runs/yolo11s_smd_640_nomosaic8/weights/best.pt --tag yolo11s_smd_640_nomosaic8
$PY src/compare_nomosaic8.py      # 生成 results/threshold_analysis_nomosaic8.json 与 fig09
# 跟踪对比：把 track_and_eval.py 的权重换成 nomosaic8/weights/best.pt，结果归档到 results/nomosaic8/
```

训练配置：`weights/yolo11s.pt`（COCO 预训练，18 MB），输入 640×640，batch 16，`AdamW(lr0=0.001, lrf=0.01, momentum=0.937)`，warmup 1 epoch，mosaic 1.0（`close_mosaic=5`），`hsv_h=0.015, hsv_s=0.5, hsv_v=0.4, fliplr=0.5, flipud=0.0, degrees=0`，`patience=15`，最多 25 epoch。

**实际训练过程**：第 5 轮 val mAP50-95 最高（0.2148），之后 15 轮未提升，`patience=15` 在第 20 轮触发早停（实际约 30 分钟），因此 **`close_mosaic=5` 的第 21–25 轮（关闭 mosaic）根本没有跑到**。`best.pt` 为第 5 轮，`last.pt`（第 20 轮）在 test 上 AP50-95 0.055 / AP50 0.129，略低于 `best.pt` 的 0.057 / 0.133。默认使用 `best.pt`。

**跟踪配置**：Ultralytics 默认 `bytetrack.yaml` / `botsort.yaml`（`track_high_thresh=0.25, track_low_thresh=0.1, new_track_thresh=0.25, track_buffer=30, match_thresh=0.8, fuse_score=True`；BoT-SORT 额外 `gmc_method=sparseOptFlow, with_reid=False`）。本机未装 `lap`，`src/track_and_eval.py` 将 Ultralytics `linear_assignment` 切到 `use_lap=False` 的 scipy 匈牙利分支，无需额外依赖。

## 4. 图表

| 文件 | 内容 |
|---|---|
| `figures/fig01_smd_samples.png` | 6 个子集/条件样例与原始 GT 框 |
| `figures/fig02_smd_overview.png` | 数据体检总览（视频数、类别、轨迹长度、每帧目标数） |
| `figures/fig03_smd_training_curves.png` | 训练/验证损失、val mAP、P/R 曲线（best epoch 5） |
| `figures/fig04_smd_test_predictions.png` | test 6 张样例：白细框 GT vs 彩色预测（conf=0.35） |
| `figures/fig05_smd_detection_metrics.png` | (a) test 总体/分层/类别无关 AP；(b) 每类 AP |
| `figures/fig06_smd_tracking_comparison.png` | MVI_1609_VIS 三行对比：GT / ByteTrack / BoT-SORT（颜色按轨迹 ID） |
| `figures/fig07_smd_mot_metrics.png` | ByteTrack vs BoT-SORT 汇总指标与各序列 MOTA / IDF1 |
| `figures/fig08_smd_threshold_analysis.png` | test 置信度阈值扫描 P/R/F1（best F1 0.471 @ 0.35） |
| `figures/fig09_smd_nomosaic8_comparison.png` | 第二轮对照：test 检测指标、阈值 F1、每类 AP50、跟踪汇总（基线 vs nomosaic8） |
| `figures/fig10_onnx_deployment.png` | 部署实战：PyTorch CPU vs ONNX Runtime CPU 延迟分解 + ONNX 推理画框结果 |
| `results/demo_tracking/MVI_1609_VIS_bytetrack.mp4` | MVI_1609_VIS × ByteTrack 跟踪演示视频（15 fps） |

## 5. 关键结论与踩坑记录

1. **5 类 mAP 的“类别平均陷阱”**：test 5 类 mAP50 仅 0.133，但类别无关 AP50 0.539、vessel 单类 AP50 0.539。长尾类别（test buoy 167 框且中位仅 18 px；small_boat 496 框、中位 17 px）与类间混淆让 4 个类别 AP 接近 0。汇报时必须同时给出 5 类、单类、类别无关三种口径，不能只挑好看的。
2. **val → test 域差异大**：5 类 AP50 val 0.436 → test 0.133；类别无关 AP50 0.741 → 0.539。val 的 buoy 中位 50 px（来自一个视频）而 test buoy 中位 18 px；val 只有 9 个视频（480 图），按它选 checkpoint 噪声大。按视频划分是对的，但验证集代表性不足，后续应按“子集 × 目标尺寸 × 类别”分层划分并报告每类样本数。
3. **早停吃掉了 `close_mosaic` 窗口**：`epochs=25, patience=15, close_mosaic=5` 时，若 best 出现在前 5 轮，训练会在第 20 轮被早停，永远进不了第 21–25 轮的 mosaic 关闭阶段。修法：`patience` 设大于 `epochs`（或 `patience=0`），或把 `close_mosaic` 调大 / 从 `last.pt` 续训关闭 mosaic 的 5–10 轮再比较。**本轮已按后者做了 nomosaic8 实验（见 §1）**：类别无关指标和 micro F1 涨了，但 5 类 mAP 没涨、val 5 类还大跌，说明“补上 close_mosaic 就能涨点”不成立，至少在本数据/配置下不成立。
4. **coco 口径 vs YOLO 控制台**：YOLO val 打印 0.459 mAP50 / 0.215 mAP50-95（max_det=300），COCO 口径 val 0.436 / 0.203（maxDets=100），数字不同；模型对比必须固定评估代码。
5. **MAT 标注的真实坑**：`ObjectGT` 用 `structXML` 逐帧存 `(BB xywh 原图, Object)`，空帧 `BB` 可能是 size=0，需要 reshape/保护；个别视频 `ObjectGT` 帧数比视频实际帧数多（如 `MVI_0790_VIS_OB`：ObjectGT 1010 行 vs 视频 600 帧），必须按实际解码帧号取标注；`TrackGT` 用 `Track` 每列一条轨迹，**轨迹 ID 是列下标**，`x=-1` 或 0 表示无效帧，需映射到 15 fps 的抽样帧。
6. **ByteTrack 两阶段关联在当前设置下只工作了一半**：Ultralytics `model.track(conf=0.25)` 在进入跟踪器之前就把低于 0.25 的框过滤掉了，ByteTrack 第二阶段的低分框（`track_low_thresh=0.1`–`0.25`）拿不到；要让 ByteTrack 完整两阶段工作，推理应传 `conf≈0.1`（同时会增加 FP）。本项目按统一 `conf=0.25` 对比两个 tracker，记录此局限。
7. **跟踪指标是自写简化版**：CLEAR MOT 用逐帧 IoU=0.5 类别无关匈牙利匹配；IDF1 用逐帧匹配对统计 + 全局匈牙利求 IDTP，不是 motmetrics 的完整轨迹二分图匹配，数值仅用于本项目内对比；MOTP 用 IoU 而非距离（越高越好）。
8. **颜色 bug**：初版 `COLORS_HEX[(tid*7+3)%7]` 因调色板长度 7 导致所有轨迹同色，已改为 `(tid*3+2)%7` 并重画 fig06 / demo 视频。
9. **MPS 使用纪律**：训练/评估/跟踪均单进程串行；训练结束确认日志 `EXIT_CODE=0` 且 `ps` 无残留 `celt_env/bin/python` 后才启动跟踪；未重复提交后台任务。
10. **不同口径会给出不同“胜负”**：nomosaic8 在 val 5 类（0.436→0.271）和 test 5 类（基本持平）上是负结果，但在 test 类别无关（0.539→0.584）、阈值 F1（0.471→0.487）和 BoT-SORT 汇总 MOTA/IDF1 上是正结果，IDSW 反而变差。不能只挑一个口径下结论；主线任务若是“检测+跟踪”，应把类别无关 AP、阈值 F1、MOTA/IDF1/IDSW 放一起看，同时明确模型仍未解决分类头和长尾召回。
11. **`train_yolo.py` 的 `--mosaic`**：续训关闭 mosaic 时仅传 `--close-mosaic 0` 不够，Ultralytics 仍用默认 `mosaic=1.0`；已给脚本加 `--mosaic`（默认 1.0），本次传 `--mosaic 0` 才真正关闭。

## 6. 下一步优先级

1. **已做并否定一条假设**：关闭 mosaic 续训 8 轮（nomosaic8）对类别无关 AP 和阈值 F1 有正收益，但 5 类 mAP 不涨、IDSW 变差；不再继续盲调续训策略。若再训练，优先改输入分辨率 `imgsz=960`（batch 8，约 2.2× 耗时）缓解小目标下采样损失，而不是继续补 mosaic 轮数。
2. **长尾与分类（当前主矛盾）**：过采样含 `ferry / speed_boat / buoy / small_boat` 的帧或视频；或直接训练**单类（ship/obstacle）检测器**服务跟踪（类别无关 AP50 已 0.584），先做扎实再回头做 5 类分类头。当前不建议继续在 5 类头上堆训练轮数。
3. **换验证集划分**：9 个 val 视频没有覆盖 buoy 小目标场景，且 nomosaic8 出现 val 大跌/test 类无关上升的背离，建议做 5 折视频级交叉验证或用 `train/val` 重新按“子集 × 目标尺寸”分层，避免选点噪声。
4. **跟踪增强**：ByteTrack 以 `conf=0.1` 跑完整两阶段；BoT-SORT 开 ReID（`with_reid=True`，`model=auto`）或在船载序列上单独调 GMC；对 MVI_1609 密集小船做失败案例分析（nomosaic8 在此序列 IDSW 由 48 升到 85）。
5. **部署与工程**：ONNX / TensorRT 导出与推理时延；把 `track_and_eval.py` 换成 `motmetrics` 标准实现；把跟踪结果写成标准 MOTChallenge 格式以便外部对比。
6. **文档与演示**：`notebooks/从零完成海上视频检测与跟踪.ipynb`（结果实时读取）、`docs/教学全流程.md`（九段式讲义）。

## 7. 目录结构

```
maritime_video_mot/
├── README.md
├── docs/
│   ├── 教学全流程.md
│   └── 部署实战_教学.md          # 九段式：ONNX 导出、纯 ORT 推理、延迟测试
├── notebooks/
│   ├── 从零完成海上视频检测与跟踪.ipynb
│   └── ONNX导出与推理延迟测试.ipynb
├── deploy/
│   ├── export_onnx.py           # 权重 -> ONNX（CPU 导出）
│   ├── onnx_infer.py            # 纯 ONNX Runtime + OpenCV 推理/画框/单图延迟
│   ├── benchmark.py             # PyTorch CPU vs ONNX Runtime CPU + fig10
│   ├── models/yolo11s_smd_640.onnx
│   └── results/{demo_onnx.jpg, onnx_benchmark.json, benchmark_torch_vs_onnx.json, thread_sweep.json}
├── scripts/download_smd.py
├── src/
│   ├── smd_utils.py            # 5 类映射、MAT 解析、画框
│   ├── eda_smd.py              # 数据体检 -> eda_smd.json / smd_videos.csv / fig01-02
│   ├── prepare_dataset.py      # 视频级 split、检测抽帧、跟踪 MOT 数据集
│   ├── train_yolo.py           # YOLO11s 训练（强制 AdamW，支持 --mosaic）
│   ├── eval_detection.py       # COCO AP + 每类 + 分层 + 类别无关
│   ├── track_and_eval.py       # ByteTrack / BoT-SORT + CLEAR MOT / IDF1
│   ├── compare_nomosaic8.py    # 第二轮基线与 nomosaic8 对比（fig09）
│   └── visualize.py            # fig03–fig08 + demo mp4
├── data/
│   ├── raw/smd/                # 解压后的原始数据（5.4 GB）
│   └── processed/{detection,tracking}/
├── weights/yolo11s.pt
├── results/
│   ├── runs/yolo11s_smd_640/   # best.pt (epoch 5), last.pt (epoch 20), results.csv
│   ├── runs/yolo11s_smd_640_nomosaic8/  # 第二轮续训 8 轮（best.pt 为 ep2）
│   ├── eval_yolo11s_smd_640/   # eval_summary.{json,md}, preds_{val,test}.json
│   ├── eval_yolo11s_smd_640_nomosaic8/
│   ├── nomosaic8/              # 第二轮跟踪评估归档（tracking_eval.*）
│   ├── archive_yolo11s_smd_640/  # 基线跟踪评估备份（与根目录当前文件相同）
│   ├── tracking_eval.{json,md}, tracking_{bytetrack,botsort}_preds.json
│   ├── threshold_analysis.json, threshold_analysis_nomosaic8.json,
│   │   dataset_summary.json, split.json, eda_smd.json
│   ├── logs/, demo_tracking/
└── figures/fig01–fig09
```

## 8. 结果摘要

> “SMD 海上视频项目：我把 63 个有标注视频按视频级划分 44/9/10，抽帧做 5 类水面目标检测，YOLO11s 在 MPS 上训 20 轮（早停）。COCO 口径 test 5 类 mAP50 0.133，但类别无关 AP50 0.539、vessel 单类 AP50 0.539——差距来自 buoy/small_boat 长尾和 ferry/speed_boat 混淆；test 分层显示船载子集最好（AP50 0.400）。我还做了个对照实验：从 last.pt 关闭 mosaic 续训 8 轮，test 类别无关 AP50 从 0.539 提到 0.584、阈值 F1 从 0.471 提到 0.487，BoT-SORT 汇总 MOTA/IDF1 小涨，但 5 类 mAP 没涨、IDSW 变差，所以保留基线并把负结果也写进文档。跟踪用 4 个 15 fps 序列和官方 TrackGT 评 ByteTrack / BoT-SORT：汇总 MOTA 0.23、MOTP 0.74、IDF1 0.54；BoT-SORT 在船载序列 MOTA 0.761、IDF1 0.883、零 IDSW，说明 GMC 对船载运动有效。主要问题集中在：检测指标要按口径分开、长尾类别不能只看 5 类 mAP、跟踪 MOTA 对检测漏检敏感、不同评估口径可能给出不同结论。下一步先改输入分辨率并尝试长尾/单类检测器。”

## 9. 部署实战：ONNX 导出与 CPU 推理延迟

教学讲义见 `docs/部署实战_教学.md`（九段式），可运行 notebook 见 `notebooks/ONNX导出与推理延迟测试.ipynb`。

```bash
PY=python
$PY deploy/export_onnx.py                         # best.pt -> ONNX（CPU 导出，约 1 秒）
$PY deploy/onnx_infer.py --warmup 5 --runs 30     # 纯 ORT 推理 + 延迟
$PY deploy/benchmark.py --warmup 5 --runs 30      # PyTorch CPU vs ORT CPU + fig10
```

**实测（M3 Pro，CPU，batch=1，4 线程，30 次均值；图 `MVI_1609_VIS__f0120.jpg`，conf=0.25，IoU=0.45）**：

| 项 | PyTorch CPU | ONNX Runtime CPU |
|---|---:|---:|
| ONNX 输入/输出 | — | `[1,3,640,640]` / `[1,9,8400]`，opset 17，37.9 MB |
| 预处理 / forward / 后处理 (ms) | 1.14 / 76.12 / 0.31 | 1.21 / 73.65 / 0.41 |
| 端到端 total (ms) | 77.58 | 75.27 |
| FPS (batch=1) | 12.9 | 13.3 |
| 检测框数 | 15 | 15 |

- 加速比约 1.03×（forward 1.034×）；原始输出 `mean |diff| = 4.17e-05`、`max |diff| = 1.43e-02`，NMS 后框数与 Top-5 一致——**导出正确，但本机 CPU 上 ONNX Runtime 并没有明显更快**；ONNX 的价值在跨平台格式、可切换推理后端（CoreML/OpenVINO/TensorRT）与后续量化/服务化。
- CPU 线程 1/2/4/8 = 231/130/75.8/65.7 ms（FPS 4.3/7.7/13.2/15.2），收益递减。
- 所有部署流程只用 CPU，不碰 MPS；`.pt` 19.2 MB vs ONNX 37.9 MB 是 fp32 图+权重，模型大小不等于延迟。
- 下一步可练：ONNX Runtime 的 CoreML/OpenVINO/CUDA EP、INT8/FP16 量化、动态 batch、目标硬件 p50/p90 重测。