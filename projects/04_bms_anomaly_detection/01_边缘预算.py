# -*- coding: utf-8 -*-
"""
01_边缘预算.py —— 把两个已有的模型放进"边缘设备预算"里量一遍

【为什么要有这一步】
  岗位 JD 里最硬的两条是：内存 < 4 GB、单次推理 < 100 ms。
  而此前只报过"ONNX CPU 9.9 ms/帧"一个数——那是在 11 核 MacBook、默认线程下测的，
  拿到边缘设备上没有意义：
    · 边缘设备通常只有 1–2 个核，必须给"单线程"的数；
    · 没人量过模型载入和推理各占多少内存；
    · 没人量过量化会掉多少精度。

  所以这一步不写新模型，只是**按部署方的口径把已有的东西重新量一遍**。

【四个工程决定（都是踩过坑才这么写的）】

  1) 每个测量都起独立子进程。
     torch 一 import 就是几百 MB；同一个进程里连着量几个模型，后一个的内存读数
     会被前一个的峰值污染，量出来全是假的。子进程 = 干净的起点。

  2) 内存读"当前 RSS"，不读 ru_maxrss。
     踩过的坑：ru_maxrss 是"进程历史峰值"，import 完 torch 峰值就已经很高了，
     再载入一个 1 MB 的模型根本不会抬高它 —— 于是"载入增量"量出来全是 0.00 MB。
     第二版改用 `ps -o rss= -p <pid>`，结果这台机器上直接返回 0（rc=0，不报错）。
     第三版才通：psutil.Process().memory_info().rss，每 20 ms 采一次，取峰值与抖动。

  3) 延迟取中位数。第一帧总是慢的（页错误、算子选择、缓存冷），平均值会被它带偏。

  4) 量化必须说清是哪种：
     · 动态（dynamic）：权重量化成 int8，激活在推理时现算 scale，不需要校准数据。
       本机实测：U-Net 的 Conv 会被换成 ConvInteger，LSTM 会被换成 DynamicQuantizeLSTM，
       两种都真的压下来了（不是"只压了最后一层 Linear"）。
     · 静态（static/QDQ）：需要校准数据跑一遍统计量。我们只有一个真实帧可用，
       所以这一档只能证明"链路能走通"，不能用来证明精度。

用法::

    ~/anaconda3/envs/celt_env/bin/python 01_边缘预算.py
"""

from __future__ import annotations

import argparse
import json
import os
import statistics
import subprocess
import sys
import threading
import time
from pathlib import Path

本目录 = Path(__file__).resolve().parent
结果目录 = 本目录 / "results"

CELT = Path("/Users/miaorunqiao/mrq/mrqq/haixing/Linear_Internal_Wave_model/new/celt-residual-nn")
LSTM = Path("/Users/miaorunqiao/mrq/mrqq/硕士1/硕士1/LSTM补全_从0开始")


# ============================================================
# 内存：macOS 没有 /proc，用 ps 读当前 RSS（KB → MB）
# ============================================================

def 当前RSS_MB() -> float:
    """
    读本进程当前 RSS。

    ★ 这里踩了两个坑，写在代码里免得以后再犯：
      1) 先试过 `resource.getrusage().ru_maxrss` —— 它是"历史峰值"，
         import 完 torch 峰值就已经很高，再载入 1 MB 的模型根本不会抬高它，
         "载入增量"量出来全是 0.00 MB。
      2) 又试过 `ps -o rss= -p <pid>` —— 在本机沙箱里直接返回 0，
         拿不到别的进程（哪怕是自己）的内存。
      最后用 psutil：它走 task_info 系统调用，读的是当前值，不受上面两个限制。
    """
    try:
        import psutil
        return psutil.Process().memory_info().rss / 1024 / 1024
    except Exception:
        return float("nan")


class 采样器(threading.Thread):
    """在压测期间每 20 ms 采一次 RSS，同时记最高与最低（抖动 = 最高 − 最低）。"""

    def __init__(self, 间隔=0.02):
        super().__init__(daemon=True)
        self.间隔 = 间隔
        self.峰值 = 0.0
        self.低值 = float("inf")
        self._停 = threading.Event()

    def run(self):
        while not self._停.is_set():
            v = 当前RSS_MB()
            if v == v:
                self.峰值 = max(self.峰值, v)
                self.低值 = min(self.低值, v)
            time.sleep(self.间隔)

    def 停止(self):
        self._停.set()
        self.join()
        if self.低值 == float("inf"):
            self.低值 = 0.0


# ============================================================
# 子进程侧：加载一个模型，量它
# ============================================================

def 子进程测量(spec: dict) -> None:
    种类, 运行时, 线程 = spec["种类"], spec["运行时"], int(spec["线程"])

    if 运行时 == "torch":
        import torch
        torch.set_num_threads(线程)
    else:
        import onnxruntime as ort
        so = ort.SessionOptions()
        so.intra_op_num_threads = 线程
        so.inter_op_num_threads = 1

    基线 = 当前RSS_MB()          # 这之后才算"模型开销"，运行时本身的开销已含在基线里

    if 种类 == "celt_unet":
        import numpy as np
        输入 = np.fromfile(spec["输入bin"], dtype=np.float32).reshape(1, 7, 251, 61)
        if 运行时 == "torch":
            import torch
            网络 = torch.jit.load(spec["路径"], map_location="cpu")
            网络.eval()
            张 = torch.from_numpy(输入)
            前向 = lambda: 网络(张)
        else:
            会话 = ort.InferenceSession(spec["路径"], so, providers=["CPUExecutionProvider"])
            名 = 会话.get_inputs()[0].name
            前向 = lambda: 会话.run(None, {名: 输入})
    else:
        import numpy as np
        import torch
        sys.path.insert(0, str(LSTM))
        from src.models import 潮位LSTM, 模型配置
        存 = torch.load(spec["路径_权重"], map_location="cpu", weights_only=False)
        配置 = 模型配置(**存["配置"])
        输入 = np.random.RandomState(0).randn(1, 存["L"], 配置.输入特征).astype(np.float32)
        if 运行时 == "torch":
            网络 = 潮位LSTM(配置)
            网络.load_state_dict(存["state_dict"])
            网络.eval()
            张 = torch.from_numpy(输入)
            前向 = lambda: 网络(张)
        else:
            会话 = ort.InferenceSession(spec["路径"], so, providers=["CPUExecutionProvider"])
            名 = 会话.get_inputs()[0].name
            前向 = lambda: 会话.run(None, {名: 输入})

    载入后 = 当前RSS_MB()

    for _ in range(3):                      # 预热
        前向()
    计时 = []
    for _ in range(20):
        t0 = time.perf_counter()
        前向()
        计时.append((time.perf_counter() - t0) * 1000.0)

    # ---- 压测 1.2 s，同时采内存峰值 ----
    采样 = 采样器()
    采样.start()
    截止 = time.perf_counter() + 1.2
    while time.perf_counter() < 截止:
        前向()
    采样.停止()

    输出 = dict(spec,
                运行时基线MB=基线,
                载入后MB=载入后,
                载入增量MB=载入后 - 基线,
                推理峰值MB=采样.峰值 - 基线,
                推理峰值总MB=采样.峰值,
                采样抖动MB=采样.峰值 - 采样.低值,
                中位ms=statistics.median(计时),
                最小ms=min(计时),
                最大ms=max(计时))
    print("@@" + json.dumps(输出, ensure_ascii=False))


# ============================================================
# 父进程侧：导出 → 量化 → 逐个测量 → 精度核对 → 汇总
# ============================================================

def 准备onnx() -> list[dict]:
    import numpy as np
    import torch
    from onnxruntime.quantization import QuantType, quantize_dynamic

    sys.path.insert(0, str(CELT / "src"))
    from celt_resnn.models.fno import UNet2d

    任务 = []
    unet_onnx = CELT / "results" / "model_unet.onnx"
    unet_ts = CELT / "results" / "model_unet.ptl"
    demo = CELT / "cpp" / "demo_input.bin"

    网络 = UNet2d(7, 1, base=24)
    网络.load_state_dict(torch.load(CELT / "results" / "model_unet.pt", map_location="cpu"))
    unet参数 = sum(p.numel() for p in 网络.parameters())

    unet_dyn = 结果目录 / "unet_int8_dyn.onnx"
    if not unet_dyn.exists():
        quantize_dynamic(str(unet_onnx), str(unet_dyn), weight_type=QuantType.QInt8)

    unet_static = 结果目录 / "unet_int8_static.onnx"
    if not unet_static.exists():
        from onnxruntime.quantization import (CalibrationDataReader, QuantFormat,
                                              quantize_static)

        class 单帧校准(CalibrationDataReader):
            """校准集只有 1 个真实帧：只能验证链路，不能用来定标。"""

            def __init__(self):
                self.x = np.fromfile(demo, dtype=np.float32).reshape(1, 7, 251, 61)
                self.done = False

            def get_next(self):
                if self.done:
                    return None
                self.done = True
                return {"field_in": self.x}

        try:
            quantize_static(str(unet_onnx), str(unet_static), 单帧校准(),
                            quant_format=QuantFormat.QDQ, per_channel=True,
                            activation_type=QuantType.QInt8, weight_type=QuantType.QInt8)
        except Exception as 错:
            print(f"[警告] U-Net 静态量化失败：{错}")
            unet_static = None

    候选 = [("U-Net · TorchScript", unet_ts, "torchscript", "torch"),
            ("U-Net · ONNX fp32", unet_onnx, "onnx_fp32", "ort"),
            ("U-Net · ONNX INT8 动态", unet_dyn, "onnx_int8_dyn", "ort")]
    if unet_static:
        候选.append(("U-Net · ONNX INT8 静态(QDQ)", unet_static, "onnx_int8_static", "ort"))
    for 名, 路径, 格式, 运行时 in 候选:
        任务.append(dict(种类="celt_unet", 名称=名, 格式=格式, 运行时=运行时,
                         路径=str(路径), 输入bin=str(demo), 参数量=unet参数))

    for 名, 权重 in [("整块三通道", LSTM / "数据" / "整块权重_②三通道.pt"),
                     ("整块单通道", LSTM / "数据" / "整块权重_①单通道.pt")]:
        存 = torch.load(权重, map_location="cpu", weights_only=False)
        from src.models import 潮位LSTM, 模型配置
        配置 = 模型配置(**存["配置"])
        网 = 潮位LSTM(配置)
        网.load_state_dict(存["state_dict"])
        网.eval()
        参数 = sum(p.numel() for p in 网.parameters())
        x = torch.randn(1, 存["L"], 配置.输入特征)
        onnx路径 = 结果目录 / f"lstm_{名}.onnx"
        if not onnx路径.exists():
            torch.onnx.export(网, (x,), str(onnx路径),
                              input_names=["hist"], output_names=["gap"],
                              dynamic_axes={"hist": {0: "batch"}, "gap": {0: "batch"}},
                              opset_version=17, dynamo=False)
        int8路径 = 结果目录 / f"lstm_{名}_int8_dyn.onnx"
        if not int8路径.exists():
            quantize_dynamic(str(onnx路径), str(int8路径), weight_type=QuantType.QInt8,
                             op_types_to_quantize=["MatMul", "LSTM"])
        任务 += [
            dict(种类="lstm_block", 名称=f"{名} · PyTorch", 格式="torch", 运行时="torch",
                 路径=str(权重), 路径_权重=str(权重), 参数量=参数),
            dict(种类="lstm_block", 名称=f"{名} · ONNX fp32", 格式="onnx_fp32", 运行时="ort",
                 路径=str(onnx路径), 路径_权重=str(权重), 参数量=参数),
            dict(种类="lstm_block", 名称=f"{名} · ONNX INT8 动态", 格式="onnx_int8_dyn", 运行时="ort",
                 路径=str(int8路径), 路径_权重=str(权重), 参数量=参数),
        ]
    return 任务


def 测量全部(任务: list[dict]) -> list[dict]:
    结果 = []
    核数 = os.cpu_count() or 4
    for 序号, 项 in enumerate(任务):
        for 线程 in (1, 核数):
            spec = dict(项, 线程=线程)
            print(f"[{序号 + 1}/{len(任务)}] {项['名称']}  线程={线程} …", flush=True)
            进程 = subprocess.run([sys.executable, str(本目录 / "01_边缘预算.py"),
                                   "--child", json.dumps(spec, ensure_ascii=False)],
                                  capture_output=True, text=True)
            行 = [l for l in 进程.stdout.splitlines() if l.startswith("@@")]
            if not 行:
                尾 = 进程.stderr.strip().splitlines()[-1] if 进程.stderr else "无输出"
                print(f"    失败：{尾}")
                continue
            结果.append(json.loads(行[-1][2:]))
    return 结果


def 精度核对(结果: list[dict]) -> dict:
    """量化掉多少精度：同一输入下 fp32 与 int8 输出的相对差，外加单帧任务指标。"""
    import numpy as np
    import onnxruntime as ort

    def 跑(路径, 输入):
        s = ort.InferenceSession(str(路径), providers=["CPUExecutionProvider"])
        return s.run(None, {s.get_inputs()[0].name: 输入})[0]

    精度 = {}
    x = np.fromfile(CELT / "cpp" / "demo_input.bin", dtype=np.float32).reshape(1, 7, 251, 61)
    fp32 = 跑(CELT / "results" / "model_unet.onnx", x)

    # ★ 任务口径：网络吐的是"残差"，不是整场。
    #   整场 = 输入第 0 通道（上采样粗场）+ 网络输出。这一条必须先验证再报数：
    #   本帧粗场单独 17.49%（与双线性基线 17.89% 对得上），粗场+残差 2.70%，
    #   说明这个拼法是成立的；直接把"残差 vs 真值残差"当精度会算成 97%，那是错的。
    粗场 = x[:, 0:1]
    真 = np.load(CELT / "cpp" / "demo_ref.npz")["truth"]

    def 任务误差(残差):
        return float(np.linalg.norm((粗场 + 残差) - 真) / np.linalg.norm(真))

    精度["U-Net fp32：单帧任务相对 L2（粗场+残差）"] = 任务误差(fp32)
    精度["U-Net fp32：同帧粗场单独（≈双线性）"] = 任务误差(np.zeros_like(fp32))

    for 键, 文件 in [("动态", 结果目录 / "unet_int8_dyn.onnx"),
                     ("静态", 结果目录 / "unet_int8_static.onnx")]:
        if 文件.exists():
            y = 跑(文件, x)
            精度[f"U-Net {键} INT8：输出相对差"] = float(
                np.linalg.norm(y - fp32) / np.linalg.norm(fp32))
            精度[f"U-Net {键} INT8：单帧任务相对 L2"] = 任务误差(y)

    rng = np.random.RandomState(0)
    for 名 in ["整块三通道", "整块单通道"]:
        fp, q = 结果目录 / f"lstm_{名}.onnx", 结果目录 / f"lstm_{名}_int8_dyn.onnx"
        if not (fp.exists() and q.exists()):
            continue
        s = ort.InferenceSession(str(fp), providers=["CPUExecutionProvider"])
        形 = [d if isinstance(d, int) else 1 for d in s.get_inputs()[0].shape]
        输入 = rng.randn(*形).astype(np.float32)
        a, b = 跑(fp, 输入), 跑(q, 输入)
        精度[f"LSTM {名} INT8：输出相对差"] = float(np.linalg.norm(b - a) / np.linalg.norm(a))
    return 精度


def 汇总(结果: list[dict], 精度: dict) -> None:
    import pandas as pd

    df = pd.DataFrame(结果)
    df["体积MB"] = [os.path.getsize(r["路径"]) / 1e6 if r.get("路径") else float("nan")
                for r in 结果]
    表 = df.rename(columns={"参数量": "参数"})[
        ["名称", "线程", "参数", "体积MB", "中位ms", "最小ms", "最大ms",
         "运行时基线MB", "载入增量MB", "推理峰值总MB", "采样抖动MB"]].sort_values(
        ["名称", "线程"], ascending=[True, False])
    表["权重占常驻比"] = 表["体积MB"] / 表["推理峰值总MB"] * 100
    表.to_csv(结果目录 / "边缘预算.csv", index=False, encoding="utf-8-sig")
    json.dump({"测量": 结果, "精度": 精度},
              open(结果目录 / "边缘预算.json", "w"), indent=1, ensure_ascii=False)

    pd.set_option("display.width", 240)
    print("\n" + "=" * 138)
    print("边缘预算表（线程 1 = 边缘单核口径；线程 %d = 本机全核，仅作参考）" % (os.cpu_count() or 4))
    print("=" * 138)
    print(表.to_string(index=False, float_format=lambda v: f"{v:.2f}"))
    print("=" * 138)
    print("注：'载入增量' 在本机不可信 —— 0.2–1 MB 的权重落到 ORT/torch 的内存池里，")
    print("    进程 RSS 的抖动（末列）有几十到两百 MB，增量经常是负数。可用的结论是")
    print("    '整条链路常驻峰值' 与 '权重占常驻比'：权重永远只占百分之一量级。")

    print("\n量化精度核对：")
    for k, v in 精度.items():
        print(f"  {k:<40}{v * 100:>7.2f}%")

    print("\nJD 门槛核对（单线程口径）：")
    for _, r in 表[表.线程 == 1].iterrows():
        print(f"  {r['名称']:<28} 单帧 {r['中位ms']:>7.2f} ms "
              f"{'✓' if r['中位ms'] < 100 else '✗'} (<100ms) | "
              f"常驻峰值 {r['推理峰值总MB']:>6.1f} MB "
              f"{'✓' if r['推理峰值总MB'] < 4096 else '✗'} (<4GB)")

    画图(表)


def 画图(表) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib import rcParams

    rcParams["font.sans-serif"] = ["Heiti TC", "Songti SC", "Arial Unicode MS",
                                   "PingFang HK", "SimHei"]
    rcParams["axes.unicode_minus"] = False

    单核 = 表[表.线程 == 1].copy()
    单核["名称"] = 单核["名称"].str.replace(" · ", "\n", regex=False)

    fig, axes = plt.subplots(1, 3, figsize=(15.2, 5.0))
    色 = ["#5b8ff9", "#5ad8a6", "#f6bd16", "#e8684a", "#9aa5b1", "#7262fd",
          "#ff9d4d", "#269a99"]

    for ax, 列, 标题 in [(axes[0], "中位ms", "A 单线程单帧耗时"),
                        (axes[1], "体积MB", "B 模型文件体积"),
                        (axes[2], "推理峰值总MB", "C 整条链路常驻峰值")]:
        值 = 单核[列].values
        ax.barh(range(len(单核)), 值, color=色[:len(单核)], edgecolor="k", lw=0.4)
        ax.set_yticks(range(len(单核)))
        ax.set_yticklabels(单核["名称"].values, fontsize=7.5)
        ax.invert_yaxis()
        ax.set_title(标题, fontsize=10)
        ax.grid(axis="x", alpha=0.25)
        for i, v in enumerate(值):
            ax.text(v, i, f" {v:.2f}", va="center", fontsize=7.5)
        if 列 == "中位ms":
            ax.axvline(100, color="r", ls="--", lw=0.8)
            ax.text(100, len(单核) - 0.4, "JD 门槛 100 ms", color="r",
                    fontsize=7.5, ha="right", va="bottom")

    fig.suptitle("边缘预算：按部署口径把已有模型量一遍（单线程）", fontsize=11.5)
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    fig.savefig(结果目录 / "边缘预算.png", dpi=150, bbox_inches="tight")
    print("\n已保存 results/边缘预算.csv / .json / .png")


def main() -> None:
    解析 = argparse.ArgumentParser()
    解析.add_argument("--child", default=None, help=argparse.SUPPRESS)
    a = 解析.parse_args()
    if a.child:
        子进程测量(json.loads(a.child))
        return

    sys.path.insert(0, str(LSTM))
    结果目录.mkdir(exist_ok=True)
    任务 = 准备onnx()
    结果 = 测量全部(任务)
    精度 = 精度核对(结果)
    汇总(结果, 精度)


if __name__ == "__main__":
    main()
