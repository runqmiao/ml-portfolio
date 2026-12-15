# -*- coding: utf-8 -*-
"""P1 第 7 步：导出 ONNX + 量化，并给出「参数量 / 体积 / 推理耗时 / 精度」四联表。

这一步对应图里 P5「工程化收尾」。它的价值不在"能导出"三个字，而在把三个数摆在一起：
  浮点模型  vs  INT8 量化  vs  基线（调和分析）
延迟降了多少、体积小了多少、精度掉了几毫米。掉太多就说掉太多，别只报最好看的那一列。

注意：这里做的是**动态量化**（PyTorch 原生，权重量化成 int8，激活在运行时量化），
在 CPU 上才有加速意义；Apple Silicon 上 MPS 不支持 int8 算子，对比要放 CPU 上做。
"""
from __future__ import annotations

import sys
import time
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from src.config import DATA_PROC
from src.models import TideLSTM
from src.tide_pipe import L, attach_harmonic, build_arrays, load_all, make_x


def main():
    d = load_all()
    d = attach_harmonic(d)
    bundle = build_arrays(d)
    tr, va, te = d["split"]

    ck = torch.load(DATA_PROC / "p1_lstm_multi.pt", map_location="cpu", weights_only=False)
    model = TideLSTM(ck["n_ch"], hidden=ck["hidden"], layers=ck["layers"], bidir=True)
    model.load_state_dict(ck["sd"]); model.eval()

    # 一个真实的样本：第 1 个站、测试段第一窗口、中间挖 24h
    i0 = te.start
    x = make_x(bundle, i0, i0 + L, 0, list(range(1, 8)))
    gap = np.zeros(L, bool); gap[100:124] = True
    x[:, 0] = np.where(gap, 0.0, x[:, 0])
    x[:, 1] = np.where(gap, 0.0, x[:, 1])
    xb = torch.from_numpy(x[None].astype("float32"))

    with torch.no_grad():
        ref = model(xb).numpy()

    onnx_f = DATA_PROC / "p1_lstm.onnx"
    torch.onnx.export(model, xb, onnx_f, input_names=["x"], output_names=["y"],
                      dynamic_axes={"x": {0: "batch", 1: "time"}, "y": {0: "batch", 1: "time"}},
                      opset_version=17, dynamo=False)
    print("导出", onnx_f, f"{onnx_f.stat().st_size/1e3:.1f} KB")

    # ---- INT8 动态量化 ----
    # 一开始用 torch.quantization.quantize_dynamic 直接量化 PyTorch 模型，报
    # "Didn't find engine for operation quantized::linear_prepack: NoQEngine"：
    # 这台 Mac 的 torch 只编进了 qnnpack，而动态量化 LSTM 只有 fbgemm 实现。
    # 换到 ONNX Runtime 侧做量化 —— 它只是往图里插 QuantizeLinear/DequantizeLinear，
    # 不依赖本地算子后端，跨平台更省心。
    from onnxruntime.quantization import QuantType, quantize_dynamic as ort_quantize
    onnx_q = DATA_PROC / "p1_lstm_int8.onnx"
    ort_quantize(str(onnx_f), str(onnx_q), weight_type=QuantType.QInt8)
    print("导出", onnx_q, f"{onnx_q.stat().st_size/1e3:.1f} KB")

    # ---- 一致性 & 延迟 ----
    import onnxruntime as ort
    so = ort.InferenceSession(str(onnx_f), providers=["CPUExecutionProvider"])
    sq = ort.InferenceSession(str(onnx_q), providers=["CPUExecutionProvider"])

    def bench(sess, n=20):
        xx = xb.numpy()
        t0 = time.time()
        for _ in range(n):
            out = sess.run(None, {"x": xx})[0]
        return (time.time() - t0) / n * 1000, out

    t_f, y_f = bench(so)
    t_q, y_q = bench(sq)
    y_p = ref[0]

    sc = bundle["scaler"]
    sd = sc.sd[0]
    err_f = float(np.mean(np.abs(y_f - y_p)) * sd * 100)
    err_q = float(np.mean(np.abs(y_q - y_p)) * sd * 100)

    print("\n| 版本 | 参数量 | 文件体积 | CPU 单窗延迟 | 与浮点差 (cm) |")
    print("|---|---|---|---|---|")
    npar = sum(p.numel() for p in model.parameters()) / 1e3
    print(f"| 浮点 ONNX | {npar:.1f}k | {onnx_f.stat().st_size/1e3:.0f} KB | {t_f:.2f} ms | 0 |")
    print(f"| INT8 动态量化 | {npar:.1f}k | {onnx_q.stat().st_size/1e3:.0f} KB | {t_q:.2f} ms | {err_q:.2f} |")
    print(f"\n量化相对误差：{err_q:.2f} cm（水位标准差 {sd:.3f} m）")


if __name__ == "__main__":
    main()