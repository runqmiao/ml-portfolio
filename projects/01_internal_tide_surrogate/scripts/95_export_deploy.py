# -*- coding: utf-8 -*-
"""95_export_deploy.py —— 把训练好的重建网络导出为可部署格式并测速。

产物：
  results/model_<tag>.onnx    ONNX（部署到 C++/TensorRT/边缘端）
  results/model_<tag>.ptl     TorchScript（C++ 直接 libtorch 加载）
  results/bench_<tag>.json    推理耗时与一致性

用法：95_export_deploy.py <tag>
"""
import os, sys, json, time
import numpy as np
import torch
import torch.nn.functional as F

HERE = os.path.dirname(os.path.abspath(__file__)); PROJ = os.path.dirname(HERE)
sys.path.insert(0, os.path.join(PROJ, "src"))
from celt_resnn.models.fno import FNO2d, UNet2d  # noqa: E402

R = os.path.join(PROJ, "results")
tag = sys.argv[1] if len(sys.argv) > 1 else "unet"
kind = "unet" if tag.startswith("unet") else "fno"
net = UNet2d(7, 1, base=24) if kind == "unet" else FNO2d(7, 1, width=32, modes1=24, modes2=12)
net.load_state_dict(torch.load(os.path.join(R, "model_%s.pt" % tag), map_location="cpu"))
net.eval()

x = torch.randn(1, 7, 251, 61)
with torch.no_grad():
    y = net(x)

# ---- ONNX ----
onnx_p = os.path.join(R, "model_%s.onnx" % tag)
torch.onnx.export(net, (x,), onnx_p,
                  input_names=["field_in"], output_names=["residual"],
                  dynamic_axes={"field_in": {0: "batch"}, "residual": {0: "batch"}},
                  opset_version=17, dynamo=False)
print("ONNX  %s  %.2f MB" % (onnx_p, os.path.getsize(onnx_p) / 1e6))

# ---- TorchScript ----
ts_p = os.path.join(R, "model_%s.ptl" % tag)
ts = torch.jit.trace(net, x)
ts.save(ts_p)
print("TorchScript %s  %.2f MB" % (ts_p, os.path.getsize(ts_p) / 1e6))

# ---- 一致性 ----
import onnxruntime as ort
sess = ort.InferenceSession(onnx_p, providers=["CPUExecutionProvider"])
xo = sess.run(None, {"field_in": x.numpy()})[0]
err = float(np.abs(xo - y.numpy()).max())
print("ONNX vs PyTorch 最大偏差 %.2e" % err)

# ---- 测速 ----
x8 = x.repeat(8, 1, 1, 1)
with torch.no_grad():
    for _ in range(2): net(x8)
    t0 = time.time()
    for _ in range(10): net(x8)
    t_torch = (time.time() - t0) / 10 / 8 * 1000
xo8 = {"field_in": x8.numpy()}
for _ in range(2): sess.run(None, xo8)
t0 = time.time()
for _ in range(10): sess.run(None, xo8)
t_ort = (time.time() - t0) / 10 / 8 * 1000

# SCHISM 侧参照：8 天 2DV 算例实测墙钟 ~5800 s / 160 帧 ≈ 36 s/帧
t_schism = 36.4
res = {"tag": tag, "onnx_mb": os.path.getsize(onnx_p) / 1e6, "ts_mb": os.path.getsize(ts_p) / 1e6,
       "max_abs_diff": err, "ms_per_frame_torch_cpu": t_torch, "ms_per_frame_ort_cpu": t_ort,
       "schism_s_per_frame": t_schism, "speedup_ort": t_schism / (t_ort / 1000)}
json.dump(res, open(os.path.join(R, "bench_%s.json" % tag), "w"), indent=1)
print("单帧推理：PyTorch CPU %.1f ms / ONNX Runtime CPU %.1f ms；相对 SCHISM（%.1f s/帧）加速 %.0f 倍"
      % (t_torch, t_ort, t_schism, res["speedup_ort"]))
