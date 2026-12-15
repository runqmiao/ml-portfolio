"""地震相分割 —— Gradio 交互 demo。

用法:
    MPLCONFIGDIR=/tmp/mplfix ~/anaconda3/envs/celt_env/bin/python src/app.py
然后浏览器打开 http://127.0.0.1:7860
"""
import os
import sys

import numpy as np
import torch
import gradio as gr
from matplotlib.colors import ListedColormap

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from dataset import RAW, robust_norm, inst_attrs, split_ids
from model import SmallUNet, ResNetUNet
from evaluate import predict_full

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RES = os.path.join(ROOT, "results")
INL_DIR = os.path.join(RAW, "inlines")
MASK_DIR = os.path.join(RAW, "masks")

# 10 类固定配色（与论文图一致的高对比色）
CLASS_COLORS = ["#4E79A7", "#F28E2B", "#E15759", "#76B7B2", "#59A14F",
                "#EDC948", "#B07AA1", "#FF9DA7", "#9C755F", "#BAB0AC"]
CMAP10 = ListedColormap(CLASS_COLORS)
CLASS_NAMES = ["海底", "上覆层", "上中新统", "中中新统", "下中新统",
               "渐新统", "始新统", "古新统", "上白垩统", "下白垩统"]

DEVICE = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
_CACHE = {}


def load_model(name):
    if name in _CACHE:
        return _CACHE[name]
    if name == "resnet":
        m = ResNetUNet(pretrained=False)
        p = os.path.join(RES, "ckpt_resnet_block.pt")
    elif name == "joint":
        m = ResNetUNet(pretrained=False)
        p = os.path.join(RES, "ckpt_resnet_joint.pt")
    elif name == "small_3ch":
        m = SmallUNet(in_ch=3)
        p = os.path.join(RES, "ckpt_small3ch_block.pt")
    else:
        m = SmallUNet(in_ch=1)
        p = os.path.join(RES, "ckpt_small_block.pt")
    m.load_state_dict(torch.load(p, map_location="cpu"))
    m.to(DEVICE).eval()
    _CACHE[name] = m
    return m


def read_inline(num):
    """读一张 inline，返回 (振幅数组, 标签或None)。"""
    from PIL import Image
    img = np.array(Image.open(os.path.join(INL_DIR, f"inline_{num}.tiff"))).astype(np.float32)
    mp = os.path.join(MASK_DIR, f"inline_{num}_mask.png")
    msk = np.array(Image.open(mp)).astype(np.uint8) if os.path.exists(mp) else None
    return img, msk


def colorize(label):
    """类别图 -> RGB 图（matplotlib 不可用时的轻量实现）。"""
    out = np.zeros(label.shape + (3,), dtype=np.uint8)
    lut = np.array([[int(c[1:3], 16), int(c[3:5], 16), int(c[5:7], 16)]
                    for c in CLASS_COLORS], dtype=np.uint8)
    return lut[np.clip(label, 0, 9)]


def to_display(img, vmin=None, vmax=None):
    """振幅 -> 灰度可视图。"""
    lo = np.percentile(img, 1) if vmin is None else vmin
    hi = np.percentile(img, 99) if vmax is None else vmax
    g = (np.clip((img - lo) / max(hi - lo, 1e-6), 0, 1) * 255).astype(np.uint8)
    return np.stack([g] * 3, axis=-1)


def infer(model_name, num, use_upload, up_file):
    if use_upload and up_file is not None:
        from PIL import Image
        img = np.array(Image.open(up_file)).astype(np.float32)
        msk = None
        title = os.path.basename(up_file)
    else:
        img, msk = read_inline(int(num))
        title = f"inline_{num}"

    model = load_model(model_name)
    in_ch = 3 if model_name == "small_3ch" else 1
    t = inst_attrs(img) if in_ch == 3 else robust_norm(img)[None]
    prob = predict_full(model, t, DEVICE)
    pred = prob.argmax(0)

    vis = to_display(img)
    pred_rgb = colorize(pred)
    out = [title, vis, pred_rgb]

    if msk is not None:
        gt_rgb = colorize(msk)
        out.append(gt_rgb)
        acc = (pred == msk).mean()
        ious = []
        for c in range(10):
            tp = ((pred == c) & (msk == c)).sum()
            fp = ((pred == c) & (msk != c)).sum()
            fn = ((pred != c) & (msk == c)).sum()
            ious.append(tp / max(tp + fp + fn, 1))
        miou = float(np.mean(ious))
        txt = f"**{title}**　像素准确率 **{acc:.4f}**　mIoU **{miou:.4f}**\n\n"
        txt += " | ".join(f"{n} {v:.2f}" for n, v in zip(CLASS_NAMES, ious))
    else:
        out.append(np.zeros_like(pred_rgb))
        txt = f"**{title}**（无标签，仅推理）"

    return out + [txt]


def build():
    test_ids = split_ids("inline", "block")["test"]
    choices = [str(i) for i in test_ids]

    with gr.Blocks(title="地震相语义分割 Demo") as demo:
        gr.Markdown(
            "## 地震相语义分割（F3 Netherlands / U-Net）\n"
            "选择一条测线，或用 **振幅 + 瞬时相位 + 包络** 做输入消融对比。"
            "标签为人工解释的 10 类地震相。"
        )
        with gr.Row():
            with gr.Column(scale=1):
                model_name = gr.Radio(
                    [("ResNet-UNet（mIoU 0.868）", "resnet"),
                     ("SmallUNet（mIoU 0.825）", "small"),
                     ("ResNet-UNet 双方向联合训练（crossline 0.890）", "joint"),
                     ("SmallUNet + 瞬时属性（3 通道）", "small_3ch")],
                    value="resnet", label="模型")
                num = gr.Dropdown(choices, value=choices[0], label="测线编号（测试集）")
                use_upload = gr.Checkbox(False, label="改用上传文件")
                up = gr.File(label="上传 .tiff / .png 振幅图", file_types=[".tif", ".tiff", ".png"])
                btn = gr.Button("开始推理", variant="primary")
            with gr.Column(scale=3):
                title = gr.Markdown()
                with gr.Row():
                    o_amp = gr.Image(label="地震振幅", height=320)
                    o_pred = gr.Image(label="模型预测", height=320)
                    o_gt = gr.Image(label="人工标签", height=320)
                o_txt = gr.Markdown()

        btn.click(infer, [model_name, num, use_upload, up],
                  [title, o_amp, o_pred, o_gt, o_txt])
    return demo


if __name__ == "__main__":
    build().launch(server_name="127.0.0.1", server_port=7860)
