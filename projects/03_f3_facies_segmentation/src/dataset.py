"""
数据加载与切分。

关键点（这个项目最容易出错的地方）：
  相邻 inline 的地震图像几乎一样，随机按 patch 切分会让测试集信息泄漏到训练集。
  所以一律按 **inline 编号的连续区块** 切分，并在区块之间留 gap。

增强：
  只做水平翻转（沿 crossline 方向，地质上合理）。
  不做垂直翻转 —— 时间轴翻转等于把地层倒过来，违反地质规律。
"""
import glob
import os
import re

import numpy as np
import torch
from PIL import Image
from torch.utils.data import Dataset

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RAW = os.path.join(ROOT, "data", "raw")

IMG_MEAN = 0.0   # 用逐图 robust 归一化，全局均值无意义
IMG_STD = 1.0

# 按 inline 编号的连续区块切分，gap 用来隔断空间自相关
# 注意：inline 701-750 的掩膜是伪影（c0 从 3.9% 突跳到 41.4% 并恒定，
#       是层位未解释区域的填充），必须剔除，否则测试指标被系统性压低。
SPLIT = {
    "train": (100, 499),
    "val": (510, 559),
    "test": (570, 700),
}
EXCLUDE = [(500, 509), (560, 569), (701, 750)]

# crossline 方向：951 条中 300 整条掩膜全 0（占位空图）、1250 的 c0 跳到 32%（填充伪影），剔除。
# 切分同样按连续区块 + gap，做法与 inline 一致。
CROSS_SPLIT = {
    "train": (301, 839),
    "val": (860, 899),
    "test": (920, 1249),
}
CROSS_EXCLUDE = [(300, 300), (840, 859), (900, 919), (1250, 1250)]


def _list_ids(kind="inline"):
    """以 mask 目录为权威索引（图像可能还没下完，mask 一定是全的）。"""
    d = os.path.join(RAW, "masks")
    ids = []
    for p in glob.glob(os.path.join(d, f"{kind}_*_mask.png")):
        m = re.search(rf"{kind}_(\d+)_mask\.png$", os.path.basename(p))
        if m:
            ids.append(int(m.group(1)))
    return sorted(ids)


def split_ids(kind="inline", mode="block"):
    """返回 {'train': [...], 'val': [...], 'test': [...]}

    mode='block'  按连续区块切，块间留 gap —— 真实泛化，这是主结果
    mode='random' 随机分配测线 —— 相邻测线高度相似，训练集能"记住"测试集，
                  得到的是虚高数字，专门用来说明泄漏有多大
    """
    all_ids = _list_ids(kind)
    if mode == "random":
        # 随机切也必须剔除伪影区，否则和分块切不在同一批数据上，对照不公平
        all_ids = [i for i in all_ids
                   if not any(lo <= i <= hi for lo, hi in EXCLUDE)
                   and any(lo <= i <= hi for lo, hi in SPLIT.values())]
        rng = np.random.RandomState(0)
        ids = np.array(all_ids)
        rng.shuffle(ids)
        n = len(ids)
        n_tr, n_va = int(n * 0.68), int(n * 0.10)
        return {"train": sorted(ids[:n_tr].tolist()),
                "val": sorted(ids[n_tr:n_tr + n_va].tolist()),
                "test": sorted(ids[n_tr + n_va:].tolist())}

    out = {}
    for name, (lo, hi) in SPLIT.items():
        out[name] = [i for i in all_ids if lo <= i <= hi]
    return out


def robust_norm(a):
    """按 1%/99% 分位裁剪后线性拉伸到 [-1, 1]，避免强振幅单点压死整体对比度。"""
    lo, hi = np.percentile(a, [1, 99])
    if hi - lo < 1e-6:
        hi = lo + 1.0
    a = np.clip(a, lo, hi)
    return ((a - lo) / (hi - lo) * 2 - 1).astype(np.float32)


def inst_attrs(img):
    """瞬时属性三通道：振幅 / 瞬时相位余弦 / 包络。

    沿时间轴做 Hilbert 变换得到解析信号 z = x + iH(x)：
      包络      = |z|
      相位余弦  = x / |z|
    相位余弦对"反射轴在哪"最敏感，包络对"强反射"敏感，两者与振幅互补。
    """
    from scipy.signal import hilbert
    a = robust_norm(img)
    z = hilbert(img.astype(np.float64), axis=0)
    env = np.abs(z).astype(np.float32)
    cos_ph = (img / (env + 1e-6)).astype(np.float32)
    return np.stack([a, cos_ph, robust_norm(env)])


def load_mask(kind, num, raw_dir=RAW):
    mp = os.path.join(raw_dir, "masks", f"{kind}_{num}_mask.png")
    return np.array(Image.open(mp))


def load_one(kind, num, raw_dir=RAW):
    img_dir = "inlines" if kind == "inline" else "crosslines"
    ip = None
    for ext in (".tiff", ".tif", ".png"):
        cand = os.path.join(raw_dir, img_dir, f"{kind}_{num}{ext}")
        if os.path.exists(cand):
            ip = cand
            break
    if ip is None:
        raise FileNotFoundError(f"{kind}_{num} 图像缺失于 {img_dir}")
    mp = os.path.join(raw_dir, "masks", f"{kind}_{num}_mask.png")
    img = np.array(Image.open(ip), dtype=np.float32)
    msk = np.array(Image.open(mp))
    return img, msk


def load_tensor(kind, num, in_ch=1):
    """返回 (C,H,W) 归一化输入 + 掩膜。in_ch=1 只用振幅，=3 加瞬时属性。"""
    img, msk = load_one(kind, num)
    if in_ch == 1:
        t = robust_norm(img)[None]
    else:
        t = inst_attrs(img)
    return t, msk


class PatchDataset(Dataset):
    """训练用：每张图随机裁若干 patch。

    mode='train' : 随机位置 + 水平翻转
    mode='eval'  : 规则网格，返回 (patch, mask, 图号, 行起点, 列起点)
    """

    def __init__(self, kind, ids, patch=224, stride=112, mode="train",
                 patches_per_image=4, augment=True, in_ch=1):
        self.kind = kind
        self.in_ch = in_ch
        self.ids = list(ids)
        self.patch = patch
        self.stride = stride
        self.mode = mode
        self.ppi = patches_per_image
        self.augment = augment
        self._cache = {}

        if mode == "eval":
            # 预排所有窗口位置
            self.windows = []
            for n in self.ids:
                img, _ = self._get(n)
                h, w = img.shape[1:]
                rs = list(range(0, max(h - patch, 0) + 1, stride))
                cs = list(range(0, max(w - patch, 0) + 1, stride))
                if rs[-1] + patch < h:
                    rs.append(h - patch)
                if cs[-1] + patch < w:
                    cs.append(w - patch)
                for r in rs:
                    for c in cs:
                        self.windows.append((n, r, c))

    def _get(self, num):
        if num not in self._cache:
            img, msk = load_one(self.kind, num)
            t = robust_norm(img)[None] if self.in_ch == 1 else inst_attrs(img)
            self._cache[num] = (t, msk)
        return self._cache[num]

    def __len__(self):
        if self.mode == "eval":
            return len(self.windows)
        return len(self.ids) * self.ppi

    def __getitem__(self, idx):
        if self.mode == "eval":
            num, r, c = self.windows[idx]
            img, msk = self._get(num)
            p = self.patch
            xi = img[:, r:r + p, c:c + p]
            yi = msk[r:r + p, c:c + p].astype(np.int64)
            return (torch.from_numpy(np.ascontiguousarray(xi)),
                    torch.from_numpy(yi), num, r, c)

        num = self.ids[idx // self.ppi]
        img, msk = self._get(num)
        h, w = img.shape[1:]
        p = self.patch
        if self.augment:
            r = np.random.randint(0, max(h - p, 0) + 1)
            c = np.random.randint(0, max(w - p, 0) + 1)
        else:
            r = max((h - p) // 2, 0)
            c = max((w - p) // 2, 0)
        xi = img[:, r:r + p, c:c + p]
        yi = msk[r:r + p, c:c + p].astype(np.int64)

        if self.augment and np.random.rand() < 0.5:
            xi = xi[:, :, ::-1]
            yi = yi[:, ::-1]

        return (torch.from_numpy(np.ascontiguousarray(xi)),
                torch.from_numpy(np.ascontiguousarray(yi)))


class JointPatchDataset(PatchDataset):
    """多方向联合训练。

    pairs 形如 [("inline", 120), ..., ("crossline", 450), ...]。
    两个方向的剖面尺寸不同（inline 462x951、crossline 462x651），
    只用同一套 patch 尺寸随机裁剪，所以不需要 resize。
    """

    def __init__(self, pairs, patch=224, patches_per_image=4, augment=True, in_ch=1):
        self.pairs = list(pairs)
        self.patch = patch
        self.ppi = patches_per_image
        self.augment = augment
        self.in_ch = in_ch
        self.mode = "train"
        self._cache = {}
        self.ids = [n for _, n in self.pairs]

    def _get(self, key):
        if key not in self._cache:
            kind, num = key
            img, msk = load_one(kind, num)
            t = robust_norm(img)[None] if self.in_ch == 1 else inst_attrs(img)
            self._cache[key] = (t, msk)
        return self._cache[key]

    def __len__(self):
        return len(self.pairs) * self.ppi

    def __getitem__(self, idx):
        key = self.pairs[idx // self.ppi]
        img, msk = self._get(key)
        h, w = img.shape[1:]
        p = self.patch
        if self.augment:
            r = np.random.randint(0, max(h - p, 0) + 1)
            c = np.random.randint(0, max(w - p, 0) + 1)
        else:
            r = max((h - p) // 2, 0)
            c = max((w - p) // 2, 0)
        xi = img[:, r:r + p, c:c + p]
        yi = msk[r:r + p, c:c + p].astype(np.int64)
        if self.augment and np.random.rand() < 0.5:
            xi = xi[:, :, ::-1]
            yi = yi[:, ::-1]
        return (torch.from_numpy(np.ascontiguousarray(xi)),
                torch.from_numpy(np.ascontiguousarray(yi)))


def class_counts_joint(pairs, n_class=10):
    """联合训练集的类别像素统计（inline + crossline 一起算）。"""
    cnt = np.zeros(n_class, dtype=np.int64)
    for kind, n in pairs:
        cnt += np.bincount(load_mask(kind, n).ravel(), minlength=n_class)
    return cnt


def cross_ids(part):
    """crossline 的区块切分。"""
    a, b = CROSS_SPLIT[part]
    return [i for i in _list_ids("crossline") if a <= i <= b]


def class_counts(ids, kind="inline", n_class=10):
    """统计训练集各类像素数，用于重加权。"""
    cnt = np.zeros(n_class, dtype=np.int64)
    for n in ids:
        m = load_mask(kind, n)
        cnt += np.bincount(m.ravel(), minlength=n_class)
    return cnt


if __name__ == "__main__":
    sp = split_ids("inline")
    for k, v in sp.items():
        print(f"{k:6s} {len(v):4d} 张  {min(v)}-{max(v)}")
