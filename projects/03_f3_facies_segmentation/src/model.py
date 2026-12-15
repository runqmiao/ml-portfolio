"""
模型：两个版本，用于对比。

1. SmallUNet  —— 从零训练的轻量 U-Net（基线）
2. ResNetUNet —— ResNet18 编码器 + U-Net 解码器
   注意：ImageNet 预训练权重是 3 通道，地震图是单通道。
   直接把 conv1 改成 1 通道会丢掉预训练信息，这里把三通道权重沿输入通道求和，
   保留滤波器形状响应，相当于"灰度化的预训练卷积"。
"""
import torch
import torch.nn as nn
import torch.nn.functional as F


class DoubleConv(nn.Module):
    def __init__(self, cin, cout):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(cin, cout, 3, padding=1, bias=False),
            nn.BatchNorm2d(cout),
            nn.ReLU(inplace=True),
            nn.Conv2d(cout, cout, 3, padding=1, bias=False),
            nn.BatchNorm2d(cout),
            nn.ReLU(inplace=True),
        )

    def forward(self, x):
        return self.net(x)


class SmallUNet(nn.Module):
    def __init__(self, in_ch=1, n_class=10, base=32):
        super().__init__()
        b = base
        self.d1 = DoubleConv(in_ch, b)
        self.d2 = DoubleConv(b, b * 2)
        self.d3 = DoubleConv(b * 2, b * 4)
        self.d4 = DoubleConv(b * 4, b * 8)
        self.pool = nn.MaxPool2d(2)
        self.u3 = nn.ConvTranspose2d(b * 8, b * 4, 2, stride=2)
        self.c3 = DoubleConv(b * 8, b * 4)
        self.u2 = nn.ConvTranspose2d(b * 4, b * 2, 2, stride=2)
        self.c2 = DoubleConv(b * 4, b * 2)
        self.u1 = nn.ConvTranspose2d(b * 2, b, 2, stride=2)
        self.c1 = DoubleConv(b * 2, b)
        self.out = nn.Conv2d(b, n_class, 1)

    def forward(self, x):
        x1 = self.d1(x)
        x2 = self.d2(self.pool(x1))
        x3 = self.d3(self.pool(x2))
        x4 = self.d4(self.pool(x3))
        y = self.c3(torch.cat([self.u3(x4), x3], 1))
        y = self.c2(torch.cat([self.u2(y), x2], 1))
        y = self.c1(torch.cat([self.u1(y), x1], 1))
        return self.out(y)


class ResNetUNet(nn.Module):
    def __init__(self, n_class=10, pretrained=True, encoder="resnet18"):
        super().__init__()
        from torchvision import models

        w = models.ResNet18_Weights.IMAGENET1K_V1 if pretrained else None
        r = models.resnet18(weights=w)

        # 三通道 -> 单通道：沿输入通道求和再除以 3 保持激活量级
        conv1 = nn.Conv2d(1, 64, 7, stride=2, padding=3, bias=False)
        if pretrained:
            with torch.no_grad():
                conv1.weight.copy_(r.conv1.weight.sum(dim=1, keepdim=True) / 3.0)
        self.stem = nn.Sequential(conv1, r.bn1, r.relu)   # /2
        self.pool = r.maxpool                            # /4
        self.l1 = r.layer1                               # /4,  64
        self.l2 = r.layer2                               # /8,  128
        self.l3 = r.layer3                               # /16, 256
        self.l4 = r.layer4                               # /32, 512

        self.u4 = nn.ConvTranspose2d(512, 256, 2, stride=2)
        self.c4 = DoubleConv(256 + 256, 256)
        self.u3 = nn.ConvTranspose2d(256, 128, 2, stride=2)
        self.c3 = DoubleConv(128 + 128, 128)
        self.u2 = nn.ConvTranspose2d(128, 64, 2, stride=2)
        self.c2 = DoubleConv(64 + 64, 64)
        self.u1 = nn.ConvTranspose2d(64, 32, 2, stride=2)
        self.c1 = DoubleConv(64 + 32, 32)   # 64 = stem 的通道数
        self.u0 = nn.ConvTranspose2d(32, 16, 2, stride=2)
        self.c0 = DoubleConv(16, 16)
        self.out = nn.Conv2d(16, n_class, 1)

    def forward(self, x):
        s = self.stem(x)          # /2
        x1 = self.l1(self.pool(s))  # /4
        x2 = self.l2(x1)          # /8
        x3 = self.l3(x2)          # /16
        x4 = self.l4(x3)          # /32

        y = self.c4(torch.cat([self.u4(x4), x3], 1))   # /16
        y = self.c3(torch.cat([self.u3(y), x2], 1))    # /8
        y = self.c2(torch.cat([self.u2(y), x1], 1))    # /4
        y = self.c1(torch.cat([self.u1(y), s], 1))     # /2
        y = self.c0(self.u0(y))                        # /1
        return self.out(y)


class DiceLoss(nn.Module):
    """按类计算 soft Dice，对类别不平衡更稳。"""

    def __init__(self, eps=1.0):
        super().__init__()
        self.eps = eps

    def forward(self, logits, target, n_class=10):
        prob = F.softmax(logits, dim=1)
        oh = F.one_hot(target, n_class).permute(0, 3, 1, 2).float()
        dims = (0, 2, 3)
        inter = (prob * oh).sum(dims)
        union = prob.sum(dims) + oh.sum(dims)
        dice = (2 * inter + self.eps) / (union + self.eps)
        return 1 - dice.mean()


class ComboLoss(nn.Module):
    def __init__(self, w_ce=1.0, w_dice=1.0, class_weight=None):
        super().__init__()
        self.ce = nn.CrossEntropyLoss(weight=class_weight)
        self.dice = DiceLoss()
        self.w_ce = w_ce
        self.w_dice = w_dice

    def forward(self, logits, target):
        return self.w_ce * self.ce(logits, target) + self.w_dice * self.dice(logits, target)


if __name__ == "__main__":
    for m in [SmallUNet(), ResNetUNet(pretrained=False)]:
        x = torch.randn(2, 1, 224, 224)
        y = m(x)
        n = sum(p.numel() for p in m.parameters()) / 1e6
        print(f"{type(m).__name__:12s} in {tuple(x.shape)} -> out {tuple(y.shape)}  {n:.2f}M 参数")
