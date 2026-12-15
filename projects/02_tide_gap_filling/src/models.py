# -*- coding: utf-8 -*-
"""
src.models —— 神经网络模型定义（可复用模块）

【为什么模型要单独抽一个文件】
  模型结构会被"训练脚本"和"推理脚本"同时使用。
  如果模型定义写在 step6_训练.py 里，那么以后写 step8_推理.py 时，
  你要么 import 一个名字叫 "step6_训练" 的脚本（很难看），
  要么复制一份结构（然后两边结构迟早不一致，加载权重直接报错）。
  正确做法：结构放 src/models.py，训练/推理/评估都来 import 它。

【本模块要掌握的知识点（重点看 潮位LSTM 的注释）】
  1. 输入为什么必须是三维 (batch, seq_len, features)
  2. LSTM 的三个门 + 一个候选状态，各自干什么
  3. 为什么记忆更新是"加法"而不是"乘法" —— 这才是 LSTM 解决梯度消失的关键
  4. 为什么回归任务的输出层【不加激活函数】
  5. 参数量怎么算，为什么它要和你的数据量匹配
"""

from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn as nn

__all__ = ["模型配置", "潮位LSTM", "统计参数量", "选择设备"]


def 选择设备(verbose: bool = True) -> torch.device:
    """
    自动挑一个能用且最快的设备。

    知识点：为什么必须显式选设备，不能默认 CPU？
      PyTorch 默认把所有张量放在 CPU 上。如果你把模型 .to("mps") 了，
      但数据还在 CPU，前向时会报错：
          RuntimeError: Expected all tensors to be on the same device
      这是新手最常见的报错之一。规则很简单：**模型和数据必须在同一个设备上**。

    MPS = Metal Performance Shaders，是苹果给 M 系列芯片的 GPU 接口。
    判断顺序：CUDA（N 卡） > MPS（Apple Silicon） > CPU。
    """
    if torch.cuda.is_available():
        dev = torch.device("cuda")
    elif torch.backends.mps.is_available():
        dev = torch.device("mps")
    else:
        dev = torch.device("cpu")
    if verbose:
        print(f"使用设备: {dev}"
              + ("  (Apple Silicon GPU 加速)" if dev.type == "mps" else ""))
    return dev


@dataclass
class 模型配置:
    """模型超参。用 dataclass 而不是一堆散落变量，好处是配置能整体传递、能存盘。"""

    输入特征: int = 1         # 单变量水位 → 1；后面加多站协变量时改成 5
    隐藏维度: int = 64        # 每层 LSTM 的隐藏单元数
    层数: int = 2
    dropout: float = 0.1      # 层间 dropout，防止过拟合
    输出维度: int = 1         # 预测 1 步水位


class 潮位LSTM(nn.Module):
    """
    LSTM 回归器：吃 L 步历史，吐 1 步未来。

    ┌─────────────────────────────────────────────────────────┐
    │ 输入形状 (batch, seq_len, features)  ← 为什么是三维？    │
    ├─────────────────────────────────────────────────────────┤
    │ 第一维 batch   : 一次喂几个样本（比如 32 个窗口）        │
    │ 第二维 seq_len : 每个样本有多长（本例 336 小时）         │
    │ 第三维 features: 每个时刻有几个变量（本例只有水位，=1）  │
    │                                                         │
    │ Step 4 造出来的是 (n, 336) 二维 —— 少的就是 features 那  │
    │ 一维。它可以理解成 (n, 336, 1) 压扁了。真正的三维是因为 │
    │ 以后会有多个变量（多站水位、气压、风速…），那时候        │
    │ features 就不是 1 了。                                   │
    └─────────────────────────────────────────────────────────┘

    ┌─────────────────────────────────────────────────────────┐
    │ LSTM 内部：三个门 + 一个候选状态                          │
    ├─────────────────────────────────────────────────────────┤
    │ 记号：x_t 是 t 时刻输入，h_{t-1} 是上一时刻的"输出/短时  │
    │ 记忆"，C_{t-1} 是上一时刻的"细胞状态/长时记忆"。          │
    │                                                         │
    │ ① 忘记门  f_t = σ(W_f·[h_{t-1}, x_t] + b_f)             │
    │    值域 (0,1)。乘到 C_{t-1} 上：                        │
    │      f=1 → 全部保留      f=0 → 全部忘掉                  │
    │    物理直觉：现在遇到一个"平静期"，上一段风暴的记忆        │
    │    该不该继续带着？门来决定。                             │
    │                                                         │
    │ ② 输入门  i_t = σ(W_i·[h_{t-1}, x_t] + b_i)             │
    │    候选    Ĉ_t = tanh(W_C·[h_{t-1}, x_t] + b_C)          │
    │    i_t 决定"新信息写进去多少"，Ĉ_t 是"可以写的内容"。      │
    │    为什么候选用 tanh 而不是 σ？因为 tanh 值域 (-1,1)，     │
    │    能表达"水位比平均高"或"低"，而 σ 只有正数，只能加不能减。│
    │                                                         │
    │ ③ 细胞状态更新                                          │
    │      C_t = f_t ⊙ C_{t-1}  +  i_t ⊙ Ĉ_t                  │
    │    ★ 这一行是 LSTM 的灵魂：它是【加法】。                 │
    │      普通 RNN 是 h_t = tanh(W·[h,x])，每步都要过一遍      │
    │      非线性挤压，梯度连乘 300 次后趋向 0（梯度消失）。     │
    │      而 LSTM 的 C 走的是"加法通道"，梯度可以沿着这条通道   │
    │      近乎原样地传回去，所以能记住几百步之前的信息。        │
    │      你要补 91 天（2184 小时）的缺口，靠的就是这个机制。   │
    │                                                         │
    │ ④ 输出门  o_t = σ(W_o·[h_{t-1}, x_t] + b_o)             │
    │      h_t = o_t ⊙ tanh(C_t)                              │
    │    决定"此刻要把长时记忆里的多少暴露成输出"。              │
    └─────────────────────────────────────────────────────────┘
    """

    def __init__(self, 配置: 模型配置 = 模型配置()):
        super().__init__()
        self.配置 = 配置

        # batch_first=True 表示输入的第一维是 batch。
        # 坑：PyTorch LSTM 默认 batch_first=False，即期望 (seq_len, batch, features)。
        # 如果你不设这个参数，输入 (32, 336, 1) 会被它理解成"序列长 32、batch 336"，
        # 不报错，但结果全错 —— 这类静默错误最难查，务必记住。
        self.lstm = nn.LSTM(
            input_size=配置.输入特征,
            hidden_size=配置.隐藏维度,
            num_layers=配置.层数,
            batch_first=True,
            dropout=配置.dropout if 配置.层数 > 1 else 0.0,
        )

        # 回归头。注意：这里【没有激活函数】。
        # 知识点：输出层要不要激活，只看你的目标是什么：
        #   回归（水位是任意实数，可正可负）→ 不加，即线性输出
        #   二分类（是/否）              → Sigmoid
        #   多分类                      → Softmax
        # 如果给回归加了 Sigmoid，输出被硬压到 (0,1)，
        # 而此时你的目标经过标准化后可能是 -2.5 —— 模型再怎么练也拟合不到，
        # 表现为 loss 卡在一个下不去的平台上。这是很隐蔽的 bug。
        self.头 = nn.Linear(配置.隐藏维度, 配置.输出维度)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        x: (batch, seq_len, features)  →  返回 (batch, 输出维度)
        """
        # LSTM 返回两个东西：output 和 (h_n, c_n)
        #   output: (batch, seq_len, hidden) —— 每一时刻的 h_t 全都留着
        #   h_n:    (层数, batch, hidden)    —— 每层最后一个时刻的 h
        #   c_n:    (层数, batch, hidden)    —— 每层最后一个时刻的 C
        output, (h_n, _) = self.lstm(x)

        # 取哪个当下游输入？两种写法等价（无 dropout 时）：
        #   output[:, -1, :]  取"最后一层最后一个时刻"
        #   h_n[-1]           取"最后一层最后一个时刻"
        # 我选 output[:, -1, :]，因为它语义最直白：序列走到最后那一步的输出。
        # 注意 h_n[0] 是【第一层】的最后状态，不是最后一层 —— 这里很容易写错。
        最后 = output[:, -1, :]
        return self.头(最后)


def 统计参数量(model: nn.Module) -> int:
    """
    统计可训练参数总数。

    知识点：参数量怎么估？
      LSTM 每层参数 = 4 × [(input + hidden) × hidden + hidden]
        那个 4 是因为有 4 组权重（忘记门、输入门、候选、输出门），
        每组都是 (input+hidden) × hidden 的权重矩阵 + 长度为 hidden 的偏置。
      Linear 层 = input × output + output

    为什么关心这个数？
      参数量要和样本量匹配。你有 34,728 个训练样本、约 5 万参数，
      比例大致 0.7 样本/参数，属于"偏大但可控"。
      如果参数量达到千万级而样本只有几万，模型会把训练集背下来，
      验证集一塌糊涂 —— 这就是过拟合的算术根源。
    """
    return sum(p.numel() for p in model.parameters() if p.requires_grad)
