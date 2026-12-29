"""B13 多头自注意力的前向计算。"""

import math

import torch
from torch import nn
from torch.nn import functional as F


class MultiHeadAttention(nn.Module):
    """输入 [B, L, E]，返回同形输出和 [B, H, L, L] 的注意力权重。"""

    def __init__(self, embed_dim=128, num_heads=4):
        super().__init__()
        if num_heads < 1 or embed_dim < 1 or embed_dim % num_heads:
            raise ValueError("特征维数和头数应为正整数，且特征维数应能被头数整除")
        self.embed_dim, self.num_heads = embed_dim, num_heads
        self.head_dim = embed_dim // num_heads
        self.q_linear, self.k_linear, self.v_linear, self.out_linear = (
            nn.Linear(embed_dim, embed_dim) for _ in range(4)
        )

    def forward(self, x):
        """各头独立按键位置归一化，拼接上下文后映射回输入维度。"""
        batch_size = x.shape[0]
        Q, K, V = self.q_linear(x), self.k_linear(x), self.v_linear(x)

        shape = (batch_size, -1, self.num_heads, self.head_dim)
        Q = Q.view(shape).transpose(1, 2)
        K = K.view(shape).transpose(1, 2)
        V = V.view(shape).transpose(1, 2)

        scores = torch.matmul(Q, K.transpose(-2, -1)) / math.sqrt(self.head_dim)
        attention = F.softmax(scores, dim=-1)
        output = torch.matmul(attention, V)

        output = output.transpose(1, 2).contiguous().view(batch_size, -1, self.embed_dim)
        output = self.out_linear(output)
        return output, attention
