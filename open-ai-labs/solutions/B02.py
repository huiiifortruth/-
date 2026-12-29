"""B02 用基本张量运算实现四种可微或分段可微的激活函数。"""

import torch


def sigmoid(x: torch.Tensor) -> torch.Tensor:
    """给负数使用等价变形，使指数运算保持稳定。"""
    # 将指数参数限制在非正区间，避免大幅度负输入导致溢出。
    positive = x >= 0
    z = torch.exp(torch.where(positive, -x, x))
    return torch.where(positive, 1 / (1 + z), z / (1 + z))


def tanh(x: torch.Tensor) -> torch.Tensor:
    """用 expm1 处理接近零的输入。"""
    # 分子分母同除以较大的指数项，expm1 保留零点附近的精度。
    positive = x >= 0
    delta = torch.expm1(2 * torch.where(positive, -x, x))
    return torch.where(positive, -delta, delta) / (2 + delta)


def relu(x: torch.Tensor) -> torch.Tensor:
    """非正输入走常数分支，零点导数按零处理。"""
    return torch.where(x > 0, x, torch.zeros_like(x))


def leaky_relu(x: torch.Tensor, alpha: float = 0.01) -> torch.Tensor:
    """零点与负半轴采用相同的局部斜率。"""
    return torch.where(x > 0, x, alpha * x)
