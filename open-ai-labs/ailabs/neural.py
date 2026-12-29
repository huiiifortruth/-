"""B01、B02、B05、B13 的 NumPy 教学实现。

使用双精度便于比对解析解与数值解。全连接层权重形状为 (输出维数, 输入维数)。
示例只做前向计算或梯度检查，数据由本地生成，不需下载训练集或导入模型文件。
"""

from __future__ import annotations

from dataclasses import dataclass
from math import sqrt
from typing import Sequence

import numpy as np


def _array(value, name: str, ndim: int | None = None) -> np.ndarray:
    result = np.asarray(value, dtype=np.float64)
    if ndim is not None and result.ndim != ndim:
        raise ValueError(f"{name} 应为 {ndim} 维数组，收到形状 {result.shape}")
    if not result.size or not np.isfinite(result).all():
        raise ValueError(f"{name} 需要非空、有限的数值")
    return result


@dataclass(frozen=True)
class Linear:
    """计算 x @ weight.T + bias，前面的批次和时间维度保持不变。"""

    weight: np.ndarray
    bias: np.ndarray

    def __post_init__(self):
        weight = _array(self.weight, "weight", 2)
        bias = _array(self.bias, "bias", 1)
        if weight.shape[0] != bias.size:
            raise ValueError("每个输出特征应有一个偏置")
        object.__setattr__(self, "weight", weight)
        object.__setattr__(self, "bias", bias)

    @classmethod
    def random(cls, n_in: int, n_out: int, rng: np.random.Generator) -> Linear:
        """生成便于复现的演示权重。"""
        if min(n_in, n_out) < 1:
            raise ValueError("输入和输出维数必须为正")
        weight = rng.normal(0, sqrt(2 / (n_in + n_out)), size=(n_out, n_in))
        return cls(weight, np.zeros(n_out))

    def __call__(self, x: np.ndarray) -> np.ndarray:
        x = _array(x, "x")
        if not x.ndim or x.shape[-1] != self.weight.shape[1]:
            raise ValueError("输入的最后一维与线性层不相容")
        return x @ self.weight.T + self.bias


def _forward_trace(x: np.ndarray, layers: Sequence[Linear]):
    if not layers:
        raise ValueError("至少需要一层线性映射")
    hidden = _array(x, "x", 2)
    masks = []
    for layer in layers[:-1]:
        preactivation = layer(hidden)
        masks.append(preactivation > 0)
        hidden = np.maximum(preactivation, 0)
    return layers[-1](hidden), masks


def feed_forward(x: np.ndarray, layers: Sequence[Linear]) -> np.ndarray:
    """B01 逐层使用线性变换和 ReLU，最后一层直接输出未经归一化的类别分数。"""
    logits, _ = _forward_trace(x, layers)
    return logits


def classification_gradient(
    x: np.ndarray, labels: np.ndarray, layers: Sequence[Linear]
) -> tuple[float, np.ndarray]:
    """返回平均交叉熵和它对输入 x 的梯度，类别从 0 开始编号。"""
    logits, masks = _forward_trace(x, layers)
    batch_size, classes = logits.shape
    labels = np.asarray(labels)
    if labels.shape != (batch_size,) or labels.dtype.kind not in "iu":
        raise ValueError("每行输入需要一个整数类别标签")
    if np.any((labels < 0) | (labels >= classes)):
        raise ValueError("标签超出可用类别范围")

    shifted = logits - logits.max(axis=1, keepdims=True)
    log_probs = shifted - np.log(np.exp(shifted).sum(axis=1, keepdims=True))
    rows = np.arange(batch_size)
    loss = -log_probs[rows, labels].mean()
    grad = np.exp(log_probs)
    grad[rows, labels] -= 1
    grad /= batch_size

    for index in reversed(range(len(layers))):
        grad = grad @ layers[index].weight
        if index:
            grad *= masks[index - 1]
    return float(loss), grad


def demo_b01(seed: int = 42) -> dict:
    """用中心差分复核三层分类器的输入梯度。"""
    rng = np.random.default_rng(seed)
    dimensions = [4, 16, 8, 3]
    layers = [Linear.random(a, b, rng) for a, b in zip(dimensions, dimensions[1:])]
    x = rng.normal(size=(6, dimensions[0]))
    labels = np.arange(len(x)) % dimensions[-1]
    loss, analytic = classification_gradient(x, labels, layers)
    numerical = np.empty_like(x)
    step = 1e-5
    for index in np.ndindex(x.shape):
        delta = np.zeros_like(x)
        delta[index] = step
        left, _ = classification_gradient(x - delta, labels, layers)
        right, _ = classification_gradient(x + delta, labels, layers)
        numerical[index] = (right - left) / (2 * step)
    return {
        "dimensions": dimensions,
        "parameters": sum(layer.weight.size + layer.bias.size for layer in layers),
        "synthetic_samples": len(x),
        "cross_entropy": loss,
        "max_input_gradient_error": float(np.max(np.abs(analytic - numerical))),
    }


def activation(
    name: str, x: np.ndarray, alpha: float = 0.01
) -> tuple[np.ndarray, np.ndarray]:
    """B02 返回激活值及逐元素导数。两个分段函数在零点取左导数。"""
    x = _array(x, "x")
    if name == "sigmoid":
        # 只计算非正指数。负输入使用等价分式，避免先计算一个巨大的指数。
        e = np.exp(-np.abs(x))
        y = np.where(x >= 0, 1.0, e) / (1 + e)
        return y, e / (1 + e) ** 2
    if name == "tanh":
        # 饱和区中可直接使用双精度下的极限值，避免 2*x 产生溢出。
        radius = np.minimum(np.abs(x), 400.0)
        delta = np.expm1(-2 * radius)
        y = np.copysign(-delta / (2 + delta), x)
        return y, 4 * np.exp(-2 * radius) / (2 + delta) ** 2
    if name in ("relu", "leaky_relu"):
        slope = 0.0 if name == "relu" else float(alpha)
        if not np.isfinite(slope):
            raise ValueError("负半轴斜率必须有限")
        grad = np.where(x > 0, 1.0, slope)
        return x * grad, grad
    raise ValueError(f"未知激活函数 {name}")


def demo_b02(seed: int = 42) -> dict:
    """在固定网格上用有限差分对照导数，单列分段函数在零点的约定。"""
    grid = np.linspace(-5, 5, 1001)
    step = 1e-5
    records = {}
    for name in ("sigmoid", "tanh", "relu", "leaky_relu"):
        y, analytic = activation(name, grid)
        low, _ = activation(name, grid - step)
        high, _ = activation(name, grid + step)
        numerical = (high - low) / (2 * step)
        mask = np.ones(grid.shape, dtype=bool)
        if name in ("relu", "leaky_relu"):
            mask = np.abs(grid) > step
        records[name] = {
            "checked_points": int(mask.sum()),
            "max_gradient_error": float(np.abs(analytic[mask] - numerical[mask]).max()),
            "gradient_at_zero": float(analytic[500]),
            "sample_values": y[[0, 400, 500, 600, 1000]].tolist(),
        }
    return {"sample_x": [-5, -1, 0, 1, 5], "activations": records}


def run_rnn(
    x: np.ndarray,
    input_map: Linear,
    recurrent_map: Linear,
    readout: Linear,
    initial: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """B05 用末状态分类，另返回每一步的隐状态以便展示和分段计算。

    x 的三个维度依次为批大小、时间步数和输入特征数。
    两个线性映射允许分别携带输入偏置和循环偏置。
    """
    x = _array(x, "x", 3)
    batch, steps, _ = x.shape
    width = input_map.weight.shape[0]
    if recurrent_map.weight.shape != (width, width):
        raise ValueError("循环映射必须保持隐状态的维数")
    if initial is None:
        h = np.zeros((batch, width))
    else:
        h = _array(initial, "initial", 2)
        if h.shape != (batch, width):
            raise ValueError("初始状态与当前批大小或隐层宽度不匹配")
    features = input_map(x)
    states = np.empty((batch, steps, width))
    for t in range(steps):
        h = np.tanh(features[:, t] + recurrent_map(h))
        states[:, t] = h
    return readout(h), states


def pattern_rnn() -> tuple[Linear, Linear, Linear]:
    """构造可解释的相邻 7、5 检测器，用来跟踪 tanh 循环状态。

    输入限定为 0 到 9 的整数。前两个单元的差分表示当前数字是否为 7，
    中间两个单元依赖上一步的差分，检测紧随其后的 5。第五个单元记住
    之前是否命中。其余单元置零，保留 64 维接口。此例使用手工设定的权重。
    """
    width = 64
    gain = 8.0
    w_in = np.zeros((width, 1))
    b_in = np.zeros(width)
    w_rec = np.zeros((width, width))
    w_in[:4, 0] = gain
    # 上一步为 7 时给第三、四单元加约 10，阈值就变成 4.5、5.5。
    b_in[:5] = -gain * np.array([6.5, 7.5, 14.5, 15.5, 0.5])
    w_rec[2:4, :2] = gain * np.array([5.0, -5.0])
    w_rec[4, 2:5] = gain * np.array([1.0, -1.0, 1.0])
    # 末位刚出现 5 时记忆单元还没有更新，因此同时读取当步的检测结果。
    w_out = np.zeros((2, width))
    w_out[1, 2:5] = [1, -1, 1]
    w_out[0] = -w_out[1]
    return Linear(w_in, b_in), Linear(w_rec, np.zeros(width)), Linear(w_out, [0.5, -0.5])


def demo_b05(seed: int = 42) -> dict:
    """比较循环网络和相邻数字直接匹配的结果，核验分段输入的一致性。"""
    rng = np.random.default_rng(seed)
    digits = rng.integers(0, 10, size=(128, 20))
    # 让一半样本必然命中，并用逐对查找为所有序列生成真实标签。
    start = rng.integers(0, 19, size=64)
    digits[np.arange(64), start] = 7
    digits[np.arange(64), start + 1] = 5
    truth = ((digits[:, :-1] == 7) & (digits[:, 1:] == 5)).any(axis=1)
    model = pattern_rnn()
    x = digits[:, :, None]
    logits, states = run_rnn(x, *model)
    _, first = run_rnn(x[:, :10], *model)
    again, _ = run_rnn(x[:, 10:], *model, initial=first[:, -1])
    return {
        "weights": "handcrafted",
        "synthetic_samples": len(digits),
        "positive_samples": int(truth.sum()),
        "matches_reference": int((logits.argmax(axis=1) == truth).sum()),
        "hidden_size": states.shape[2],
        "max_chunk_logit_error": float(np.abs(logits - again).max()),
    }


def masked_softmax(scores: np.ndarray, allowed: np.ndarray | None = None) -> np.ndarray:
    """沿末维归一化。布尔掩码中 True 表示可见，每行至少保留一个位置。"""
    scores = _array(scores, "scores")
    if not scores.ndim:
        raise ValueError("分数应至少有一个维度")
    if allowed is not None:
        allowed = np.asarray(allowed)
        if allowed.dtype.kind != "b":
            raise TypeError("可见性掩码应为布尔数组")
        allowed = np.broadcast_to(allowed, scores.shape)
        if not allowed.any(axis=-1).all():
            raise ValueError("存在没有可见键的查询")
        scores = np.where(allowed, scores, -np.inf)
    exps = np.exp(scores - scores.max(axis=-1, keepdims=True))
    return exps / exps.sum(axis=-1, keepdims=True)


def multi_head_attention(
    x: np.ndarray,
    query: Linear,
    key: Linear,
    value: Linear,
    output: Linear,
    num_heads: int = 4,
    allowed: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """B13 返回输出和逐头自注意力，权重形状为 (批大小, 头数, 查询数, 键数)。

    可提供形如 (步数, 步数) 的共享可见性掩码，或明确指定批次与头维度。
    例如逐样本屏蔽填充符时，可使用形如 (批大小, 1, 1, 步数) 的布尔数组。
    """
    x = _array(x, "x", 3)
    batch, steps, width = x.shape
    if not isinstance(num_heads, (int, np.integer)) or num_heads < 1 or width % num_heads:
        raise ValueError("头数必须是嵌入维度的正整数因数")
    head_width = width // num_heads
    if any(layer.weight.shape != (width, width) for layer in (query, key, value, output)):
        raise ValueError("自注意力中的四个线性映射都要保持嵌入维度")
    if allowed is not None and np.ndim(allowed) not in (2, 4):
        raise ValueError("请给出二维共享掩码或四维分批掩码")

    def split(projection):
        return projection(x).reshape(batch, steps, num_heads, head_width).swapaxes(1, 2)

    q, k, v = split(query), split(key), split(value)
    scores = (q @ k.swapaxes(-1, -2)) / sqrt(head_width)
    attention = masked_softmax(scores, allowed)
    context = (attention @ v).swapaxes(1, 2).reshape(batch, steps, width)
    return output(context), attention


def demo_b13(seed: int = 42) -> dict:
    """核验行和与不可见权重，再改动未来输入，检查前缀输出是否不变。"""
    rng = np.random.default_rng(seed)
    steps, width, heads = 10, 128, 4
    x = rng.normal(size=(2, steps, width))
    maps = [Linear.random(width, width, rng) for _ in range(4)]
    _, weights = multi_head_attention(x, *maps, heads)
    allowed = np.tri(steps, dtype=bool)
    result, causal = multi_head_attention(x, *maps, heads, allowed)
    altered = x.copy()
    altered[:, 5:] *= -1
    other, _ = multi_head_attention(altered, *maps, heads, allowed)
    return {
        "attention_shape": list(weights.shape),
        "max_row_sum_error": float(np.abs(weights.sum(axis=-1) - 1).max()),
        "max_future_weight": float(np.abs(causal[:, :, ~allowed]).max()),
        "max_prefix_change": float(np.abs(result[:, :5] - other[:, :5]).max()),
    }
