"""人工智能基础实验。调用 run_lab("B04", seed=42) 可得到单项实验结果。"""

from __future__ import annotations

from .control import demo_b09, demo_b10
from .detection import demo_b04
from .neural import demo_b01, demo_b02, demo_b05, demo_b13

__all__ = ["LABS", "run_lab", "run_all"]

LABS = {
    "B01": "前馈神经网络与梯度检查",
    "B02": "激活函数与导数",
    "B04": "目标检测与置信度筛选",
    "B05": "循环神经网络与序列识别",
    "B09": "Q-Learning 迷宫路径",
    "B10": "DQN 小车平衡控制",
    "B13": "多头自注意力与因果掩码",
}

_RUNNERS = {
    "B01": demo_b01,
    "B02": demo_b02,
    "B04": demo_b04,
    "B05": demo_b05,
    "B09": demo_b09,
    "B10": demo_b10,
    "B13": demo_b13,
}


def run_lab(code: str, seed: int = 42) -> dict:
    """按题号运行一个离线演示，返回对应算法的原始指标字典。"""
    key = code.strip().upper()
    if key not in _RUNNERS:
        raise ValueError(f"不支持的实验 {code}，可选题号为 {', '.join(LABS)}")
    if not isinstance(seed, int) or seed < 0:
        raise ValueError("随机种子应为非负整数")
    return _RUNNERS[key](seed=seed)


def run_all(seed: int = 42) -> dict[str, dict]:
    """使用同一随机种子分别运行各实验，以题号为键返回结果。"""
    return {code: run_lab(code, seed) for code in LABS}
