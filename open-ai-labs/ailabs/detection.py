"""B04 单图检测接口、阈值实验与逐类误差分析。

本模块不下载模型或图片。调用者可传入自己的检测器，演示使用固定的
模拟置信度和小幅随机移动的矩形。原题通过 Faster R-CNN 推理并筛选
输出。显式 NMS 和带标注的逐类匹配是独立的教学扩展。
"""

from __future__ import annotations

from collections.abc import Callable, Mapping
from contextlib import nullcontext
from dataclasses import dataclass
from time import perf_counter
from typing import Any, ContextManager

import numpy as np
from numpy.typing import ArrayLike, NDArray

_SCORE_EPS = 1e-6


def _threshold(value: float) -> float:
    value = float(value)
    if not 0.0 <= value <= 1.0:
        raise ValueError("阈值应为 0 到 1 之间的有限值")
    return value


def _boxes(values: ArrayLike) -> NDArray[np.float64]:
    boxes = np.array(values, dtype=np.float64, copy=True)
    if boxes.shape == (0,):
        return boxes.reshape(0, 4)
    if boxes.ndim != 2 or boxes.shape[1] != 4:
        raise ValueError("每个矩形需要四个数，数组形状应为 (N, 4)")
    if not np.isfinite(boxes).all() or np.any(boxes[:, 2:] <= boxes[:, :2]):
        raise ValueError("坐标必须有限且矩形的宽和高应大于零")
    return boxes


def _labels(values: ArrayLike, n: int) -> NDArray[np.int64]:
    labels = np.asarray(values)
    if labels.shape != (n,) or (n and labels.dtype.kind not in "iu"):
        raise ValueError("每个矩形必须对应一个整数标签")
    labels = labels.astype(np.int64)
    if np.any(labels < 0):
        raise ValueError("标签必须为非负的有符号 64 位整数")
    return labels


def xywh_to_xyxy(values: ArrayLike) -> NDArray[np.float64]:
    """把左上角坐标和宽高转成连续坐标下的两角坐标，不改动输入。"""
    boxes = np.array(values, dtype=np.float64, copy=True)
    if boxes.shape == (0,):
        return boxes.reshape(0, 4)
    if boxes.ndim != 2 or boxes.shape[1] != 4:
        raise ValueError("宽高格式输入应为 (N, 4)")
    boxes[:, 2:] += boxes[:, :2]
    return _boxes(boxes)


def pairwise_iou(a: ArrayLike, b: ArrayLike) -> NDArray[np.float64]:
    """返回 N×M 的交并比矩阵。只接触边界的两个矩形交集面积为零。"""
    left = _boxes(a)
    right = _boxes(b)
    start = np.maximum(left[:, None, :2], right[None, :, :2])
    stop = np.minimum(left[:, None, 2:], right[None, :, 2:])
    intersection = np.maximum(stop - start, 0).prod(axis=-1)
    area_a = (left[:, 2:] - left[:, :2]).prod(axis=1)
    area_b = (right[:, 2:] - right[:, :2]).prod(axis=1)
    union = area_a[:, None] + area_b[None, :] - intersection
    return intersection / union


def _as_cpu(value: Any) -> Any:
    if hasattr(value, "detach"):
        return value.detach().cpu().numpy()
    return value


@dataclass(frozen=True, eq=False)
class Detections:
    """一张图片的检测结果，坐标顺序为 x1、y1、x2、y2。"""

    boxes: ArrayLike
    labels: ArrayLike
    scores: ArrayLike

    def __post_init__(self) -> None:
        boxes = _boxes(self.boxes)
        labels = _labels(self.labels, len(boxes))
        scores = np.array(self.scores, dtype=np.float64, copy=True)
        if scores.shape != (len(boxes),):
            raise ValueError("每个框需要一个分数")
        if not np.all((scores >= 0) & (scores <= 1)):
            raise ValueError("置信度须为 0 到 1 之间的有限值")
        for key, array in (("boxes", boxes), ("labels", labels), ("scores", scores)):
            array.setflags(write=False)
            object.__setattr__(self, key, array)

    @classmethod
    def from_prediction(cls, prediction: Mapping[str, Any]) -> Detections:
        """接收模型输出字典，支持 NumPy 数组及可转到 CPU 的张量。"""
        return cls(*(_as_cpu(prediction[k]) for k in ("boxes", "labels", "scores")))

    def __len__(self) -> int:
        return len(self.scores)

    def take(self, indices: ArrayLike) -> Detections:
        """按相同的索引或布尔掩码同步选出框、标签和分数。"""
        return Detections(self.boxes[indices], self.labels[indices], self.scores[indices])

    def above(self, threshold: float) -> Detections:
        """保留原顺序，为 float32 的阈值边界留出 10⁻⁶ 容差。"""
        return self.take(self.scores + _SCORE_EPS >= _threshold(threshold))

    def records(self) -> list[dict]:
        """输出便于显示或写入 JSON 的逐框记录。"""
        return [
            {"label_id": int(label), "score": float(score), "box": tuple(box.tolist())}
            for box, label, score in zip(self.boxes, self.labels, self.scores)
        ]


def infer_one(
    model: Callable,
    image: Any,
    *,
    inference_context: Callable[[], ContextManager] = nullcontext,
    synchronize: Callable[[], None] | None = None,
) -> tuple[Detections, float]:
    """对一张预处理好的图像计时推理，返回检测结果和耗时秒数。

    模型应接收图像列表。使用 PyTorch 时先调用 model.eval() 并将图像
    移到同一设备，再传入 inference_context=torch.inference_mode。
    异步设备可传入同步函数。输入预处理及返回值转 CPU 不计入模型耗时。
    """
    with inference_context():
        if synchronize is not None:
            synchronize()
        start = perf_counter()
        output = model([image])
        if synchronize is not None:
            synchronize()
        duration = perf_counter() - start
    if len(output) != 1:
        raise ValueError("单张图像应只产生一组检测结果")
    return Detections.from_prediction(output[0]), duration


def classwise_nms(pred: Detections, iou_threshold: float = 0.5) -> Detections:
    """按类别做非极大值抑制。只移除 IoU 严格超过阈值的同类候选。

    同分时优先保留输入靠前的候选。模型已自行做 NMS 时通常无需再调用。
    """
    cutoff = _threshold(iou_threshold)
    order = np.argsort(-pred.scores, kind="stable")
    keep = []
    while order.size:
        best = order[0]
        keep.append(best)
        others = order[1:]
        same_class = pred.labels[others] == pred.labels[best]
        iou = pairwise_iou(pred.boxes[[best]], pred.boxes[others])[0]
        order = others[~(same_class & (iou > cutoff))]
    return pred.take(keep)


def _metrics(tp: int, fp: int, fn: int) -> dict:
    return {
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "precision": tp / (tp + fp) if tp + fp else 0.0,
        "recall": tp / (tp + fn) if tp + fn else 0.0,
    }


def evaluate(
    pred: Detections,
    truth_boxes: ArrayLike,
    truth_labels: ArrayLike,
    iou_threshold: float = 0.5,
) -> dict:
    """单图按类贪心匹配，统计误报和漏检，分母为零的比率约定为零。

    对每个预测，选择 IoU 最高且未占用的同类标注。优先处理高置信度框。
    返回固定阈值下的精确率和召回率，未对阈值积分，因此不能用作 mAP。
    """
    cutoff = _threshold(iou_threshold)
    if cutoff == 0:
        raise ValueError("匹配阈值应大于零，避免把完全分离的框配对")
    boxes = _boxes(truth_boxes)
    labels = _labels(truth_labels, len(boxes))
    matrix = pairwise_iou(pred.boxes, boxes)
    claimed = np.zeros(len(boxes), dtype=bool)
    order = np.argsort(-pred.scores, kind="stable")
    matches = []
    for i in order:
        choices = np.flatnonzero((labels == pred.labels[i]) & ~claimed)
        if not choices.size:
            continue
        j = choices[matrix[i, choices].argmax()]
        if matrix[i, j] >= cutoff:
            claimed[j] = True
            matches.append({"pred": int(i), "truth": int(j), "iou": float(matrix[i, j])})
    per_class = {}
    for label in np.union1d(labels, pred.labels):
        count = int(np.count_nonzero(labels == label))
        proposed = int(np.count_nonzero(pred.labels == label))
        tp = int(np.count_nonzero(claimed & (labels == label)))
        per_class[str(label)] = _metrics(tp, proposed - tp, count - tp)
    hits = len(matches)
    return {
        "overall": _metrics(hits, len(pred) - hits, len(boxes) - hits),
        "per_class": per_class,
        "matches": matches,
    }


def demo_b04(seed: int = 42) -> dict:
    """用六个模拟候选演示分数筛选、重复框抑制和低分目标漏检。"""
    rng = np.random.default_rng(seed)
    truth = xywh_to_xyxy([[5, 5, 30, 40], [8, 8, 26, 36], [65, 30, 26, 24]])
    labels = [1, 2, 1]
    candidates = truth[[0, 0, 1, 2]].copy()
    shifts = rng.integers(-2, 3, size=(4, 2))
    candidates += np.tile(shifts, (1, 2))
    clutter = xywh_to_xyxy([[50, 5, 19, 10], [12, 70, 10, 20]])
    raw = Detections(
        boxes=np.vstack((candidates, clutter)),
        labels=[1, 1, 2, 1, 2, 3],
        scores=np.array([0.94, 0.90, 0.70, 0.47, 0.56, 0.31], dtype=np.float32),
    )
    rows = {}
    for threshold in (0.3, 0.5, 0.7):
        selected = raw.above(threshold)
        kept = classwise_nms(selected)
        result = evaluate(kept, truth, labels)
        rows[str(threshold)] = {
            "after_filter": len(selected),
            "after_nms": len(kept),
            **result["overall"],
        }
    return {
        "source": "合成矩形与模拟置信度，未加载预训练模型",
        "truth_count": len(truth),
        "candidate_count": len(raw),
        "duplicate_iou": float(pairwise_iou(candidates[:1], candidates[1:2])[0, 0]),
        "thresholds": rows,
    }
