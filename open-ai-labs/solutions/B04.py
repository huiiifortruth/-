"""B04 已加载的检测模型推理、计时与结果整理。"""

import time

import torch


def synchronize_if_needed(device: torch.device) -> None:
    """确保计时区间包含 CUDA 设备上的实际计算。"""
    if device.type == "cuda":
        torch.cuda.synchronize(device=device)


def run_inference(model, image_tensor, device: torch.device):
    """接收已切换至 eval 的模型和预处理图像，返回 CPU 张量字典及推理秒数。"""
    image_tensor = image_tensor.to(device)
    with torch.inference_mode():
        synchronize_if_needed(device)
        start = time.perf_counter()
        prediction = model([image_tensor])[0]
        synchronize_if_needed(device)
        inference_time = time.perf_counter() - start

    cpu_tensors = {}
    for name, tensor in prediction.items():
        if torch.is_tensor(tensor):
            cpu_tensors[name] = tensor.detach().cpu()
    return cpu_tensors, inference_time


def filter_predictions(prediction, score_threshold=0.5):
    """筛选单图检测结果，保留候选原有的排列顺序。"""
    epsilon = 1e-6
    detections = []
    fields = ("boxes", "labels", "scores")
    for box, label, score in zip(*(prediction[key] for key in fields)):
        score_value = float(score.item())
        if score_value + epsilon < score_threshold:
            continue
        detections.append({
            "label_id": int(label.item()),
            "score": score_value,
            "box": tuple(float(coord) for coord in box.tolist()),
        })
    return detections
