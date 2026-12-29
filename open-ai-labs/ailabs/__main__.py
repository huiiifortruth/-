"""运行 python -m ailabs 选择实验，或加 all --json 一次导出全部指标。"""

from __future__ import annotations

import argparse
import json

from . import LABS, run_all, run_lab


def _menu() -> str | None:
    print("人工智能基础实验")
    for code, name in LABS.items():
        print(f"  {code}  {name}")
    while True:
        try:
            key = input("输入题号、all（全部）或 q（退出）> ").strip().upper()
        except EOFError:
            return None
        if key == "Q":
            return None
        if key in LABS or key == "ALL":
            return key
        print("未找到该实验，请输入列表中的题号，例如 B04。")


def _summary(code: str, result: dict) -> list[str]:
    """提取可读摘要。完整逐项数据保留在 JSON 输出中。"""
    r = result
    if code == "B01":
        shape = " → ".join(map(str, r["dimensions"]))
        return [
            f"网络结构 {shape}，共 {r['parameters']} 个参数。",
            f"{r['synthetic_samples']} 个合成样本的平均交叉熵为 {r['cross_entropy']:.6f}。",
            f"解析梯度与中心差分的最大绝对误差为 {r['max_input_gradient_error']:.3g}。",
        ]
    if code == "B02":
        lines = ["在 [-5, 5] 上用中心差分检验导数。分段函数的零点单独按左导数处理。"]
        for name, item in r["activations"].items():
            lines.append(
                f"{name} 检查 {item['checked_points']} 点，"
                f"最大误差 {item['max_gradient_error']:.3g}，"
                f"零点梯度 {item['gradient_at_zero']:g}。"
            )
        return lines
    if code == "B04":
        lines = [
            f"{r['source']}。",
            f"{r['candidate_count']} 个候选框，{r['truth_count']} 个目标，"
            f"重复框交并比为 {r['duplicate_iou']:.3f}。",
        ]
        for threshold, row in r["thresholds"].items():
            lines.append(
                f"阈值 {threshold}  筛选后 {row['after_filter']} 框，去重后 {row['after_nms']} 框，"
                f"误报 {row['fp']}，漏检 {row['fn']}，"
                f"精确率 {row['precision']:.1%}，召回率 {row['recall']:.1%}。"
            )
        return lines
    if code == "B05":
        return [
            f"手工设定 {r['hidden_size']} 维循环网络权重，识别相邻的 7 和 5。",
            f"{r['synthetic_samples']} 条合成序列中有 {r['positive_samples']} 条含该模式，"
            f"{r['matches_reference']} 条判定与直接查找一致。",
            f"分段传递隐状态后，末步输出与整段计算的最大差值为 {r['max_chunk_logit_error']:.3g}。",
        ]
    if code == "B09":
        state = "到达终点" if r["solved"] else "陷入循环"
        route = "达到最短距离" if r["optimal"] else "未达到最短距离"
        return [
            f"自编迷宫共运行 {r['episodes']} 回合，最后 20 回合成功 {r['successes_last_20']} 次。",
            f"贪心策略走了 {r['greedy_steps']} 步后{state}。"
            f"广度优先搜索的最短距离为 {r['shortest_steps']} 步，策略{route}。",
        ]
    if code == "B10":
        return [
            f"小角度近似环境共交互 {r['interactions']} 步，更新 {r['updates']} 次，"
            f"初始化后同步目标网络 {r['target_syncs_after_init']} 次。",
            f"在相同的 {len(r['before_steps'])} 个初始状态上，单次上限 {r['horizon']} 步，"
            f"平均维持步数由 {r['mean_steps_before']:.2f} 变为 {r['mean_steps_after']:.2f}。",
        ]
    if code == "B13":
        return [
            f"注意力权重形状为 {r['attention_shape']}，行和与 1 的最大偏差为 {r['max_row_sum_error']:.3g}。",
            f"因果掩码下未来位置的最大权重为 {r['max_future_weight']:.3g}。"
            f"改变后五步输入后，前五步输出的最大变化为 {r['max_prefix_change']:.3g}。",
        ]
    raise ValueError(f"缺少 {code} 的输出格式")


def main(argv: list[str] | None = None) -> int:
    """有题号时直接运行。仅给出 --json 时输出全部实验，方便脚本调用。"""
    parser = argparse.ArgumentParser(prog="python -m ailabs", description="离线运行人工智能基础实验")
    parser.add_argument("code", nargs="?", type=str.upper, choices=[*LABS, "ALL"], help="实验题号或 all")
    parser.add_argument("--seed", type=int, default=42, help="非负随机种子，默认 42")
    parser.add_argument("--json", action="store_true", help="输出以题号为键的 JSON 对象")
    args = parser.parse_args(argv)
    if args.seed < 0:
        parser.error("随机种子应为非负整数")
    code = args.code or ("ALL" if args.json else _menu())
    if code is None:
        return 0
    reports = run_all(args.seed) if code == "ALL" else {code: run_lab(code, args.seed)}
    if args.json:
        print(json.dumps(reports, indent=2, ensure_ascii=False, allow_nan=False))
    else:
        print(f"离线教学演示（随机种子 {args.seed}）。以下为本地指标，平台评测成绩另计。")
        for key, result in reports.items():
            print(f"\n{key}  {LABS[key]}")
            for line in _summary(key, result):
                print(f"  {line}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
