"""调用 ailabs 的公开接口做阈值选择和迷宫路径复核。

从仓库根目录运行 python -m examples.lab_check。只依赖 Python 标准库和 ailabs。
"""

from ailabs import run_lab


def choose_threshold(rows: dict, false_alarm: int, missed: int) -> tuple[str, int]:
    """按误报和漏检的单位代价选择候选阈值，同分优先较低的阈值。"""
    if false_alarm < 0 or missed < 0 or not rows:
        raise ValueError("请提供候选结果，并给出非负代价")
    costs = {
        key: row["fp"] * false_alarm + row["fn"] * missed
        for key, row in rows.items()
    }
    best = min(costs, key=lambda key: (costs[key], float(key)))
    return best, costs[best]


def verify_route(report: dict) -> int:
    """只读地图和行列坐标，复查每次移动，返回较最短路径多走的步数。"""
    grid, path = report["map"], report["path_rc"]
    previous = None
    for row, col in path:
        if not (0 <= row < len(grid) and 0 <= col < len(grid[row])):
            raise ValueError("路径越界")
        if grid[row][col] == "#":
            raise ValueError("路径穿墙")
        if previous is None:
            if grid[row][col] != "S":
                raise ValueError("起点错误")
        else:
            r, c = previous
            if abs(r - row) + abs(c - col) != 1:
                raise ValueError("路径中相邻两步不连续")
        previous = (row, col)
    if previous is None or grid[previous[0]][previous[1]] != "G":
        raise ValueError("路径没有到达终点")
    steps = len(path) - 1
    if steps != report["greedy_steps"] or steps < report["shortest_steps"]:
        raise ValueError("路径步数与报告中的距离不一致")
    return steps - report["shortest_steps"]


def main() -> None:
    """展示不同检测代价下的选择，并检查固定随机种子的迷宫结果。"""
    detection = run_lab("B04", seed=42)
    rows = detection["thresholds"]
    for fp_cost, fn_cost in ((1, 5), (5, 1)):
        key, cost = choose_threshold(rows, fp_cost, fn_cost)
        print(
            f"B04 每次误报计 {fp_cost}，每次漏检计 {fn_cost}，"
            f"在模拟样本的三个候选阈值中选 {key}，总代价为 {cost}。"
        )
    maze = run_lab("B09", seed=42)
    excess = verify_route(maze)
    print(
        f"B09 路径逐步检查通过，共 {maze['greedy_steps']} 步，"
        f"最短距离为 {maze['shortest_steps']} 步，多走 {excess} 步。"
    )


if __name__ == "__main__":
    main()
