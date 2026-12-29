"""B09 和 B10 的离线教学实验。

迷宫使用自编地图。小车使用无量纲的小角度近似、稠密奖励和有限步数。
二者均独立于课程平台。演示返回的步数和误差不能折算为平台得分。
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass

import numpy as np


# 动作编号按上、右、下、左排列。坐标原点在左上角。
DIRECTIONS = ((-1, 0), (0, 1), (1, 0), (0, -1))
SMALL_MAP = (
    "S.#....",
    "..#.#.#",
    "#...#..",
    "..###.#",
    ".#....G",
)


@dataclass(frozen=True)
class Grid:
    """用字符串行定义矩形地图。S、G、#、. 分别表示起点、终点、墙和通道。"""

    rows: tuple[str, ...] = SMALL_MAP

    def __post_init__(self) -> None:
        if not self.rows or any(len(row) != len(self.rows[0]) for row in self.rows):
            raise ValueError("请提供非空矩形地图")
        symbols = "".join(self.rows)
        if set(symbols) - set("SG.#") or symbols.count("S") != 1 or symbols.count("G") != 1:
            raise ValueError("地图须含唯一起终点，且只可出现 S、G、.、#")

    @property
    def start(self) -> int:
        """返回行优先编码的起点编号。"""
        return "".join(self.rows).index("S")

    @property
    def size(self) -> int:
        """返回 Q 表所需的状态数，含不可到达的墙格。"""
        return len(self.rows) * len(self.rows[0])

    def position(self, state: int) -> tuple[int, int]:
        """从行优先编号还原行列坐标。"""
        if not 0 <= state < self.size:
            raise ValueError("状态不在地图内")
        return divmod(state, len(self.rows[0]))

    def transition(self, state: int, action: int) -> tuple[int, float, bool]:
        """确定性地返回下一状态、即时奖励和是否到达终点，不修改地图。"""
        if not 0 <= action < len(DIRECTIONS):
            raise ValueError("动作编号须在 0 到 3 之间")
        r, c = self.position(state)
        if self.rows[r][c] in "#G":
            raise ValueError("不能从墙或终点出发")
        dr, dc = DIRECTIONS[action]
        y, x = r + dr, c + dc
        if not (0 <= y < len(self.rows) and 0 <= x < len(self.rows[0])):
            return state, -5.0, False
        if self.rows[y][x] == "#":
            return state, -5.0, False
        done = self.rows[y][x] == "G"
        return y * len(self.rows[0]) + x, 100.0 if done else -1.0, done

    def shortest_distance(self) -> int | None:
        """只在评估时广度优先搜索，给出最少步数；不可达时返回 None。"""
        frontier = deque([(self.start, 0)])
        visited = {self.start}
        while frontier:
            state, depth = frontier.popleft()
            for action in range(len(DIRECTIONS)):
                nxt, _, done = self.transition(state, action)
                if done:
                    return depth + 1
                if nxt not in visited:
                    visited.add(nxt)
                    frontier.append((nxt, depth + 1))
        return None


def choose(values: np.ndarray, epsilon: float, rng: np.random.Generator) -> int:
    """按 ε 概率从全部动作均匀采样，其余情况下随机打破最优值平局。"""
    if values.ndim != 1 or not values.size or not np.isfinite(values).all():
        raise ValueError("动作价值须为非空、有限的一维数组")
    if not 0 <= epsilon <= 1:
        raise ValueError("探索概率须在 [0, 1] 内")
    if rng.random() < epsilon:
        return int(rng.integers(values.size))
    tied = np.flatnonzero(values == values.max())
    return int(tied[rng.integers(len(tied))])


def update_cell(
    q: np.ndarray, state: int, action: int, reward: float, nxt: int, done: bool,
    *, alpha: float = 0.25, gamma: float = 0.95,
) -> float:
    """原地更新单个表项，返回更新前的 TD 误差。终点无需查询后继价值。"""
    if q.ndim != 2 or q.dtype.kind != "f":
        raise ValueError("Q 表应为浮点矩阵")
    if not (0 <= alpha <= 1 and 0 <= gamma <= 1):
        raise ValueError("学习率与折扣系数须在 [0, 1] 内")
    if not (0 <= state < len(q) and 0 <= action < q.shape[1]):
        raise ValueError("无效的状态或动作")
    if not done and not 0 <= nxt < len(q):
        raise ValueError("后继状态越界")
    target = reward if done else reward + gamma * q[nxt].max()
    error = float(target - q[state, action])
    q[state, action] += alpha * error
    return error


def learn_grid(
    grid: Grid, rng: np.random.Generator, episodes: int = 240, max_steps: int = 80,
) -> tuple[np.ndarray, list[int]]:
    """从全零 Q 表学习。返回表和每轮到达终点的步数，0 表示超时。"""
    if episodes < 1 or max_steps < 1:
        raise ValueError("回合数和步数上限必须为正")
    q = np.zeros((grid.size, len(DIRECTIONS)))
    epsilon = 1.0
    steps = []
    for _ in range(episodes):
        state = grid.start
        for t in range(1, max_steps + 1):
            action = choose(q[state], epsilon, rng)
            nxt, reward, done = grid.transition(state, action)
            # 步数上限属于采样截断。只有抵达 G 时才停止引入后继价值。
            update_cell(q, state, action, reward, nxt, done)
            state = nxt
            if done:
                break
        steps.append(t if done else 0)
        epsilon = max(0.04, 0.97 * epsilon)
    return q, steps


def greedy_path(grid: Grid, q: np.ndarray) -> tuple[list[int], bool]:
    """评估固定策略，平局取最小动作编号。重复访问即判定进入环路。"""
    if q.shape != (grid.size, len(DIRECTIONS)) or not np.isfinite(q).all():
        raise ValueError("Q 表尺寸或数值有误")
    path = [grid.start]
    seen = {grid.start}
    while True:
        current = path[-1]
        action = int(q[current].argmax())
        nxt, _, done = grid.transition(current, action)
        path.append(nxt)
        if done or nxt in seen:
            return path, done
        seen.add(nxt)


def demo_b09(seed: int = 42) -> dict:
    """在 5×7 自编地图上比较贪心路径和独立求出的最短距离。"""
    grid = Grid()
    q, history = learn_grid(grid, np.random.default_rng(seed))
    path, solved = greedy_path(grid, q)
    minimum = grid.shortest_distance()
    return {
        "seed": seed, "map": list(grid.rows), "episodes": len(history),
        "successes_last_20": sum(t > 0 for t in history[-20:]),
        "path_rc": [list(grid.position(i)) for i in path],
        "solved": solved, "greedy_steps": len(path) - 1,
        "shortest_steps": minimum, "optimal": solved and len(path) - 1 == minimum,
    }


# B10 的连续状态依次为位置、速度、杆角和角速度。这里只研究 DQN 更新。
def cart_step(state: np.ndarray, action: int) -> tuple[np.ndarray, float, bool]:
    """演示用的线性化小车。向右施力会令杆尖相对于小车向左偏。

    每步先用当前角度和施力更新速度，再以更新后的速度积分位置和角度。
    超出轨道或倾角阈值时奖励为 −1，正常移动时对偏移和摆动连续扣分。
    """
    if state.shape != (4,) or not np.isfinite(state).all() or action not in (0, 1):
        raise ValueError("小车状态须有四个有限分量，动作须为 0 或 1")
    x, velocity, angle, spin = state
    force = 2 * int(action) - 1
    velocity += 0.1 * force
    spin += 0.08 * (1.5 * angle - force)
    x += 0.1 * velocity
    angle += 0.1 * spin
    done = bool(abs(x) > 1.2 or abs(angle) > 0.25)
    cost = 0.2 * (x / 1.2) ** 2 + 0.4 * (angle / 0.25) ** 2 + 0.5 * (spin / 0.7) ** 2
    reward = -1.0 if done else float(1 - cost)
    return np.array([x, velocity, angle, spin]), reward, done


def initial_cart(rng: np.random.Generator) -> np.ndarray:
    """在原点附近对位置、速度、角度和角速度分别采样。"""
    return rng.uniform(-1, 1, size=4) * [0.1, 0.12, 0.08, 0.12]


def exploration(step: int, scale: float = 200.0) -> float:
    """按交互步数指数衰减，探索率由 1 逐渐接近 0.05。"""
    if step < 0 or not np.isfinite(scale) or scale <= 0:
        raise ValueError("步数须非负且尺度须为正的有限数")
    return float(0.05 + 0.95 * np.exp(-step / scale))


@dataclass(frozen=True)
class Batch:
    """一批小车状态转移；动作、奖励和结束标记为长度 B 的向量。"""

    states: np.ndarray
    actions: np.ndarray
    rewards: np.ndarray
    successors: np.ndarray
    done: np.ndarray


class Replay:
    """固定容量的环形经验池。写入和取样均与调用者的原数组隔离。"""

    def __init__(self, capacity: int) -> None:
        if capacity <= 0:
            raise ValueError("容量须为正")
        self.size = 0
        self.cursor = 0
        self.states = np.empty((capacity, 4))
        self.actions = np.empty(capacity, dtype=np.int64)
        self.rewards = np.empty(capacity)
        self.successors = np.empty_like(self.states)
        self.done = np.empty(capacity, dtype=bool)

    def append(self, state: np.ndarray, action: int, reward: float,
               successor: np.ndarray, done: bool) -> None:
        """追加一条经验，池满后覆盖最早写入的经验。"""
        if state.shape != (4,) or successor.shape != (4,) or action not in (0, 1):
            raise ValueError("经验的状态尺寸或动作编号不正确")
        if not np.isfinite(reward) or not np.isfinite([state, successor]).all():
            raise ValueError("经验中出现非有限值")
        i = self.cursor
        self.states[i], self.successors[i] = state, successor
        self.actions[i], self.rewards[i], self.done[i] = action, reward, done
        self.size = min(self.size + 1, len(self.actions))
        self.cursor = (i + 1) % len(self.actions)

    def sample(self, count: int, rng: np.random.Generator) -> Batch:
        """从已写入的位置均匀无放回抽取。"""
        if not 1 <= count <= self.size:
            raise ValueError("请求数量超出当前可采样范围")
        indices = rng.choice(self.size, size=count, replace=False)
        return Batch(self.states[indices], self.actions[indices], self.rewards[indices],
                     self.successors[indices], self.done[indices])


def td_targets(batch: Batch, target_q: np.ndarray, gamma: float) -> np.ndarray:
    """由目标网络的后继价值计算一维目标，避免 (B,1) 与 (B,) 意外广播。"""
    n = len(batch.states)
    if target_q.shape != (n, 2) or batch.rewards.shape != (n,) or batch.done.shape != (n,):
        raise ValueError("检查目标网络输出、奖励和终止标记的形状")
    if not 0 <= gamma <= 1 or batch.done.dtype != np.bool_:
        raise ValueError("折扣须在 [0, 1]，终止标记须为布尔向量")
    targets = batch.rewards.astype(float, copy=True)
    live = ~batch.done
    targets[live] += gamma * target_q[live].max(axis=1)
    return targets


class CartQ:
    """两层 ReLU 隐藏层的 4→24→16→2 网络，显式计算选中动作的梯度。"""

    def __init__(self, rng: np.random.Generator) -> None:
        self.params = []
        for n_in, n_out in [(4, 24), (24, 16), (16, 2)]:
            weight = rng.normal(0, np.sqrt(2.0 / n_in), (n_in, n_out))
            self.params.extend([weight, np.zeros(n_out)])

    def copy_from(self, other: CartQ) -> None:
        """同步数值，不共享参数内存。"""
        for own, source in zip(self.params, other.params):
            np.copyto(own, source)

    def _forward(self, states: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        if states.ndim != 2 or states.shape[1] != 4:
            raise ValueError("网络输入须为 (B, 4)")
        a, b, c, d, e, f = self.params
        first = np.maximum(0.0, states @ a + b)
        second = np.maximum(0.0, first @ c + d)
        return first, second, second @ e + f

    def predict(self, states: np.ndarray) -> np.ndarray:
        """返回两个施力方向对应的 Q 值，形状为 (B, 2)。"""
        return self._forward(states)[2]

    def loss_grad(self, states: np.ndarray, actions: np.ndarray,
                  targets: np.ndarray) -> tuple[float, list[np.ndarray]]:
        """固定 TD 目标，返回所选动作的均方误差和各层权重、偏置的梯度。"""
        n = len(states)
        if not n or actions.shape != (n,) or targets.shape != (n,):
            raise ValueError("动作和目标须为与样本数相同的非空向量")
        if actions.dtype.kind not in "iu" or not np.isin(actions, (0, 1)).all():
            raise ValueError("动作须为整数 0 或 1")
        first, second, values = self._forward(states)
        rows = np.arange(n)
        delta = values[rows, actions] - targets
        grad_out = np.zeros_like(values)
        grad_out[rows, actions] = 2.0 * delta / n
        grad_second = (grad_out @ self.params[4].T) * (second > 0)
        grad_first = (grad_second @ self.params[2].T) * (first > 0)
        grads = [
            states.T @ grad_first, grad_first.sum(axis=0),
            first.T @ grad_second, grad_second.sum(axis=0),
            second.T @ grad_out, grad_out.sum(axis=0),
        ]
        return float(np.mean(delta ** 2)), grads


class Adam:
    """为给定网络保存一阶和二阶矩，按更新次数做偏差校正。"""

    def __init__(self, net: CartQ, lr: float = 0.003) -> None:
        if not np.isfinite(lr) or lr <= 0:
            raise ValueError("学习率须为正的有限值")
        self.net = net
        self.lr = lr
        self.count = 0
        self.m = [np.zeros_like(p) for p in net.params]
        self.v = [np.zeros_like(p) for p in net.params]

    def step(self, grads: list[np.ndarray]) -> None:
        """应用一次已计算的梯度。先检查全部梯度，再写入参数。"""
        if len(grads) != len(self.net.params):
            raise ValueError("梯度数量与参数数量不一致")
        for p, g in zip(self.net.params, grads):
            if p.shape != g.shape or not np.isfinite(g).all():
                raise ValueError("梯度尺寸不匹配或含非有限值")
        self.count += 1
        for i, (p, g) in enumerate(zip(self.net.params, grads)):
            self.m[i] = 0.9 * self.m[i] + 0.1 * g
            self.v[i] = 0.999 * self.v[i] + 0.001 * g ** 2
            first = self.m[i] / (1 - 0.9 ** self.count)
            second = self.v[i] / (1 - 0.999 ** self.count)
            p -= self.lr * first / (np.sqrt(second) + 1e-8)


def evaluate_cart(net: CartQ, starts: np.ndarray, horizon: int = 60) -> list[int]:
    """逐个初始状态执行贪心动作，统计终止前执行的步数，包含终止步。"""
    if horizon < 1:
        raise ValueError("评估步数上限须为正")
    lengths = []
    for start in starts:
        state = start
        for t in range(1, horizon + 1):
            action = int(net.predict(state[None])[0].argmax())
            state, _, failed = cart_step(state, action)
            if failed:
                break
        lengths.append(t)
    return lengths


def demo_b10(seed: int = 42) -> dict:
    """在小角度模型中演示 DQN。用同一批独立初始状态比较更新前后的策略。"""
    train_seed, eval_seed = np.random.SeedSequence(seed).spawn(2)
    rng, evaluation = np.random.default_rng(train_seed), np.random.default_rng(eval_seed)
    online, target = CartQ(rng), CartQ(rng)
    target.copy_from(online)
    optimizer = Adam(online)
    memory = Replay(1200)
    starts = np.stack([initial_cart(evaluation) for _ in range(12)])
    before = evaluate_cart(online, starts)
    batch_size, interval, interactions = 48, 80, 1200
    state = initial_cart(rng)
    for t in range(interactions):
        action = choose(online.predict(state[None])[0], exploration(t), rng)
        nxt, reward, failed = cart_step(state, action)
        memory.append(state, action, reward, nxt, failed)
        state = initial_cart(rng) if failed else nxt
        if memory.size < batch_size:
            continue
        batch = memory.sample(batch_size, rng)
        y = td_targets(batch, target.predict(batch.successors), gamma=0.9)
        _, gradients = online.loss_grad(batch.states, batch.actions, y)
        optimizer.step(gradients)
        if optimizer.count % interval == 0:
            target.copy_from(online)
    after = evaluate_cart(online, starts)
    return {
        "seed": seed, "environment": "linearized_cart", "horizon": 60,
        "interactions": interactions, "updates": optimizer.count,
        "target_syncs_after_init": optimizer.count // interval,
        "before_steps": before, "after_steps": after,
        "mean_steps_before": float(np.mean(before)), "mean_steps_after": float(np.mean(after)),
    }
