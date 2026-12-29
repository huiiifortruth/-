"""B09 用表格记录离散状态与动作的价值。"""

import numpy as np


class QLearningAgent:
    """调用方负责环境交互、状态编号与每回合结束时的探索率衰减。"""

    def __init__(
        self, num_states=144, num_actions=4, learning_rate=0.1,
        discount_factor=0.95, epsilon=1.0, epsilon_min=0.05, epsilon_decay=0.995,
    ):
        self.num_states, self.num_actions = int(num_states), int(num_actions)
        self.q_table = np.zeros((self.num_states, self.num_actions), dtype=float)
        self.learning_rate, self.discount_factor = float(learning_rate), float(discount_factor)
        self.epsilon, self.epsilon_min = float(epsilon), float(epsilon_min)
        self.epsilon_decay = float(epsilon_decay)

    def choose_action(self, state: int, training: bool = True) -> int:
        """关闭探索后仍在并列最大值中随机选择。"""
        if training and np.random.random() < self.epsilon:
            return int(np.random.randint(self.num_actions))
        q_values = self.q_table[state]
        best_actions = np.flatnonzero(np.isclose(q_values, np.max(q_values)))
        return int(np.random.choice(best_actions))

    def update(self, state, action, reward, next_state, done) -> None:
        """更新一个表项。若本步到达终点，仅使用当前奖励。"""
        current = self.q_table[state, action]
        target = reward
        if not done:
            target += self.discount_factor * np.max(self.q_table[next_state])
        self.q_table[state, action] = current + self.learning_rate * (target - current)

    def decay_epsilon(self) -> None:
        """每回合将探索率按比例下调至设定下限。"""
        self.epsilon = max(self.epsilon_min, self.epsilon * self.epsilon_decay)
