"""B10 CartPole 的 DQN 策略选择与经验批次更新。"""

import random

import numpy as np
import torch
from torch import nn

GAMMA = 0.99
EPS_START, EPS_END, EPS_DECAY = 1.0, 0.05, 200
steps_done = 0


class DQN(nn.Module):
    """从四维状态向量估计两个动作的 Q 值。"""

    def __init__(self, state_dim=4, action_dim=2):
        super().__init__()
        widths = (state_dim, 128, 128)
        layers = []
        for size_in, size_out in zip(widths, widths[1:]):
            layers.extend((nn.Linear(size_in, size_out), nn.ReLU()))
        self.network = nn.Sequential(*layers, nn.Linear(widths[-1], action_dim))

    def forward(self, state):
        """保留每个动作的价值，供选择或训练使用。"""
        return self.network(state)


def select_action(state, policy_net, action_dim=2):
    """按调用步数衰减探索率，返回动作和当前探索概率。"""
    global steps_done
    device = next(policy_net.parameters(), torch.empty(0)).device
    eps_threshold = float(EPS_END + (EPS_START - EPS_END) * np.exp(-steps_done / EPS_DECAY))
    steps_done += 1
    if random.random() < eps_threshold:
        return random.randrange(action_dim), eps_threshold
    state_tensor = torch.as_tensor(state, dtype=torch.float32, device=device).unsqueeze(0)
    with torch.no_grad():
        action = policy_net(state_tensor).argmax(dim=1).item()
    return action, eps_threshold


def optimize_batch(policy_net, target_net, optimizer, states, actions, rewards, next_states, dones):
    """使用已采样的张量更新策略网。动作形状为 [B, 1]，奖励与终止标志为 [B]。"""
    q_values = policy_net(states).gather(1, actions).squeeze(1)

    with torch.no_grad():
        next_q_values = target_net(next_states).max(dim=1).values
        target_values = rewards + GAMMA * next_q_values * (1 - dones)

    loss = nn.MSELoss()(q_values, target_values)
    optimizer.zero_grad()
    loss.backward()
    optimizer.step()
    return loss.item()
