# 七道基础题的作答代码

这七个模块保留原提交相对空白模板新增的 21 段作答。各题填空的运算、判断条件和更新顺序均按原提交保留，外围类和函数重新封装，以便单独导入。B05 还收录了训练时使用的前缀标签和损失。代码整理和测试使用了 AI 辅助。

本目录不含题面、平台脚手架、图片、数据集、模型权重或账号信息。导入时不下载文件、不启动训练。原提交的在线成绩只对应平台评测，下面的示例检查接口和数值行为。仓库里的 [ailabs](../ailabs/) 另提供使用 NumPy 的教学实验。

## 最小示例

在仓库根目录运行 Python 3.10 或更高版本。B09 只需要 NumPy，B10 需要 NumPy 与 PyTorch，其他五题只需 PyTorch。以下示例均可在 CPU 上运行。

```python
from solutions import B09

agent = B09.QLearningAgent(num_states=2, learning_rate=0.5)
agent.q_table[1, 3] = 10
agent.update(0, 1, reward=-1, next_state=1, done=False)
agent.update(0, 2, reward=1, next_state=1, done=True)
print(agent.q_table[0].tolist())  # [0.0, 4.25, 0.5, 0.0]
```

两次更新的下一状态相同。第二次已经终止，因此只用当前奖励。第一次还会加入下一状态最优动作的折扣价值。

```python
import torch
from solutions import B01, B02, B04, B05, B10, B13

logits = B01.FeedForwardNN()(torch.zeros(2, 4))
assert logits.shape == (2, 3)

x = torch.tensor([-1000.0, 0.0, 1000.0])
print(B02.sigmoid(x).tolist())  # [0.0, 0.5, 1.0]

pred = {
    "boxes": torch.tensor([[2, 3, 9, 12], [0, 1, 3, 5]]),
    "labels": torch.tensor([1, 2]),
    "scores": torch.tensor([0.7, 0.45]),
}
assert len(B04.filter_predictions(pred, 0.7)) == 1

digits = torch.tensor([[7, 1, 7, 5, 0]])
print(B05.prefix_targets(digits).tolist())  # [[0, 0, 0, 1, 1]]
assert B05.RNNClassifier()(digits.float().unsqueeze(-1)).shape == (1, 2)

policy = B10.DQN()
action, epsilon = B10.select_action([0.0] * 4, policy)
assert action in (0, 1) and 0.05 <= epsilon <= 1.0

out, weights = B13.MultiHeadAttention()(torch.zeros(2, 10, 128))
assert out.shape == (2, 10, 128) and weights.shape == (2, 4, 10, 10)
torch.testing.assert_close(weights.sum(-1), torch.ones(2, 4, 10))
```

## 接口与原提交的对应关系

| 题号 | 保留的作答 | 独立调用时的变化 |
| --- | --- | --- |
| [B01](B01.py) | 4→16→8→3 前馈分类器，清梯度、前向、交叉熵、反向和更新 | 将一个批次的处理抽成 `train_step(model, features, labels, criterion, optimizer)`，返回更新前的输出和损失。调用方准备数据和优化器。 |
| [B02](B02.py) | `sigmoid`、`tanh`、`relu`、`leaky_relu` 的数值实现及零点分支 | 直接传入浮点张量，按需用自动微分求导。绘图与图像保存交给调用方。 |
| [B04](B04.py) | 单图无梯度推理、同步计时、分数阈值筛选及逐框输出 | `run_inference(model, image_tensor, device)` 接收已调用 `eval()` 的检测器、预处理图像和 `torch.device`。调用方负责模型及预处理，函数返回 CPU 预测字典和秒数。原模型可由 torchvision 提供。 |
| [B05](B05.py) | RNN 取末隐藏状态分类，单批更新支持梯度裁剪 | `train_step(model, x, y, criterion, optimizer, grad_clip=1.0)` 接收三维浮点输入。训练扩展 `prefix_loss(model, digits)` 接收二维整数序列，只返回损失，不执行更新。 |
| [B09](B09.py) | ε 贪心、终止与非终止状态的 Q 更新、探索率下限 | 调用方提供离散状态和奖励，按步调用 `choose_action` 与 `update`，每回合结束调用 `decay_epsilon`。没有绑定迷宫或路线图。 |
| [B10](B10.py) | 指数衰减探索率、按动作索引取值、终止掩码、均方误差更新 | `select_action` 从策略网确定设备。独立实验开始前可设置 `B10.steps_done = 0`。回放抽样、目标网同步和环境交互由调用方负责。 |
| [B13](B13.py) | 拆分 Q、K、V，缩放点积、按键归一化、合并多头并投影 | 直接输入特征张量，返回输出和注意力矩阵，便于另行绘图。新增维度检查。 |

B10 的批次接口为 `optimize_batch(policy_net, target_net, optimizer, states, actions, rewards, next_states, dones)`。当前与下一状态均为形状 `[B, 4]` 的浮点张量，动作是 `[B, 1]` 的长整型张量，奖励与终止标志均为 `[B]` 的浮点张量。终止取 1，其他情况取 0。所有张量和两张网络需位于同一设备，优化器只关联策略网络。

## 检查

在仓库根目录运行以下命令。没有安装 PyTorch 时，测试程序会跳过依赖它的检查。

```shell
python -m unittest discover -s tests -p "test_solutions.py" -v
```
