"""B01 两层隐层的前馈分类器与单批训练。"""

from torch import nn


class FeedForwardNN(nn.Module):
    """输入每行四个特征，默认输出三个类别各自的得分。"""

    def __init__(self, input_dim=4, hidden_dim1=16, hidden_dim2=8, output_dim=3):
        super().__init__()
        # 交叉熵直接接收未归一化的类别得分。
        self.network = nn.Sequential(
            nn.Linear(input_dim, hidden_dim1),
            nn.ReLU(),
            nn.Linear(hidden_dim1, hidden_dim2),
            nn.ReLU(),
            nn.Linear(hidden_dim2, output_dim),
        )

    def forward(self, x):
        """保留 logits，便于使用交叉熵和 argmax。"""
        return self.network(x)


def train_step(model, features, labels, criterion, optimizer):
    """更新一次参数，返回本次更新前的预测和损失张量。"""
    optimizer.zero_grad()
    output = model(features)
    loss = criterion(output, labels)
    loss.backward()
    optimizer.step()
    return output, loss
