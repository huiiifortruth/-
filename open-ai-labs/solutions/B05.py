"""B05 数字序列二分类及额外的训练期前缀监督。"""

from torch import nn
from torch.nn import functional as F

INPUT_SIZE, HIDDEN_SIZE, NUM_CLASSES = 1, 64, 2


class RNNClassifier(nn.Module):
    """用单层循环网络读取 [批量, 时间, 1] 形状的浮点序列。"""

    def __init__(self):
        super().__init__()
        self.rnn = nn.RNN(input_size=INPUT_SIZE, hidden_size=HIDDEN_SIZE, batch_first=True)
        self.fc = nn.Linear(HIDDEN_SIZE, NUM_CLASSES)

    def forward(self, x):
        """用最后的隐藏状态判断序列中是否出现目标数字对。"""
        _, hidden = self.rnn(x)
        return self.fc(hidden[-1])


def train_step(model, x, y, criterion, optimizer, grad_clip=1.0):
    """整段分类的单批更新。传入 None 可关闭梯度裁剪。"""
    optimizer.zero_grad()
    outputs = model(x)
    loss = criterion(outputs, y)
    loss.backward()
    if grad_clip is not None:
        nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
    optimizer.step()
    return outputs, loss


def prefix_targets(x, pattern=(7, 5)):
    """为 [批量, 时间] 的整数序列逐位置标记此前是否已出现目标数字对。"""
    if x.ndim != 2 or x.size(1) == 0:
        raise ValueError("输入应为包含至少一个时间步的二维张量")
    a, b = pattern
    found = (x[:, :-1] == a) & (x[:, 1:] == b)
    return F.pad(found.long().cummax(1).values, (1, 0))


def prefix_loss(model, x, pattern=(7, 5)):
    """各前缀的平均交叉熵再加半份末位置损失，沿用原分类层。"""
    target = prefix_targets(x, pattern)
    seq, _ = model.rnn(x.float().unsqueeze(-1))
    y = model.fc(seq)
    all_steps = F.cross_entropy(y.flatten(0, 1), target.flatten())
    final_step = F.cross_entropy(y[:, -1], target[:, -1])
    return all_steps + 0.5 * final_step
