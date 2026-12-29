# 人工智能基础

这个项目整理了七道 AI-SEC 基础题的作答代码。读者可以逐题核对核心计算，也可以用自带的小型输入重现实验。课程提交与离线演示分开保存，便于检查两者的差别。

## 快速运行

使用 Python 3.10 或更高版本。在项目根目录运行以下命令。默认演示只使用 NumPy，不下载数据和模型。

```bash
python -m pip install -r requirements.txt
python -m ailabs B04 --seed 42
python -m ailabs all --seed 42
python -m examples.lab_check
```

不提供题号时，`python -m ailabs` 打开中文选择菜单。使用 `--json` 可把指标交给其他程序处理。也可以直接导入函数。

```python
from ailabs import run_lab

result = run_lab("B04", seed=42)
for threshold, row in result["thresholds"].items():
    print(threshold, row["fp"], row["fn"])
```

## 七道题如何对应

原提交在 [AI-SEC](https://rgznaq.com/) 的七项最高分均为 100 分。下表左列链接到从本人作答中整理的代码。右列解释怎样在本地观察算法行为，演示结果与平台评分分别计算。

| 题号与代码 | 原题关键步骤 | 独立演示 |
| --- | --- | --- |
| [B01 前馈网络](solutions/B01.py) | 搭建两层隐藏层并用交叉熵训练 | 用中心差分检查输入梯度 |
| [B02 激活函数](solutions/B02.py) | 稳定计算 Sigmoid、Tanh、ReLU 和 Leaky ReLU | 比较四种导数并单独处理折点 |
| [B04 目标检测](solutions/B04.py) | 在推理模式运行已有检测器，计时并筛框 | 通过六个模拟候选框比较阈值、误报与漏检 |
| [B05 循环网络](solutions/B05.py) | 识别相邻数字 7、5，附前缀监督 | 用手工构造权重检查跨片段记忆 |
| [B09 Q-Learning](solutions/B09.py) | 用终止条件更新动作价值并衰减探索率 | 对照广度优先搜索检查自编迷宫路径 |
| [B10 DQN](solutions/B10.py) | 选择动作，计算目标网络的时间差分目标 | 在小角度近似环境中比较相同初态下的控制步数 |
| [B13 多头注意力](solutions/B13.py) | 分头、缩放点积、归一化和合并 | 检查行和及因果掩码是否阻断未来信息 |

## 从结果提出问题

以 B04 为例，固定种子为 42，六个候选框对应三个标注。阈值取 0.3 时有两次误报、没有漏检。提高到 0.7 后没有误报，但漏掉一个目标。若漏检的代价是误报的五倍，阈值 0.3 更合适。交换两种错误的代价，选择也随之改变。[调用示例](examples/lab_check.py) 会计算三种候选阈值的代价，并逐步验证 B09 生成的路径。

## 验证与范围

```bash
python -m pip install torch
python -m unittest discover -s tests -v
```

完整验证环境为 Python 3.13、NumPy 2.3.5、PyTorch 2.10.0 CPU。57 项单元测试全部通过。仅安装 NumPy 时，依赖 PyTorch 的 8 项测试会跳过。查看 [作答说明](solutions/README.md) 可了解各函数的输入形状、依赖与原提交差别。

仓库保留原提交相对空白模板新增的 21 段作答，并为调用接口、教学演示与单元测试补写代码。未收录平台题面、评测脚手架、课程数据、预训练权重或个人报告。离线演示用自编输入验证特定性质，不能作为对平台隐藏样本的评估。代码整理、演示开发和测试使用了 AI 辅助。

## 参考资料

- Rumelhart, Hinton & Williams, [Learning representations by back-propagating errors](https://doi.org/10.1038/323533a0), 1986.
- Nair & Hinton, [Rectified Linear Units Improve Restricted Boltzmann Machines](https://www.cs.toronto.edu/~hinton/absps/reluICML.pdf), 2010.
- Ren et al., [Faster R-CNN](https://arxiv.org/abs/1506.01497), 2015.
- Elman, [Finding Structure in Time](https://doi.org/10.1207/s15516709cog1402_1), 1990.
- Pascanu, Mikolov & Bengio, [On the difficulty of training recurrent neural networks](https://arxiv.org/abs/1211.5063), 2013.
- Watkins & Dayan, [Q-learning](https://doi.org/10.1007/BF00992698), 1992.
- Mnih et al., [Human-level control through deep reinforcement learning](https://doi.org/10.1038/nature14236), 2015.
- Vaswani et al., [Attention Is All You Need](https://arxiv.org/abs/1706.03762), 2017.
