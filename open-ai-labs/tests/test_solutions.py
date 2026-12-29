"""对个人作答模块做离线数值检查。测试数据均在内存中构造。"""

import math
import unittest
from unittest.mock import patch

import numpy as np

from solutions import B09

try:
    import torch
except ModuleNotFoundError as exc:
    if exc.name != "torch":
        raise
    torch = None
else:
    from solutions import B01, B02, B04, B05, B10, B13


class MazeSolutionTests(unittest.TestCase):
    def test_b09_choose_and_decay(self):
        self.addCleanup(np.random.set_state, np.random.get_state())
        agent = B09.QLearningAgent(epsilon=1.0, epsilon_min=0.1, epsilon_decay=0.2)
        self.assertEqual(agent.q_table.shape, (144, 4))
        agent.q_table[0] = [0, 3, 1, 2]
        with patch.object(np.random, "randint", return_value=2):
            self.assertEqual(agent.choose_action(0), 2)
            self.assertEqual(agent.choose_action(0, training=False), 1)
        agent.decay_epsilon()
        self.assertAlmostEqual(agent.epsilon, 0.2)
        agent.decay_epsilon()
        self.assertAlmostEqual(agent.epsilon, 0.1)

    def test_b09_terminal_and_nonterminal(self):
        agent = B09.QLearningAgent(num_states=2, learning_rate=0.5, discount_factor=0.9)
        agent.q_table[1, 3] = 10.0
        agent.update(0, 1, -1.0, 1, False)
        agent.update(0, 2, 100.0, 1, True)
        np.testing.assert_allclose(agent.q_table[0], [0, 4, 50, 0])


@unittest.skipIf(torch is None, "未安装可选依赖 PyTorch")
class TorchSolutionTests(unittest.TestCase):
    def setUp(self):
        # 保存并恢复随机状态，避免测试顺序影响其他实验。
        context = torch.random.fork_rng(devices=[])
        context.__enter__()
        self.addCleanup(context.__exit__, None, None, None)
        torch.random.default_generator.manual_seed(42)

    def test_b01_logits_and_update(self):
        model = B01.FeedForwardNN()
        shapes = [(m.in_features, m.out_features) for m in model.modules()
                  if isinstance(m, torch.nn.Linear)]
        self.assertEqual(shapes, [(4, 16), (16, 8), (8, 3)])
        self.assertIsInstance(model.network[-1], torch.nn.Linear)
        x = torch.tensor([[0.0, 1.0, 2.0, 3.0], [1.0, 0.0, 3.0, 2.0]])
        y = torch.tensor([0, 2])
        criterion = torch.nn.CrossEntropyLoss()
        opt = torch.optim.SGD(model.parameters(), lr=0.1)
        before = model(x).detach()
        # 检查旧梯度确实被清掉。
        for param in model.parameters():
            param.grad = torch.full_like(param, 100.0)
        output, loss = B01.train_step(model, x, y, criterion, opt)
        torch.testing.assert_close(output, before)
        self.assertAlmostEqual(float(loss.detach()), criterion(before, y).item())
        self.assertLess(criterion(model(x), y).item(), loss.item())

    def test_b02_extremes_and_origin_gradients(self):
        x = torch.tensor([-1000., -1., -1e-10, 0., 1e-10, 1., 1000.],
                         dtype=torch.float64, requires_grad=True)
        cases = (
            (B02.sigmoid, torch.sigmoid, 0.25),
            (B02.tanh, torch.tanh, 1.0),
            (B02.relu, torch.relu, 0.0),
            (B02.leaky_relu, torch.nn.functional.leaky_relu, 0.01),
        )
        for implementation, reference, origin in cases:
            with self.subTest(name=implementation.__name__):
                value = implementation(x)
                grad, = torch.autograd.grad(value.sum(), x)
                torch.testing.assert_close(value, reference(x), rtol=1e-12, atol=1e-14)
                expected_grad, = torch.autograd.grad(reference(x).sum(), x)
                torch.testing.assert_close(grad, expected_grad, rtol=1e-12, atol=1e-14)
                self.assertEqual(grad[3].item(), origin)

    def test_b04_inference_and_threshold(self):
        image = torch.zeros((3, 10, 10))

        def detector(images):
            self.assertTrue(torch.is_inference_mode_enabled())
            self.assertEqual(len(images), 1)
            torch.testing.assert_close(images[0], image)
            return [{
                "boxes": torch.tensor([[1, 2, 4, 5], [2, 2, 3, 5], [1, 1, 2, 2]]),
                "scores": torch.tensor([0.8, 0.4999996, 0.49998]),
                "labels": torch.tensor([4, 8, 10]),
                "metadata": "ignore",
            }]

        prediction, duration = B04.run_inference(detector, image, torch.device("cpu"))
        self.assertGreaterEqual(duration, 0)
        self.assertEqual(set(prediction), {"boxes", "scores", "labels"})
        self.assertTrue(all(t.device.type == "cpu" for t in prediction.values()))
        kept = B04.filter_predictions(prediction, 0.5)
        self.assertEqual([item["label_id"] for item in kept], [4, 8])
        self.assertEqual(tuple(kept[0]["box"]), (1.0, 2.0, 4.0, 5.0))
        self.assertEqual(B04.filter_predictions(prediction, 0.99), [])

    def test_b05_last_hidden_and_clipping(self):
        net = B05.RNNClassifier()
        x = torch.randn(3, 6, 1)
        labels = torch.tensor([0, 1, 1])
        _, hidden = net.rnn(x)
        self.assertEqual(tuple(hidden.shape), (1, 3, 64))
        expected = net.fc(hidden[-1]).detach()
        opt = torch.optim.SGD(net.parameters(), lr=0.1)
        output, loss = B05.train_step(net, x, labels, torch.nn.CrossEntropyLoss(), opt,
                                      grad_clip=1e-3)
        torch.testing.assert_close(output, expected)
        self.assertTrue(torch.isfinite(loss).item())
        norm = torch.cat([p.grad.flatten() for p in net.parameters()]).norm().item()
        self.assertGreater(norm, 0)
        self.assertLessEqual(norm, 1.001e-3)

    def test_b05_prefix_supervision(self):
        x = torch.tensor([[7, 5, 1, 0], [7, 1, 7, 5], [5, 7, 7, 0]])
        target = torch.tensor([[0, 1, 1, 1], [0, 0, 0, 1], [0, 0, 0, 0]])
        torch.testing.assert_close(B05.prefix_targets(x), target)
        model = B05.RNNClassifier()
        # 逐长度重新前向，独立对照整段 RNN 一次输出所有前缀的结果。
        logits = torch.stack([model(x[:, :j].float().unsqueeze(-1)) for j in range(1, 5)], dim=1)
        ce = torch.nn.functional.cross_entropy
        expected = ce(logits.reshape(-1, 2), target.flatten()) + 0.5 * ce(logits[:, -1], target[:, -1])
        torch.testing.assert_close(B05.prefix_loss(model, x), expected)

    def test_b10_exploration_and_greedy(self):
        net = B10.DQN()
        with torch.no_grad():
            for parameter in net.parameters():
                parameter.zero_()
            net.network[-1].bias[1] = 3.0
        state = np.zeros(4, dtype=np.float32)
        with (patch.object(B10, "steps_done", 0),
              patch.object(B10.random, "randrange", return_value=0),
              patch.object(B10.random, "random", side_effect=[0.25, 0.99])):
            self.assertEqual(B10.select_action(state, net), (0, 1.0))
            B10.steps_done = 200
            choice, epsilon = B10.select_action(state, net)
            self.assertEqual(choice, 1)
            self.assertEqual(B10.steps_done, 201)
            self.assertAlmostEqual(epsilon, 0.05 + 0.95 / math.e)

    def test_b10_selected_actions_and_td_mask(self):
        online, target = torch.nn.Linear(4, 2), torch.nn.Linear(4, 2)
        with torch.no_grad():
            online.bias.copy_(torch.tensor([1., 3.]))
            target.bias.copy_(torch.tensor([5., 2.]))
        opt = torch.optim.SGD(online.parameters(), lr=0.1)
        states = torch.zeros(2, 4)
        loss = B10.optimize_batch(online, target, opt, states, torch.tensor([[1], [0]]),
                                  torch.tensor([2., -1.]), states, torch.tensor([0., 1.]))
        errors = torch.tensor([3.0 - (2.0 + 0.99 * 5.0), 1.0 - (-1.0)])
        self.assertAlmostEqual(loss, errors.square().mean().item(), places=5)
        torch.testing.assert_close(online.bias, torch.tensor([1., 3.]) - 0.1 * errors.flip(0))
        self.assertTrue(all(p.grad is None for p in target.parameters()))

    def test_b13_headwise_reference(self):
        model = B13.MultiHeadAttention(embed_dim=12, num_heads=3)
        x = torch.randn(2, 5, 12)
        output, weights = model(x)
        self.assertEqual(tuple(weights.shape), (2, 3, 5, 5))
        torch.testing.assert_close(weights.sum(dim=-1), torch.ones(2, 3, 5))
        # 按通道区间逐头计算，避免与实现共用重排逻辑。
        pieces = []
        for head in range(3):
            part = slice(4 * head, 4 * head + 4)
            q, k, v = (layer(x)[:, :, part] for layer in
                       (model.q_linear, model.k_linear, model.v_linear))
            w = (q @ k.transpose(1, 2) / 2.0).softmax(-1)
            torch.testing.assert_close(weights[:, head], w)
            pieces.append(w @ v)
        torch.testing.assert_close(output, model.out_linear(torch.cat(pieces, dim=-1)))


if __name__ == "__main__":
    unittest.main()
