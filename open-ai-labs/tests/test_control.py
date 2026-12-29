"""用独立的算例、有限差分和固定种子检查两种价值学习实现。"""

import json
import unittest

import numpy as np

from ailabs.control import (
    Adam, Batch, CartQ, Grid, Replay, cart_step, choose, demo_b09, demo_b10,
    evaluate_cart, exploration, greedy_path, learn_grid, td_targets, update_cell,
)


class GridTests(unittest.TestCase):
    def test_invalid_layout(self):
        for layout in [(), ("",), ("SSG",), ("S?", "G."), ("S", ".G")]:
            with self.subTest(layout=layout), self.assertRaises(ValueError):
                Grid(layout)

    def test_collision_and_finish(self):
        grid = Grid(("S#", ".G"))
        self.assertEqual(grid.transition(0, 0), (0, -5, False))
        self.assertEqual(grid.transition(0, 1), (0, -5, False))
        self.assertEqual(grid.transition(0, 2), (2, -1, False))
        self.assertEqual(grid.transition(2, 1), (3, 100, True))
        for state, action in [(0, -1), (1, 1), (3, 2), (-1, 0)]:
            with self.assertRaises(ValueError):
                grid.transition(state, action)

    def test_unreachable_and_loop(self):
        grid = Grid(("S#G",))
        self.assertIsNone(grid.shortest_distance())
        q, lengths = learn_grid(grid, np.random.default_rng(11), episodes=2, max_steps=5)
        self.assertEqual(lengths, [0, 0])
        self.assertEqual(greedy_path(grid, q), ([0, 0], False))

    def test_update_only_requested_cell(self):
        q = np.array([[1.0, 2.0], [8.0, 3.0]])
        delta = update_cell(q, 0, 1, 1, 1, False, alpha=0.5, gamma=0.75)
        self.assertEqual(delta, 5)
        np.testing.assert_array_equal(q, [[1, 4.5], [8, 3]])
        # 即使终点表项非零也不得将它加入目标。
        update_cell(q, 0, 0, 7, 1, True, alpha=1.0)
        np.testing.assert_array_equal(q, [[7, 4.5], [8, 3]])

    def test_exploration_limits(self):
        rng = np.random.default_rng(19)
        values = np.array([1.0, -3.0, 1.0])
        self.assertEqual({choose(values, 0, rng) for _ in range(60)}, {0, 2})
        self.assertEqual({choose(values, 1, rng) for _ in range(60)}, {0, 1, 2})
        self.assertEqual(exploration(0), 1.0)
        self.assertGreater(exploration(20), exploration(100))
        self.assertGreaterEqual(exploration(10**5), 0.05)

    def test_route_and_reference(self):
        result = demo_b09()
        self.assertTrue(result["optimal"])
        self.assertEqual(result["shortest_steps"], 14)
        route = result["path_rc"]
        self.assertEqual(route[0], [0, 0])
        self.assertEqual(route[-1], [4, 6])
        for (i, j), (y, x) in zip(route, route[1:]):
            self.assertNotEqual(result["map"][y][x], "#")
            self.assertEqual(abs(y - i) + abs(x - j), 1)
        json.dumps(result, allow_nan=False)


class CartTests(unittest.TestCase):
    def setUp(self):
        self.rng = np.random.default_rng(80)

    def test_cart_mirror_symmetry(self):
        x = np.array([0.1, -0.03, 0.11, -0.05])
        left, reward_left, failed_left = cart_step(x, 0)
        right, reward_right, failed_right = cart_step(-x, 1)
        np.testing.assert_allclose(left, -right)
        self.assertAlmostEqual(reward_left, reward_right)
        self.assertEqual(failed_left, failed_right)
        _, reward, failed = cart_step(np.array([1.19, 0.3, 0, 0]), 1)
        self.assertTrue(failed)
        self.assertEqual(reward, -1)

    def test_replay_wrap_and_isolation(self):
        replay = Replay(2)
        with self.assertRaises(ValueError):
            replay.sample(1, self.rng)
        state = np.zeros(4)
        for i in range(3):
            state.fill(i)
            replay.append(state, i % 2, i, state + 1, False)
        state.fill(20)
        batch = replay.sample(2, self.rng)
        self.assertEqual(set(batch.rewards), {1, 2})
        np.testing.assert_array_equal(batch.states[:, 0], batch.rewards)
        np.testing.assert_array_equal(batch.successors, batch.states + 1)
        batch.states.fill(0)
        self.assertTrue(np.all(replay.sample(2, self.rng).states > 0))
        with self.assertRaises(ValueError):
            replay.sample(3, self.rng)

    def test_td_terminal_mask(self):
        states = np.zeros((2, 4))
        batch = Batch(states, np.array([1, 0]), np.array([2, -1]),
                      states, np.array([False, True]))
        next_values = np.array([[4, 6], [100, 102]])
        targets = td_targets(batch, next_values, 0.5)
        np.testing.assert_array_equal(targets, [5, -1])
        np.testing.assert_array_equal(batch.rewards, [2, -1])
        with self.assertRaises(ValueError):
            td_targets(batch, next_values[:, None, :], 0.5)

    def test_action_column_selection(self):
        net = CartQ(self.rng)
        states = self.rng.normal(size=(3, 4))
        target = np.array([1.0, 2.0, 3.0])
        loss, grads = net.loss_grad(states, np.ones(3, dtype=int), target)
        expected = np.mean((net.predict(states)[:, 1] - target) ** 2)
        self.assertAlmostEqual(loss, expected)
        np.testing.assert_array_equal(grads[-2][:, 0], 0.0)
        self.assertEqual(grads[-1][0], 0.0)
        with self.assertRaises(ValueError):
            net.loss_grad(states, np.ones(3, dtype=int), target[:, None])

    def test_gradients_by_finite_difference(self):
        net = CartQ(self.rng)
        x = self.rng.normal(size=(7, 4))
        actions = np.array([0, 1, 0, 0, 1, 1, 0])
        targets = self.rng.normal(size=7)
        _, grads = net.loss_grad(x, actions, targets)
        h = 1e-6
        for param, grad in zip(net.params, grads):
            idx = np.unravel_index(np.abs(grad).argmax(), grad.shape)
            original = param[idx]
            param[idx] = original + h
            high = net.loss_grad(x, actions, targets)[0]
            param[idx] = original - h
            low = net.loss_grad(x, actions, targets)[0]
            param[idx] = original
            self.assertAlmostEqual((high - low) / (2 * h), grad[idx], places=6)

    def test_target_frozen_and_adam(self):
        online, target = CartQ(self.rng), CartQ(self.rng)
        target.copy_from(online)
        optimizer = Adam(online, lr=0.001)
        x = self.rng.normal(size=(5, 4))
        snapshot = target.predict(x)
        bad = [np.ones_like(p) for p in online.params]
        bad[-1][0] = np.nan
        with self.assertRaises(ValueError):
            optimizer.step(bad)
        self.assertEqual(optimizer.count, 0)
        np.testing.assert_array_equal(snapshot, online.predict(x))
        optimizer.step([np.ones_like(p) for p in online.params])
        np.testing.assert_array_equal(snapshot, target.predict(x))
        for old, new in zip(target.params, online.params):
            np.testing.assert_allclose(old - new, 0.001 / (1 + 1e-8))
        target.copy_from(online)
        np.testing.assert_array_equal(target.predict(x), online.predict(x))
        self.assertEqual(evaluate_cart(online, x, horizon=1), [1] * len(x))

    def test_fixed_seed_and_counters(self):
        result = demo_b10()
        self.assertEqual(result, demo_b10())
        self.assertEqual(result["updates"], result["interactions"] - 48 + 1)
        self.assertEqual(result["target_syncs_after_init"], result["updates"] // 80)
        for stage in ("before", "after"):
            steps = result[f"{stage}_steps"]
            self.assertEqual(len(steps), 12)
            self.assertTrue(all(1 <= n <= result["horizon"] for n in steps))
            self.assertAlmostEqual(np.mean(steps), result[f"mean_steps_{stage}"])
        json.dumps(result, allow_nan=False)


if __name__ == "__main__":
    unittest.main()
