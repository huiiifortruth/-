"""用手算样例、独立参考和边界条件检查四个神经网络演示。"""

import itertools
import json
import unittest

import numpy as np
from numpy.testing import assert_allclose, assert_array_equal

from ailabs.neural import (
    Linear,
    activation,
    classification_gradient,
    demo_b01,
    demo_b02,
    demo_b05,
    demo_b13,
    feed_forward,
    masked_softmax,
    multi_head_attention,
    pattern_rnn,
    run_rnn,
)


class FeedForwardTests(unittest.TestCase):
    def test_hidden_relu_and_unbounded_output(self):
        hidden = Linear([[1, 2], [2, -1]], [1, -1])
        head = Linear([[3, 0], [0, -1]], [-1, -2])
        logits = feed_forward([[1, -1], [0, 2]], [hidden, head])
        assert_array_equal(logits, [[-1, -4], [14, -2]])

    def test_logit_shift_does_not_change_cross_entropy(self):
        x = [[0.0, 0.0], [1.0, -2.0]]
        y = [0, 1]
        a = Linear(np.eye(2), [0, 0])
        b = Linear(np.eye(2), [1000, 1000])
        loss, grad = classification_gradient(x, y, [a])
        shifted_loss, shifted_grad = classification_gradient(x, y, [b])
        self.assertAlmostEqual(loss, shifted_loss)
        assert_allclose(grad, shifted_grad)
        assert_allclose(grad[0], [-0.25, 0.25])

    def test_invalid_input(self):
        with self.assertRaises(ValueError):
            Linear([[1]], [1, 2])
        layer = Linear([[1, 1], [1, -1]], [0, 0])
        for labels in ([-1], [2], [0, 1], [0.5]):
            with self.subTest(labels=labels), self.assertRaises(ValueError):
                classification_gradient([[0, 0]], labels, [layer])
        with self.assertRaises(ValueError):
            feed_forward([[1]], [layer])
        with self.assertRaises(ValueError):
            feed_forward([[1]], [])

    def test_gradient_check(self):
        result = demo_b01()
        self.assertEqual(result["parameters"], 243)
        self.assertLess(result["max_input_gradient_error"], 1e-8)


class ActivationTests(unittest.TestCase):
    def test_saturation_and_precision(self):
        x = np.array([-1e308, -1e-12, 0.0, 1e-12, 1e308])
        with np.errstate(over="raise", invalid="raise"):
            sigmoid, ds = activation("sigmoid", x)
            tanh, dt = activation("tanh", x)
        assert_allclose(sigmoid, 0.5 * (1 + np.tanh(x / 2)))
        assert_allclose(ds, sigmoid * (1 - sigmoid))
        assert_allclose(tanh, np.tanh(x), rtol=1e-14)
        assert_allclose(dt, 1 - tanh ** 2)

    def test_kink_conventions(self):
        for kind, alpha in (("relu", 0.0), ("leaky_relu", 0.2)):
            value, gradient = activation(kind, [-2.0, 0.0, 3.0], alpha=0.2)
            assert_allclose(value, [-2 * alpha, 0.0, 3.0])
            assert_allclose(gradient, [alpha, alpha, 1.0])

    def test_grid_check(self):
        for name, item in demo_b02()["activations"].items():
            expected = 1000 if "relu" in name else 1001
            self.assertEqual(item["checked_points"], expected)
            self.assertLess(item["max_gradient_error"], 1e-8)

    def test_bad_numbers_and_names(self):
        with self.assertRaises(ValueError):
            activation("tanh", [np.nan])
        with self.assertRaises(ValueError):
            activation("unknown", [1])


class RecurrentTests(unittest.TestCase):
    def test_all_three_digit_sequences(self):
        digits = np.array(list(itertools.product(range(10), repeat=3)))
        reference = ["75" in "".join(map(str, row)) for row in digits]
        logits, _ = run_rnn(digits[..., None], *pattern_rnn())
        assert_array_equal(logits.argmax(axis=1), reference)

    def test_pair_at_every_position_and_across_chunk_boundary(self):
        digits = np.zeros((19, 20, 1))
        for start in range(19):
            digits[start, start:start + 2, 0] = [7, 5]
        model = pattern_rnn()
        whole, _ = run_rnn(digits, *model)
        _, prefix = run_rnn(digits[:, :10], *model)
        split, _ = run_rnn(digits[:, 10:], *model, initial=prefix[:, -1])
        assert_array_equal(whole.argmax(axis=1), np.ones(19))
        assert_allclose(whole, split)

    def test_one_step_and_initial_state(self):
        layers = Linear([[2]], [0.5]), Linear([[3]], [-1]), Linear([[-2]], [1])
        logits, states = run_rnn([[[0.25]]], *layers, initial=[[1]])
        assert_allclose(states, [[[np.tanh(3)]]])
        assert_allclose(logits, [[1 - 2 * np.tanh(3)]])
        with self.assertRaises(ValueError):
            run_rnn([[[1]]], *layers, initial=[[0, 1]])


class AttentionTests(unittest.TestCase):
    def setUp(self):
        self.x = np.array([[[1, 2, 3, 4], [2, -1, -1, 1]]], dtype=float)
        self.identity = Linear(np.eye(4), np.zeros(4))
        self.maps = [self.identity] * 4

    def test_independently_evaluate_each_head(self):
        output, weights = multi_head_attention(self.x, *self.maps, num_heads=2)
        for head, x in enumerate(np.split(self.x[0], 2, axis=-1)):
            scores = np.exp(x @ x.T / np.sqrt(2))
            a = scores / scores.sum(axis=1, keepdims=True)
            assert_allclose(weights[0, head], a)
            assert_allclose(output[0, :, 2 * head:2 * head + 2], a @ x)

    def test_padding_mask_per_sample(self):
        batch = np.repeat(self.x, 2, axis=0)
        mask = np.eye(2, dtype=bool)[:, None, None, :]
        output, weights = multi_head_attention(batch, *self.maps, 2, mask)
        assert_array_equal(weights, np.broadcast_to(mask, weights.shape))
        for i in (0, 1):
            assert_allclose(output[i], np.repeat(self.x[0, i:i + 1], 2, axis=0))

    def test_causal_mask(self):
        result = demo_b13()
        self.assertEqual(result["attention_shape"], [2, 4, 10, 10])
        self.assertLess(result["max_row_sum_error"], 1e-12)
        self.assertEqual(result["max_future_weight"], 0.0)
        self.assertEqual(result["max_prefix_change"], 0.0)

    def test_reject_ambiguous_or_empty_masks(self):
        with self.assertRaises(ValueError):
            multi_head_attention(self.x, *self.maps, 2, np.ones((1, 2, 2), bool))
        with self.assertRaises(ValueError):
            multi_head_attention(self.x, *self.maps, 3)
        with self.assertRaises(ValueError):
            masked_softmax([1, 2], [False, False])
        with self.assertRaises(TypeError):
            masked_softmax([1, 2], [0, 1])


class DemoTests(unittest.TestCase):
    def test_json_and_reproducibility(self):
        for demo in (demo_b01, demo_b02, demo_b05, demo_b13):
            with self.subTest(demo=demo.__name__):
                report = demo(seed=10)
                self.assertEqual(report, demo(seed=10))
                self.assertEqual(report, json.loads(json.dumps(report, allow_nan=False)))


if __name__ == "__main__":
    unittest.main()
