"""B04 的几何、推理接口、数值边界和逐类统计回归测试。"""

import json
import unittest
from contextlib import contextmanager

import numpy as np

from ailabs.detection import (
    Detections,
    classwise_nms,
    demo_b04,
    evaluate,
    infer_one,
    pairwise_iou,
    xywh_to_xyxy,
)


class GeometryTest(unittest.TestCase):
    def test_xywh_copies_input_and_accepts_negative_origins(self):
        boxes = np.array([[-3, 4, 7, 6]], dtype=int)
        np.testing.assert_array_equal(xywh_to_xyxy(boxes), [[-3, 4, 4, 10]])
        np.testing.assert_array_equal(boxes, [[-3, 4, 7, 6]])

    def test_iou_intersection_touching_containment(self):
        left = [[0, 0, 2, 2], [0, 0, 1, 1]]
        right = [[1, 0, 3, 2], [0, 0, 2, 2]]
        expected = [[1 / 3, 1], [0, 1 / 4]]
        np.testing.assert_allclose(pairwise_iou(left, right), expected)
        np.testing.assert_allclose(pairwise_iou(right, left).T, expected)
        self.assertEqual(pairwise_iou([], right).shape, (0, 2))

    def test_invalid_box_shapes_and_scores(self):
        for invalid in ([[1, 0, -1, 2]], [[0, 0, 1, 0]], [[1, 2, 3]], [[0, 0, 1, np.inf]]):
            with self.subTest(invalid=invalid), self.assertRaises(ValueError):
                xywh_to_xyxy(invalid)
        for labels, scores in (([1.5], [0.4]), ([-1], [0.3]), ([], [1]), ([0], [np.nan]),
                               ([0], [1.2]), ([1], [[0.9]])):
            with self.subTest(labels=labels, scores=scores), self.assertRaises(ValueError):
                Detections([[0, 0, 2, 2]], labels, scores)


class InferenceTest(unittest.TestCase):
    def test_one_forward_and_synchronization(self):
        events = []

        @contextmanager
        def inference_mode():
            events.append("enter")
            yield
            events.append("exit")

        def model(batch):
            events.append("model")
            self.assertEqual(batch, ["image"])
            return [{"boxes": [[1, 2, 3, 4]], "labels": [9], "scores": [0.8]}]

        result, elapsed = infer_one(
            model,
            "image",
            inference_context=inference_mode,
            synchronize=lambda: events.append("sync"),
        )
        self.assertEqual(events, ["enter", "sync", "model", "sync", "exit"])
        self.assertGreaterEqual(elapsed, 0.0)
        self.assertEqual(result.records(), [{"label_id": 9, "score": 0.8, "box": (1, 2, 3, 4)}])

    def test_bad_batch_return(self):
        with self.assertRaises(ValueError):
            infer_one(lambda images: [], None)

    def test_float32_threshold_and_tolerance(self):
        values = np.array([0.7, 0.699998, 0.6999995, 0.92], dtype=np.float32)
        pred = Detections([[0, 0, 2, 2]] * 4, [8, 7, 6, 5], values)
        values[:] = 0
        self.assertEqual(pred.above(0.7).labels.tolist(), [8, 6, 5])
        self.assertEqual(len(pred), 4)
        for bad in (-1, 1.001, np.nan):
            with self.assertRaises(ValueError):
                pred.above(bad)


class MatchingTest(unittest.TestCase):
    def test_nms_keeps_cross_class_and_first_tied_prediction(self):
        boxes = [[0, 0, 10, 10], [0, 0, 9, 9], [0, 0, 10, 10]]
        raw = Detections(boxes, [1, 1, 2], [0.8, 0.8, 0.9])
        kept = classwise_nms(raw)
        self.assertEqual(kept.labels.tolist(), [2, 1])
        self.assertEqual(kept.boxes[1].tolist(), boxes[0])

    def test_nms_and_matching_have_different_equality_rules(self):
        boxes = [[0, 0, 2, 2], [0, 0, 2, 1]]
        raw = Detections(boxes, [2, 2], [0.8, 0.9])
        self.assertEqual(len(classwise_nms(raw, 0.5)), 2)
        report = evaluate(raw, boxes[:1], [2], 0.5)
        self.assertEqual(report["matches"], [{"pred": 1, "truth": 0, "iou": 0.5}])
        self.assertEqual(report["overall"]["fp"], 1)

    def test_next_unclaimed_box_and_unseen_class(self):
        boxes = [[0, 0, 5, 5], [0, 0, 4, 5], [0, 0, 4, 5]]
        raw = Detections(boxes, [1, 1, 3], [0.9, 0.8, 0.7])
        targets = [[0, 0, 5, 5], [1, 0, 5, 5], [0, 0, 4, 5]]
        report = evaluate(raw, targets, [1, 1, 2])
        self.assertEqual(report["per_class"]["1"]["tp"], 2)
        self.assertEqual(report["per_class"]["2"]["fn"], 1)
        self.assertEqual(report["per_class"]["3"]["fp"], 1)
        self.assertAlmostEqual(report["overall"]["precision"], 2 / 3)
        json.dumps(report, allow_nan=False)

    def test_empty_input(self):
        empty = classwise_nms(Detections([], [], []))
        self.assertEqual(empty.records(), [])
        report = evaluate(empty, [], [])
        self.assertEqual(report["per_class"], {})
        self.assertEqual(report["overall"]["precision"], 0.0)
        self.assertEqual(report["overall"]["recall"], 0.0)

    def test_demo_is_reproducible_and_threshold_tradeoff_is_visible(self):
        demo = demo_b04()
        self.assertEqual(demo, demo_b04(42))
        json.dumps(demo, allow_nan=False)
        for seed in (0, 42, 101):
            scores = demo_b04(seed)["thresholds"]
            self.assertEqual([r["after_filter"] for r in scores.values()], [6, 4, 3])
            self.assertEqual([r["after_nms"] for r in scores.values()], [5, 3, 2])
            self.assertEqual(scores["0.3"]["recall"], 1.0)
            self.assertEqual(scores["0.7"]["precision"], 1.0)
            self.assertAlmostEqual(scores["0.7"]["recall"], 2 / 3)


if __name__ == "__main__":
    unittest.main()
