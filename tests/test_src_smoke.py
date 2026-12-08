import unittest

import numpy as np

from src.metrics import calculate_iou, calculate_metrics
from src.morphology import to_binary_u8, fill_binary_holes, remove_small_components
from src.segmentation import (
    baseline_1,
    baseline_2,
    pipeline_a,
    pipeline_b,
    pipeline_c,
    run_pipeline_rgb,
)


class ProjectSmokeTests(unittest.TestCase):
    def setUp(self):
        values = np.arange(128 * 128, dtype=np.uint32).reshape(128, 128) % 256
        self.gray = values.astype(np.uint8)
        self.rgb = np.dstack([self.gray] * 3)

    def test_all_segmentation_methods_return_binary_masks(self):
        methods = [baseline_1, baseline_2, pipeline_a, pipeline_b, pipeline_c]
        for method in methods:
            with self.subTest(method=method.__name__):
                result = method(self.gray)
                self.assertEqual(result.shape, self.gray.shape)
                self.assertTrue(set(np.unique(result)).issubset({0, 1}))

    def test_rgb_entry_point(self):
        mask, measurement = run_pipeline_rgb(self.rgb, "Pipeline A")
        self.assertEqual(mask.shape, self.gray.shape)
        self.assertEqual(measurement["crack_pixel_count"], int(mask.sum()))
        self.assertAlmostEqual(measurement["crack_area_fraction"], float(mask.mean()))

    def test_morphology_accepts_notebook_zero_one_masks(self):
        mask = np.zeros((9, 9), dtype=np.uint8)
        mask[2:7, 2:7] = 1
        mask[3:6, 3:6] = 0
        binary = to_binary_u8(mask)
        self.assertEqual(int(np.count_nonzero(binary)), 16)
        filled = fill_binary_holes(mask)
        self.assertEqual(int(filled.sum()), 25)
        cleaned = remove_small_components(mask, min_area=8)
        self.assertEqual(set(np.unique(cleaned)), {0, 1})

    def test_metrics(self):
        truth = np.array([[1, 0], [1, 0]], dtype=np.uint8)
        prediction = np.array([[1, 1], [0, 0]], dtype=np.uint8)
        self.assertAlmostEqual(calculate_iou(prediction, truth), 1 / 3)
        precision, recall, f1 = calculate_metrics(truth, prediction)
        self.assertAlmostEqual(precision, 0.5)
        self.assertAlmostEqual(recall, 0.5)
        self.assertAlmostEqual(f1, 0.5)


if __name__ == "__main__":
    unittest.main()
