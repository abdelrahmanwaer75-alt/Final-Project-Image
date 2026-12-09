import unittest

import numpy as np

from src.pipeline import (
    AVAILABLE_METHODS,
    create_overlay,
    process_image,
)


class PipelineIntegrationTests(unittest.TestCase):
    def setUp(self):
        values = np.arange(64 * 64, dtype=np.uint32).reshape(64, 64) % 256
        gray = values.astype(np.uint8)
        self.rgb = np.dstack([gray, gray, gray])

    def test_all_methods_return_expected_outputs(self):
        for method in AVAILABLE_METHODS:
            with self.subTest(method=method):
                result = process_image(self.rgb, method)
                self.assertEqual(result["mask"].shape, self.rgb.shape[:2])
                self.assertEqual(result["overlay"].shape, self.rgb.shape)
                self.assertEqual(set(np.unique(result["mask"])), {0, 255})
                self.assertIn("crack_area_fraction", result["measurements"])

    def test_overlay_rejects_mismatched_mask(self):
        wrong_mask = np.zeros((10, 10), dtype=np.uint8)
        with self.assertRaises(ValueError):
            create_overlay(self.rgb, wrong_mask)


if __name__ == "__main__":
    unittest.main()
