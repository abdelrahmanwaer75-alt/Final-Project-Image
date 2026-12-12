"""Hand-worked examples and NumPy/library agreement checks."""

import unittest

import numpy as np

from python.src.compression import rle_decode, rle_encode
from python.src.enhancement import (
    laplacian_sharpening,
    mean_smoothing,
    numpy_laplacian_sharpen,
    numpy_mean_filter,
)
from python.src.metrics import calculate_iou, calculate_mse, calculate_psnr
from python.src.morphology import (
    compare_numpy_morphology,
    fill_binary_holes,
    remove_small_components,
)
from python.src.restoration import compare_numpy_order_filters, numpy_order_filter
from python.src.frequency import compare_numpy_fft_with_opencv
from python.src.segmentation import (
    compare_numpy_segmentation,
    numpy_otsu_threshold,
    numpy_sobel_magnitude,
)


class WorkedExamples(unittest.TestCase):
    def test_metrics_by_hand(self):
        original = np.array([[0, 0], [0, 0]], dtype=np.uint8)
        processed = np.array([[0, 0], [0, 2]], dtype=np.uint8)
        self.assertEqual(calculate_mse(original, processed), 1.0)
        self.assertAlmostEqual(calculate_psnr(original, processed), 48.1308036)
        self.assertAlmostEqual(
            calculate_iou(np.array([[1, 1], [0, 0]]),
                          np.array([[1, 0], [1, 0]])),
            1 / 3,
        )

    def test_mean_filter_by_hand_and_opencv(self):
        image = np.arange(1, 10, dtype=np.uint8).reshape(3, 3)
        expected = np.array([[2, 3, 4], [4, 5, 6], [6, 7, 8]], dtype=np.uint8)
        np.testing.assert_array_equal(numpy_mean_filter(image, 3), expected)
        library = mean_smoothing(image, 3)
        np.testing.assert_array_equal(numpy_mean_filter(image, 3), library)

    def test_laplacian_sharpen_by_hand(self):
        image = np.zeros((3, 3), dtype=np.uint8)
        image[1, 1] = 100
        expected = np.zeros((3, 3), dtype=np.uint8)
        expected[1, 1] = 255
        np.testing.assert_array_equal(numpy_laplacian_sharpen(image), expected)
        self.assertEqual(laplacian_sharpening(image, 1)[1, 1], 255)

    def test_order_filters_by_hand_and_library(self):
        image = np.arange(1, 10, dtype=np.uint8).reshape(3, 3)
        self.assertEqual(int(numpy_order_filter(image, "median")[1, 1]), 5)
        self.assertEqual(int(numpy_order_filter(image, "max")[1, 1]), 9)
        self.assertEqual(int(numpy_order_filter(image, "min")[1, 1]), 1)
        self.assertEqual(int(numpy_order_filter(image, "midpoint")[1, 1]), 5)
        self.assertEqual(int(numpy_order_filter(
            image, "alpha-trimmed", trim=2
        )[1, 1]), 5)
        for value in compare_numpy_order_filters(image).values():
            self.assertTrue(value["equal"], value)

    def test_numpy_otsu_and_sobel(self):
        image = np.array([[10, 10, 10], [10, 200, 200], [200, 200, 200]],
                         dtype=np.uint8)
        self.assertEqual(numpy_otsu_threshold(image), 10)
        comparison = compare_numpy_segmentation(image)
        self.assertTrue(comparison["otsu_equal"])
        self.assertLess(comparison["sobel_max_absolute_difference"], 1e-4)
        self.assertEqual(numpy_sobel_magnitude(image).shape, image.shape)

    def test_numpy_fft_matches_opencv(self):
        image = np.arange(64, dtype=np.uint8).reshape(8, 8)
        result = compare_numpy_fft_with_opencv(image, d0=4)
        self.assertLess(result["forward_dft_max_absolute_difference"], 1e-4)
        self.assertLess(result["filtered_idft_max_absolute_difference"], 1e-4)

    def test_numpy_morphology_matches_opencv(self):
        mask = np.array([[0, 0, 0], [0, 1, 0], [0, 0, 0]], dtype=np.uint8)
        results = compare_numpy_morphology(mask, np.ones((3, 3), np.uint8))
        self.assertTrue(results["erosion"]["equal"])
        self.assertTrue(results["dilation"]["equal"])

    def test_hole_filling_and_small_component_removal_by_hand(self):
        ring = np.zeros((5, 5), dtype=np.uint8)
        ring[1:4, 1:4] = np.array(
            [[1, 1, 1], [1, 0, 1], [1, 1, 1]], dtype=np.uint8
        )
        filled = fill_binary_holes(ring)
        self.assertEqual(int(filled[2, 2]), 1)
        with_noise = np.zeros((5, 5), dtype=np.uint8)
        with_noise[0, 0] = 1
        with_noise[3, 3:5] = 1
        cleaned = remove_small_components(with_noise, min_area=2)
        self.assertEqual(int(cleaned[0, 0]), 0)
        self.assertEqual(int(cleaned[3, 3]), 1)

    def test_rle_is_lossless_and_handles_constant_masks(self):
        for mask in (
            np.zeros((8, 9), dtype=np.uint8),
            np.ones((8, 9), dtype=np.uint8),
            (np.indices((8, 9)).sum(axis=0) % 2).astype(np.uint8),
        ):
            np.testing.assert_array_equal(rle_decode(rle_encode(mask)), mask)


if __name__ == "__main__":
    unittest.main()
