import unittest

import numpy as np

from src.common.config import L2_NORM_CLIPPING_BOUND, TOTAL_MODEL_PARAMS
from src.robustness.l2_clipping import clip_l2


class TestL2Clipping(unittest.TestCase):
    def test_zero_and_below_bound_are_unchanged(self):
        for values in ([0.0, 0.0], [0.6, 0.8], [L2_NORM_CLIPPING_BOUND, 0.0]):
            with self.subTest(values=values):
                delta = np.array(values, dtype=np.float32)
                clipped = clip_l2(delta)
                np.testing.assert_array_equal(clipped, delta)
                self.assertIsNot(clipped, delta)

    def test_clips_the_whole_vector_without_changing_direction_or_input(self):
        delta = np.array([3.0, 4.0], dtype=np.float32)
        clipped = clip_l2(delta)

        expected = delta * (L2_NORM_CLIPPING_BOUND / 5.0)
        np.testing.assert_allclose(clipped, expected)
        np.testing.assert_array_equal(delta, [3.0, 4.0])
        self.assertEqual(clipped.dtype, np.float32)
        self.assertAlmostEqual(np.linalg.norm(clipped.astype(np.float64)), L2_NORM_CLIPPING_BOUND, places=6)

    def test_clips_large_float32_values_at_the_model_dimension(self):
        delta = np.full(TOTAL_MODEL_PARAMS, np.finfo(np.float32).max, dtype=np.float32)
        clipped = clip_l2(delta)

        self.assertEqual(clipped.shape, delta.shape)
        self.assertAlmostEqual(np.linalg.norm(clipped.astype(np.float64)), L2_NORM_CLIPPING_BOUND, places=6)

    def test_rejects_nonfinite_updates(self):
        for value in (np.nan, np.inf, -np.inf):
            with self.subTest(value=value), self.assertRaises(ValueError):
                clip_l2(np.array([value], dtype=np.float32))

    def test_rejects_incompatible_shapes_and_dtype(self):
        for values in ([], [[1.0, 2.0]]):
            with self.subTest(values=values), self.assertRaises(ValueError):
                clip_l2(np.array(values, dtype=np.float32))
        with self.assertRaises(TypeError):
            clip_l2(np.array([1.0], dtype=np.float64))
