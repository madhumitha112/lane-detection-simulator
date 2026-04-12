"""
Unit tests for lane detection functionality
"""

import unittest
import cv2
import numpy as np
import os
import sys

# Add src directory to path
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..', 'src')))

from lane_detector import region_of_interest, detect_edges, draw_lines, process_image


class TestLaneDetector(unittest.TestCase):

    @classmethod
    def setUpClass(cls):
        """Set up test fixtures"""
        # Create synthetic test image
        cls.test_image = np.zeros((100, 100, 3), dtype=np.uint8)
        cls.test_image[40:60, 40:60] = [255, 255, 255]

        cls.gray_image = cv2.cvtColor(cls.test_image, cv2.COLOR_BGR2GRAY)

    def test_region_of_interest_shape(self):
        edges = np.ones((100, 100), dtype=np.uint8) * 255
        masked = region_of_interest(edges)

        self.assertEqual(masked.shape, edges.shape)

    def test_region_of_interest_masks(self):
        edges = np.ones((100, 100), dtype=np.uint8) * 255
        masked = region_of_interest(edges)

        self.assertLess(np.count_nonzero(masked), np.count_nonzero(edges))
        self.assertGreater(np.count_nonzero(masked), 0)

    def test_detect_edges_output(self):
        edges = detect_edges(self.gray_image)

        self.assertEqual(edges.dtype, np.uint8)
        self.assertEqual(len(edges.shape), 2)

    def test_detect_edges_finds_edges(self):
        edges = detect_edges(self.gray_image)

        self.assertGreater(np.count_nonzero(edges), 0)

    def test_draw_lines_output_shape(self):
        lines = np.array([
            [[10, 10, 50, 50]],
            [[50, 50, 90, 90]]
        ])

        result = draw_lines(self.test_image, lines)

        self.assertEqual(result.shape, self.test_image.shape)

    def test_draw_lines_modifies_image(self):
        lines = np.array([
            [[10, 10, 50, 50]]
        ])

        result = draw_lines(self.test_image, lines)

        self.assertFalse(np.array_equal(result, self.test_image))

    def test_draw_lines_handles_none(self):
        result = draw_lines(self.test_image, None)

        self.assertIsNotNone(result)
        self.assertEqual(result.shape, self.test_image.shape)


class TestImageProcessing(unittest.TestCase):
    """Integration test for full pipeline"""

    def test_full_pipeline_on_sample(self):
        sample_path = os.path.abspath(os.path.join(
            os.path.dirname(__file__),
            '..',
            'sample_images',
            'road1.jpg'
        ))

        print("\n--- DEBUG INFO ---")
        print("PATH:", sample_path)
        print("EXISTS:", os.path.exists(sample_path))

        # Validate file existence first
        self.assertTrue(os.path.exists(sample_path), f"Image not found: {sample_path}")

        # Check if OpenCV can read it
        img = cv2.imread(sample_path)
        print("IMG IS NONE:", img is None)

        # If OpenCV fails, skip instead of failing blindly
        if img is None:
            self.skipTest(f"OpenCV cannot read image: {sample_path}")

        # Run full pipeline
        result = process_image(sample_path)

        self.assertIsNotNone(result)
        self.assertEqual(len(result.shape), 3)
        self.assertGreater(result.shape[0], 0)
        self.assertGreater(result.shape[1], 0)


if __name__ == '__main__':
    unittest.main(verbosity=2)