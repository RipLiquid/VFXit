import unittest

import numpy as np

from background_model import BackgroundModel
from person_tracker import Detection, PoseResult, TargetSelector, refine_silhouette


def detection(index, x, outfit, width=0.18):
    mask = np.zeros((100, 100), dtype=np.uint8)
    left = round((x - width / 2) * 100)
    right = round((x + width / 2) * 100)
    mask[20:80, max(0, left):min(100, right)] = 255
    histogram = np.zeros(12, dtype=np.float32)
    histogram[outfit] = 1.0
    return Detection(index, (x, 0.5), (x - width / 2, 0.2, width, 0.6), histogram, mask, PoseResult([]))


class TargetSelectionTests(unittest.TestCase):
    def test_selection_is_explicit_and_survives_detection_reordering(self):
        selector = TargetSelector()
        center = detection(1, 0.46, 0)
        right = detection(2, 0.78, 1)
        self.assertIs(selector.update([center, right], 1.0), center)
        self.assertTrue(selector.cycle())
        self.assertIs(selector.selected, right)
        self.assertTrue(selector.lock(1.0))
        self.assertFalse(selector.cycle())
        moved_right = detection(1, 0.72, 1)
        moved_center = detection(2, 0.43, 0)
        self.assertIs(selector.update([moved_right, moved_center], 1.1), moved_right)
        mask = selector.selected_mask()
        self.assertEqual(mask[50, 72], 255)
        self.assertEqual(mask[50, 43], 0)

    def test_lock_never_falls_back_to_a_different_person_after_loss(self):
        selector = TargetSelector()
        target = detection(1, 0.48, 0)
        selector.update([target], 1.0)
        selector.lock(1.0)
        replacement = detection(1, 0.48, 1)
        self.assertIsNone(selector.update([replacement], 1.3))
        self.assertIsNone(selector.update([replacement], 1.8))
        self.assertTrue(selector.lost)
        self.assertIsNone(selector.update([target], 1.9))
        selector.unlock()
        self.assertIs(selector.update([target], 2.0), target)

    def test_identical_candidates_at_a_crossing_require_reselection(self):
        selector = TargetSelector()
        selector.update([detection(1, 0.5, 0)], 1.0)
        selector.lock(1.0)
        self.assertIsNone(selector.update([detection(1, 0.49, 0), detection(2, 0.51, 0)], 1.1))
        self.assertTrue(selector.lost)

    def test_overlapping_person_is_excluded_from_target_mask(self):
        selector = TargetSelector()
        target = detection(1, 0.5, 0, width=0.22)
        other = detection(2, 0.7, 1, width=0.22)
        selector.update([target, other], 1.0)
        selector.lock(1.0)
        mask = selector.selected_mask()
        self.assertEqual(mask[50, 50], 255)
        self.assertEqual(mask[50, 60], 0)
        self.assertEqual(mask[50, 70], 0)


class SilhouetteTests(unittest.TestCase):
    def test_refinement_keeps_person_and_closes_pinholes_without_filling_large_gaps(self):
        confidence = np.zeros((80, 100), dtype=np.float32)
        confidence[20:60, 20:40] = 1.0
        confidence[40, 30] = 0.0
        confidence[20:60, 60:80] = 1.0
        guide = (confidence * 255).astype(np.uint8)
        mask = refine_silhouette(confidence, guide)
        self.assertEqual(mask[30, 30], 255)
        self.assertGreater(mask[40, 30], 200)
        self.assertEqual(mask[40, 50], 0)
        self.assertGreater(mask[40, 40], 0)


class BackgroundTests(unittest.TestCase):
    def test_refresh_learns_exposed_stable_pixels_but_never_person_pixels(self):
        plate = BackgroundModel(refresh_interval=0)
        initial = np.full((100, 100, 3), 30, dtype=np.uint8)
        plate.capture(initial)
        image = initial.copy()
        image[10:24, 10:24] = 180  # real room change
        image[50:75, 50:75] = 220  # first person
        image[50:75, 10:25] = 200  # second person
        people = np.zeros((100, 100), dtype=np.uint8)
        people[50:75, 50:75] = 255
        people[50:75, 10:25] = 255
        for _ in range(15):
            plate.refresh(image, people)
        self.assertGreater(int(plate.image[17, 17, 0]), 150)
        self.assertEqual(int(plate.image[60, 60, 0]), 30)
        self.assertEqual(int(plate.image[60, 17, 0]), 30)
        self.assertEqual(int(initial[17, 17, 0]), 30)

    def test_recent_masks_and_invalid_results_prevent_false_learning(self):
        plate = BackgroundModel(refresh_interval=0)
        initial = np.zeros((100, 100, 3), dtype=np.uint8)
        plate.capture(initial)
        image = initial.copy()
        image[30:60, 30:60] = 200
        mask = np.zeros((100, 100), dtype=np.uint8)
        mask[30:60, 30:60] = 255
        plate.refresh(image, mask)
        for _ in range(3):
            plate.refresh(image, np.zeros_like(mask))
        for _ in range(6):
            self.assertIsNone(plate.refresh(image, None))
        self.assertEqual(int(plate.image[45, 45, 0]), 0)
        self.assertIsNone(plate.refresh(image[:40], mask))


if __name__ == '__main__':
    unittest.main()
