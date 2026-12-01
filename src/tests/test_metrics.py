"""Synthetic checks for the scoring metrics."""
from pathlib import Path
import sys
import unittest

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from metrics import SCORING_LABELS, Evaluator


def cube():
    ref = np.zeros((30, 30, 30), bool)
    ref[10:20, 10:20, 10:20] = True
    return ref


class MetricChecks(unittest.TestCase):
    def test_identical_mask_is_perfect(self):
        ref = cube()
        s = Evaluator(ref, (1.0, 1.0, 1.0), np.zeros(ref.shape, np.uint8)).score(ref.copy())
        self.assertEqual((s["dice"], s["precision"], s["recall"], s["assd_mm"], s["hd95_mm"], s["pieces"]), (1.0, 1.0, 1.0, 0.0, 0.0, 1))

    def test_shifted_mask(self):
        ref = cube()
        s = Evaluator(ref, (1.0, 1.0, 1.0), np.zeros(ref.shape, np.uint8)).score(np.roll(ref, 2, axis=0))
        self.assertAlmostEqual(s["dice"], 0.8)
        self.assertEqual(s["hd95_mm"], 2.0)
        self.assertEqual(s["volume_ratio"], 1.0)

    def test_error_types_and_rib_recall(self):
        ref = cube()
        labels = np.zeros(ref.shape, np.uint8)
        labels[22:28, 22:28, 22:28] = SCORING_LABELS["heart"]   # 216 voxels = 0.216 ml
        labels[10:20, 10:12, 10:20] = SCORING_LABELS["rib_left_1"]  # a 'rib' along one face of the bone
        mask = ref.copy()
        mask[22:28, 22:28, 22:28] = True        # the heart kept
        mask[10:20, 10:12, 10:20] = False       # the rib's own voxels missed
        s = Evaluator(ref, (1.0, 1.0, 1.0), labels).score(mask)
        self.assertEqual(s["errors_ml"]["heart_aorta"], 0.2)
        # Reference rib = bone within 2 mm of the rib label: y 10-13 (400 voxels); found: y 12-13 (200).
        self.assertEqual(s["rib_recall"], 0.5)


if __name__ == '__main__':
    unittest.main()
