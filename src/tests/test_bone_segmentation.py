"""Synthetic checks for the skeleton pipeline: post-processing behaviour, the threshold finder, error handling."""
from pathlib import Path
import sys
import tempfile
import unittest

import nibabel as nib
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from bone_segmentation import (NO_DIP_I_MIN, clean_skeleton_mask, local_minima, segment_skeleton,
                               skeleton_th_finder)

ISO = (1.0, 1.0, 1.0)


def threshold(ct, i_min=200):
    return (ct >= i_min) & (ct <= 1300)


class SkeletonCleanupChecks(unittest.TestCase):
    def test_keeps_bone_drops_contrast_and_soft_tissue(self):
        """A 'bone' (1000 HU shell, 150 HU marrow), a contrast blob without a shell (400 HU) and a soft-tissue
        piece (250 HU) far from any dense voxel."""
        ct = np.zeros((60, 60, 20), np.float32)
        ct[10:30, 10:30, 2:18] = 1000.0
        ct[12:28, 12:28, 2:18] = 150.0     # marrow, open at both ends like a long bone
        ct[40:50, 40:50, 5:15] = 400.0     # bowel contrast
        ct[40:50, 5:15, 5:15] = 250.0      # enhanced soft tissue
        mask, changes = clean_skeleton_mask(threshold(ct), ct, ISO)
        self.assertTrue(mask[11, 11, 10])       # cortical shell kept
        self.assertTrue(mask[20, 20, 10])       # marrow below the threshold grown back and filled
        self.assertFalse(mask[45, 45, 10])      # contrast blob dropped (no dense core)
        self.assertFalse(mask[45, 10, 10])      # soft tissue dropped (distance gating)
        self.assertGreater(changes["distance_gating"][1], 0)
        self.assertGreater(changes["intensity_filtering"][1], 0)

    def test_growth_cannot_glue_contrast_to_bone(self):
        """A thick contrast blob 3 mm from the bone, with 120 HU tissue in between: growing first would join it to
        the bone; filtering components before growing removes it."""
        ct = np.zeros((50, 30, 16), np.float32)
        ct[2:16, 2:28, :] = 1000.0                       # bone
        ct[16:19, 2:28, :] = 120.0                       # soft tissue above 100 HU between them
        ct[19:33, 8:22, 2:14] = 450.0                    # contrast blob, 12 mm thick
        mask, _ = clean_skeleton_mask(threshold(ct), ct, ISO)
        self.assertTrue(mask[8, 15, 8])
        self.assertFalse(mask[26, 15, 8])

    def test_keeps_small_thin_fragment(self):
        """A rib fragment with a thin shell (p95 below 800 HU), 2 voxels from the bone, survives."""
        ct = np.zeros((40, 30, 12), np.float32)
        ct[2:20, 2:28, :] = 1000.0
        ct[22:24, 2:28, 4:6] = 500.0                     # 2 mm thick fragment
        mask, _ = clean_skeleton_mask(threshold(ct), ct, ISO)
        self.assertTrue(mask[22, 15, 5])

    def test_closing_does_not_bridge_slices(self):
        """Two 'vertebrae' one empty slice apart (a 'disc'): the flat closing must not join them."""
        ct = np.zeros((30, 30, 9), np.float32)
        ct[5:25, 5:25, 1:4] = 1000.0
        ct[5:25, 5:25, 5:8] = 1000.0
        mask, _ = clean_skeleton_mask(threshold(ct), ct, ISO)
        self.assertFalse(mask[:, :, 4].any())
        self.assertEqual(int(mask[15, 15, 2]) + int(mask[15, 15, 6]), 1)


class ThresholdFinderChecks(unittest.TestCase):
    def test_local_minima(self):
        self.assertEqual(local_minima([5, 3, 4, 2, 2, 6]), [1, 3])
        self.assertEqual(local_minima([5, 4, 3, 2]), [])

    def test_fallback_without_dip(self):
        """A single bone block gives one component at every threshold: no dip, so the fallback is used."""
        ct = np.zeros((12, 12, 8), np.int16)
        ct[3:9, 3:9, 2:6] = 1000
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "scan_CT.nii.gz"
            nib.save(nib.Nifti1Image(ct, np.eye(4)), path)
            self.assertEqual(skeleton_th_finder(path, output_dir=tmp), NO_DIP_I_MIN)
            self.assertTrue((Path(tmp) / "scan_CT_th_sweep.csv").exists())

    def test_segment_skeleton_returns_minus_one_on_missing_file(self):
        with tempfile.TemporaryDirectory() as tmp:
            self.assertEqual(segment_skeleton(Path(tmp) / "missing_CT.nii.gz", output_dir=tmp), -1)


if __name__ == "__main__":
    unittest.main()
