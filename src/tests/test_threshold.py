"""Synthetic verification only; this does not validate anatomical quality."""
from pathlib import Path
import sys
import tempfile
import unittest

import nibabel as nib
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from bone_segmentation import segmentation_by_th


class ThresholdChecks(unittest.TestCase):
    def test_scaled_boundaries_and_geometry(self):
        with tempfile.TemporaryDirectory() as folder:
            folder = Path(folder)
            values = np.array([74, 75, 76, 649, 650, 651, -1, 1000], dtype=np.int16).reshape(2, 2, 2)
            affine = np.array([[-2, 0, 0, 11], [0, 3, 0, 22], [0, 0, 4, 33], [0, 0, 0, 1.]])
            image = nib.Nifti1Image(values, affine)
            image.set_qform(affine, 1)
            image.set_sform(affine, 2)
            image.header.set_slope_inter(2, 0)
            source = folder / 'synthetic_CT.nii.gz'
            nib.save(image, source)
            self.assertEqual(segmentation_by_th(source, 150, 1300, output_dir=folder/'run'), 1)
            output = nib.load(folder/'run/synthetic_CT_seg_150_1300.nii.gz')
            np.testing.assert_array_equal(output.get_fdata(), (values >= 75) & (values <= 650))
            np.testing.assert_allclose(output.affine, affine)
            np.testing.assert_allclose(output.get_qform(), affine)
            np.testing.assert_allclose(output.get_sform(), affine)
            self.assertEqual(int(output.header['qform_code']), 1)
            self.assertEqual(int(output.header['sform_code']), 2)
            self.assertEqual(output.get_data_dtype(), np.dtype('uint8'))
            self.assertEqual(segmentation_by_th(source, 150, 1300, output_dir=folder/'run'), 1)

    def test_invalid_input_returns_0(self):
        self.assertEqual(segmentation_by_th('unused.nii.gz', 500, 150), 0)     # i_min > i_max
        self.assertEqual(segmentation_by_th('unused.nii.gz', 150.5, 1300), 0)  # not an integer
        self.assertEqual(segmentation_by_th('missing.nii.gz', 150, 1300), 0)   # no such file


if __name__ == '__main__':
    unittest.main()
