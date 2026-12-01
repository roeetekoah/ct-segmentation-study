"""segment_lungs with a fake TotalSegmentator: union, cleanup, file output, return codes."""
from pathlib import Path
import sys
import tempfile
import types
import unittest
from unittest.mock import patch

import nibabel as nib
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

# Replace the model with a stub before lung_segmentation imports it.
FAKE = {'labels': None, 'affine': None}


def fake_totalsegmentator(input, **kwargs):
    affine = FAKE['affine'] if FAKE['affine'] is not None else input.affine
    return nib.Nifti1Image(FAKE['labels'], affine)


api = types.ModuleType('totalsegmentator.python_api')
api.totalsegmentator = fake_totalsegmentator
from lung_segmentation import NO_CLEANUP, LungCleanup, clean_lung_mask, segment_lungs  # noqa: E402

SHAPE = (20, 20, 12)
AFFINE = np.diag([-3.0, 3.0, 3.0, 1.0])  # 27 mm3 voxels: 0.027 ml each


class LungSegmentationChecks(unittest.TestCase):
    def setUp(self):
        fake_modules = {'torch': types.SimpleNamespace(cuda=types.SimpleNamespace(is_available=lambda: False)),
                        'totalsegmentator': types.ModuleType('totalsegmentator'),
                        'totalsegmentator.python_api': api}
        modules = patch.dict(sys.modules, fake_modules)
        modules.start()
        self.addCleanup(modules.stop)
        scratch = tempfile.TemporaryDirectory()
        self.addCleanup(scratch.cleanup)
        self.folder = Path(scratch.name)
        self.ct = self.folder / 'Toy_CT.nii.gz'
        nib.save(nib.Nifti1Image(np.zeros(SHAPE, np.int16), AFFINE), self.ct)
        FAKE['labels'] = np.zeros(SHAPE, np.uint8)
        FAKE['affine'] = None
        self.output = self.folder / 'out' / 'Toy_CT_LungSegmentation.nii.gz'

    def load_output(self):
        image = nib.load(self.output)
        return image, np.asarray(image.dataobj)

    def test_union_keeps_only_lobe_labels(self):
        FAKE['labels'][2:6, 2:6, 2:6] = 10   # left upper lobe
        FAKE['labels'][2:6, 8:12, 2:6] = 14  # right lower lobe
        FAKE['labels'][15, 15, 8] = 50       # some other organ
        self.assertEqual(segment_lungs(self.ct, output_dir=self.output.parent, cleanup=NO_CLEANUP), 1)
        image, mask = self.load_output()
        self.assertEqual(mask.dtype, np.uint8)
        self.assertEqual(set(np.unique(mask)), {0, 1})
        self.assertEqual(mask.sum(), 2 * 4 ** 3)
        self.assertEqual(mask[15, 15, 8], 0)
        np.testing.assert_allclose(image.affine, AFFINE)

    def test_default_cleanup_removes_speck_and_fills_hole(self):
        FAKE['labels'][2:16, 2:16, 1:11] = 12  # 1960 voxels = 52.9 ml
        FAKE['labels'][8, 8, 5] = 0            # enclosed hole
        FAKE['labels'][18, 18, 10] = 13        # isolated speck, 0.027 ml
        self.assertEqual(segment_lungs(self.ct, output_dir=self.output.parent), 1)
        _, mask = self.load_output()
        self.assertEqual(mask[8, 8, 5], 1)
        self.assertEqual(mask[18, 18, 10], 0)

    def test_returns_0_on_missing_file(self):
        self.assertEqual(segment_lungs(self.folder / 'missing.nii.gz'), 0)

    def test_returns_0_when_no_lung_found(self):
        FAKE['labels'][5, 5, 5] = 50
        self.assertEqual(segment_lungs(self.ct, output_dir=self.output.parent), 0)
        self.assertFalse(self.output.exists())

    def test_returns_0_when_model_output_is_off_grid(self):
        FAKE['labels'][2:6, 2:6, 2:6] = 10
        FAKE['affine'] = np.diag([3.0, 3.0, 3.0, 1.0])  # flipped x axis
        self.assertEqual(segment_lungs(self.ct, output_dir=self.output.parent), 0)

    def test_no_cleanup_changes_nothing(self):
        mask = np.zeros(SHAPE, bool)
        mask[3, 3, 3] = True
        cleaned, changes = clean_lung_mask(mask, (3.0, 3.0, 3.0), NO_CLEANUP)
        np.testing.assert_array_equal(cleaned, mask)
        self.assertEqual(changes, {})

    def test_change_report_per_step(self):
        mask = np.zeros(SHAPE, bool)
        mask[2:16, 2:16, 1:11] = True
        mask[18, 18, 10] = True
        _, changes = clean_lung_mask(mask, (3.0, 3.0, 3.0), LungCleanup())
        self.assertEqual(list(changes), ['remove_small_components', 'fill_holes'])
        self.assertAlmostEqual(changes['remove_small_components'][1], 0.027)


if __name__ == '__main__':
    unittest.main()
