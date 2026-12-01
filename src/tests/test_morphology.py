"""Synthetic checks for the morphology in physical units."""
from pathlib import Path
import sys
import unittest

import numpy as np
from scipy import ndimage as ndi

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import morphology

SPACING = (1.0, 1.0, 5.0)  # thick slices, like Case4


class MorphologyChecks(unittest.TestCase):
    def test_ellipsoid_respects_spacing(self):
        ball = morphology.ellipsoid(2.0, SPACING)
        self.assertEqual(ball.shape, (5, 5, 1))  # 2 mm reaches 2 voxels in-plane, none in z
        self.assertTrue(ball[2, 2, 0] and ball[0, 2, 0] and not ball[0, 0, 0])
        self.assertEqual(morphology.ellipsoid(5.0, SPACING).shape, (11, 11, 3))

    def test_remove_small_components(self):
        mask = np.zeros((20, 20, 4), bool)
        mask[2:12, 2:12, :] = True  # 400 voxels = 2 ml
        mask[16, 16, 1] = True      # one-voxel speck = 0.005 ml
        cleaned = morphology.remove_small_components(mask, SPACING, 1.0)
        self.assertFalse(cleaned[16, 16, 1])
        np.testing.assert_array_equal(cleaned[2:12, 2:12, :], True)
        self.assertEqual(cleaned.sum(), 400)

    def test_fill_holes_enclosed_only(self):
        mask = np.zeros((30, 30, 5), bool)
        mask[1:29, 1:29, :] = True
        mask[5, 5, 2] = False          # small cavity: 0.005 ml
        mask[10:20, 10:20, 1:4] = False  # large cavity: 1.5 ml
        mask[22:29, 14, 2] = False       # notch open to the outside: not a hole
        filled = morphology.fill_holes(mask)
        self.assertTrue(filled[5, 5, 2] and filled[15, 15, 2])  # both cavities filled, whatever their size
        self.assertFalse(filled[25, 14, 2])

    def test_fill_holes_2d_fills_a_ring_open_in_3d(self):
        """A 'vertebra': a ring of bone in every slice, its inside open at the top and bottom ('discs')."""
        mask = np.zeros((20, 20, 6), bool)
        mask[5:15, 5:15, :] = True
        mask[8:12, 8:12, :] = False             # the marrow, open through all slices
        self.assertFalse(morphology.fill_holes(mask)[10, 10, 3])     # 3D: not sealed, not filled
        self.assertTrue(morphology.fill_holes_2d(mask)[10, 10, 3])   # slice by slice: filled
        self.assertFalse(morphology.fill_holes_2d(mask)[2, 2, 3])    # outside stays empty

    def test_close_bridges_gap(self):
        mask = np.zeros((20, 20, 3), bool)
        mask[2:9, 2:18, :] = True
        mask[10:18, 2:18, :] = True  # one-voxel gap at row 9
        closed = morphology.close(mask, SPACING, 1.0)
        self.assertTrue(closed[9, 3:17, :].all())  # interior closed; the open ends stay notched
        self.assertFalse(closed[9, 2, 1] or closed[9, 17, 1])

    def test_close_keeps_edge_slices(self):
        mask = np.zeros((10, 10, 2), bool)
        mask[2:8, 2:8, :] = True  # touches the first and last slice of the volume
        np.testing.assert_array_equal(morphology.close(mask, SPACING, 6.0), mask)

    def test_close_matches_structuring_element_closing(self):
        """The distance-transform closing equals binary_closing with the ellipsoid element (padded)."""
        rng = np.random.default_rng(0)
        for spacing, radius in [((1.0, 1.0, 5.0), 1.0), ((0.7, 0.7, 1.5), 2.0),
                                ((0.676, 0.676, 5.0), 3.0), ((0.8, 0.8, 0.8), 2.4)]:
            mask = ndi.binary_dilation(rng.random((24, 24, 12)) > 0.93)
            ball = morphology.ellipsoid(radius, spacing)
            reach = np.array(ball.shape) // 2
            padded = np.pad(mask, [(r, r) for r in reach])
            expected = ndi.binary_closing(padded, structure=ball)
            expected = expected[tuple(slice(r, r + n) for r, n in zip(reach, mask.shape))]
            np.testing.assert_array_equal(morphology.close(mask, spacing, radius), expected)

    def test_close_cropped_matches_whole_array(self):
        """An object far from the array border: the bounding-box shortcut gives the full result."""
        rng = np.random.default_rng(1)
        mask = np.zeros((60, 60, 30), bool)
        mask[20:35, 25:40, 10:18] = ndi.binary_dilation(rng.random((15, 15, 8)) > 0.9)
        spacing, radius = (0.8, 0.8, 1.0), 2.4
        ball = morphology.ellipsoid(radius, spacing)
        np.testing.assert_array_equal(morphology.close(mask, spacing, radius), ndi.binary_closing(mask, structure=ball))

    def test_per_axis_close_matches_structuring_element(self):
        rng = np.random.default_rng(2)
        mask = ndi.binary_dilation(rng.random((24, 24, 16)) > 0.93)
        spacing, radii = (0.8, 0.8, 1.0), (3.2, 3.2, 0.8)
        ball = morphology.ellipsoid(radii, spacing)
        self.assertEqual(ball.shape[2], 1)  # 0.8 mm across 1 mm slices: no reach to the next slice
        reach = np.array(ball.shape) // 2
        padded = np.pad(mask, [(r, r) for r in reach])
        expected = ndi.binary_closing(padded, structure=ball)[tuple(slice(r, r + n) for r, n in zip(reach, mask.shape))]
        np.testing.assert_array_equal(morphology.close(mask, spacing, radii), expected)

    def test_flat_disc_stays_inside_slices(self):
        mask = np.zeros((20, 20, 5), bool)
        mask[5:15, 5:15, 1] = True
        mask[5:15, 5:15, 3] = True    # two slabs with an empty slice between them
        closed = morphology.close(mask, (1.0, 1.0, 1.0), morphology.flat_disc(4.0, (1.0, 1.0, 1.0)))
        self.assertFalse(closed[10, 10, 2])  # a 4 mm ball would bridge them; the flat disc must not

    def test_closing_cannot_seal_a_gap_in_a_straight_wall(self):
        """Why coarse hole filling exists: a ball outside the wall touches the gap without touching bone."""
        mask = np.zeros((40, 40, 1), bool)
        mask[20, 5:35, 0] = True
        mask[20, 18:22, 0] = False          # 4 mm gap, far narrower than the 2 x 6 mm ball
        self.assertFalse(morphology.close(mask, (1.0, 1.0, 1.0), 6.0)[20, 20, 0])

    def test_fill_holes_coarse(self):
        """A small bone ring with a gap gets its inside filled; its outside does not grow; a big ring
        (a body cavity) is left alone."""
        mask = np.zeros((60, 60, 3), bool)
        mask[5:17, 5:17, :] = True
        mask[6:16, 6:16, :] = False         # small ring, inside 10 x 10 = 100 mm^2
        mask[16, 9:13, :] = False           # 4 mm gap in its wall
        mask[20:56, 20:56, :] = True
        mask[21:55, 21:55, :] = False       # big ring, inside 34 x 34 mm
        mask[55, 30:34, :] = False          # 4 mm gap
        self.assertFalse(morphology.fill_holes_2d(mask)[10, 10, 1])   # plain filling: open ring stays empty
        filled = morphology.fill_holes_coarse(mask, (1.0, 1.0, 1.0), 3.0, 200.0)
        self.assertTrue(filled[6:16, 6:16, :].all())    # whole inside of the small ring filled
        self.assertFalse(filled[17:, 5:17, :].any())    # nothing added outside it
        self.assertFalse(filled[38, 38, 1])             # big cavity above the cap left alone
        np.testing.assert_array_equal(filled[:, :, 0], filled[:, :, 2])

    def test_filter_components_by_percentile(self):
        values = np.zeros((30, 30, 10), np.float32)
        mask = np.zeros(values.shape, bool)
        mask[2:12, 2:12, :] = True; values[2:12, 2:12, :] = 300; values[2:12, 2, :] = 1200   # main skeleton piece
        mask[20:24, 2:6, :] = True; values[20:24, 2:6, :] = 400; values[20:24, 2, :] = 1100   # rib piece with a shell
        mask[20:28, 20:28, :] = True; values[20:28, 20:28, :] = 500                            # bowel contrast: no shell
        kept = morphology.filter_components_by_percentile(mask, values, (1.0, 1.0, 1.0), 800)
        self.assertTrue(kept[5, 5, 5] and kept[21, 3, 5])
        self.assertFalse(kept[24, 24, 5])

    def test_percentile_filter_keeps_small_thin_pieces(self):
        """A thin rib fragment with a weak shell is kept when protected; a thick contrast blob is still dropped."""
        values = np.zeros((40, 40, 12), np.float32)
        mask = np.zeros(values.shape, bool)
        mask[2:20, 2:20, :] = True; values[2:20, 2:20, :] = 1000                 # main skeleton piece
        mask[25:27, 2:20, 4:6] = True; values[25:27, 2:20, 4:6] = 500           # rib fragment: 2 mm thick, no hard shell
        mask[24:38, 24:38, :] = True; values[24:38, 24:38, :] = 450             # contrast blob: 14 mm thick
        plain = morphology.filter_components_by_percentile(mask, values, (1.0, 1.0, 1.0), 800)
        guarded = morphology.filter_components_by_percentile(mask, values, (1.0, 1.0, 1.0), 800, (15.0, 8.0))
        self.assertFalse(plain[26, 10, 5])       # dropped without protection
        self.assertTrue(guarded[26, 10, 5])      # kept with it
        self.assertFalse(guarded[30, 30, 6])     # the thick blob is dropped either way

    def test_change_ml(self):
        old = np.zeros((4, 4, 2), bool)
        new = old.copy()
        new[0, 0, 0] = True
        self.assertEqual(morphology.change_ml(old, new, SPACING), (0.005, 0.0))


if __name__ == '__main__':
    unittest.main()
