"""Binary-mask morphology in physical units (millimetres, millilitres) on anisotropic 3D grids.

Only the operations used by the final lung and skeleton pipelines. Distances are Euclidean distance transforms
with the voxel spacing, so every size means the same physical size on 0.7 mm and 5 mm slices.
"""
import numpy as np
from scipy import ndimage as ndi

MM3_PER_ML = 1000
DIST_EPS = 1e-9          # a voxel exactly at the radius counts as inside it
CONNECTIVITY_3D = np.ones((3, 3, 3), bool)   # 26-connectivity: face, edge and corner neighbours
HOLE_REACH = 1.5         # coarse hole filling: add voxels within this many radii of a filled hole (> sqrt 2)


def voxel_ml(spacing):
    """Volume of one voxel in ml; spacing = voxel size in mm per axis."""
    return float(np.prod(spacing)) / MM3_PER_ML


def change_ml(old, new, spacing):
    """(added_ml, removed_ml) going from mask old to mask new."""
    ml = voxel_ml(spacing)
    return float((new & ~old).sum() * ml), float((old & ~new).sum() * ml)


def per_axis(radius_mm):
    """A radius given once (a ball) or per array axis (an ellipsoid); all must be positive."""
    radii = np.broadcast_to(np.asarray(radius_mm, float), (3,))
    if np.any(radii <= 0):
        raise ValueError(f"Radii must be positive, got {radii.tolist()}")
    return radii


def reach_voxels(radius_mm, spacing):
    """Whole voxels a radius reaches along each axis."""
    return [int(np.floor(r / s + DIST_EPS)) for r, s in zip(per_axis(radius_mm), spacing)]


def ellipsoid(radius_mm, spacing):
    """Structuring element: voxel offsets within the radius in mm (a ball in mm is an ellipsoid in voxels)."""
    radii = per_axis(radius_mm)
    offsets = np.meshgrid(*(np.arange(-r, r + 1) for r in reach_voxels(radii, spacing)), indexing="ij")
    return sum((o * s / r) ** 2 for o, s, r in zip(offsets, spacing, radii)) <= 1 + DIST_EPS


def flat_disc(radius_mm, spacing, slice_fraction=0.8, slice_axis=2):
    """Per-axis radii of an in-slice structuring element: radius_mm within the slice, a fraction (< 1) of the
    slice thickness across slices, so it never reaches the next slice."""
    radii = [float(radius_mm)] * 3
    radii[slice_axis] = slice_fraction * float(spacing[slice_axis])
    return tuple(radii)


def remove_small_components(mask, spacing, min_ml):
    """Connected-component filtering by size: drop 26-connected components smaller than min_ml."""
    labels, _ = ndi.label(mask, structure=CONNECTIVITY_3D)
    keep = np.bincount(labels.ravel()) * voxel_ml(spacing) >= min_ml
    keep[0] = False
    return keep[labels]


def keep_largest_component(mask):
    """The largest 26-connected component; raises on an empty mask."""
    labels, n = ndi.label(mask, structure=CONNECTIVITY_3D)
    if n == 0:
        raise ValueError("Mask is empty: no component to keep")
    sizes = np.bincount(labels.ravel())
    sizes[0] = 0
    return labels == np.argmax(sizes)


def filter_components_by_percentile(mask, values, spacing, min_p95, keep_small=None):
    """Connected-component filtering by intensity: keep the largest component, and every other component whose
    95th-percentile value reaches min_p95 (bone contains a dense cortical shell; contrast in bowel or vessels does
    not). keep_small=(max_ml, max_thickness_mm): a failing component is kept anyway if it is no larger and no thicker
    than that (a rib fragment with a thin shell); thickness = twice the largest inscribed distance."""
    labels, n = ndi.label(mask, structure=CONNECTIVITY_3D)
    if n <= 1:
        return mask.copy()
    ids = np.arange(1, n + 1)
    sizes = np.bincount(labels.ravel(), minlength=n + 1)
    p95 = ndi.labeled_comprehension(values, labels, ids, lambda x: np.percentile(x, 95), float, 0)
    keep = np.zeros(n + 1, bool)
    keep[1:] = p95 >= min_p95
    if keep_small is not None:
        max_ml, max_thickness_mm = keep_small
        thickness = 2 * np.asarray(ndi.maximum(ndi.distance_transform_edt(mask, sampling=spacing), labels, ids))
        keep[1:] |= (sizes[1:] * voxel_ml(spacing) <= max_ml) & (thickness <= max_thickness_mm)
    keep[np.argmax(sizes[1:]) + 1] = True
    return keep[labels]


def fill_holes(mask):
    """Fill every enclosed 3D cavity (background that cannot reach the array border)."""
    return ndi.binary_fill_holes(mask)


def fill_holes_2d(mask, axis=2):
    """Slice-wise hole filling along `axis`: a cavity only has to be enclosed within its own slice."""
    filled = mask.copy()
    for i in range(mask.shape[axis]):
        index = (slice(None),) * axis + (i,)
        filled[index] = ndi.binary_fill_holes(mask[index])
    return filled


def close(mask, spacing, radius_mm):
    """Morphological closing with a ball (or per-axis ellipsoid) of radius_mm, padded so border slices stay intact.

    Equal to ndi.binary_closing with the ellipsoid() element, computed with two Euclidean distance transforms
    (dilation: within the radius of the mask; erosion: farther than the radius from the background), with distances
    in units of the radius per axis; the work is cropped to the mask's bounding box plus the reach.
    """
    if not mask.any():
        return mask.copy()
    radii = per_axis(radius_mm)
    reach = reach_voxels(radii, spacing)
    nonzero = np.nonzero(mask)
    box = tuple(slice(max(int(i.min()) - p, 0), min(int(i.max()) + p + 1, n)) for i, p, n in zip(nonzero, reach, mask.shape))
    scaled = np.asarray(spacing, float) / radii
    padded = np.pad(mask[box], [(p, p) for p in reach])
    r = 1 + DIST_EPS
    dilated = ndi.distance_transform_edt(~padded, sampling=scaled) <= r
    closed = dilated if dilated.all() else ndi.distance_transform_edt(dilated, sampling=scaled) > r
    result = np.zeros_like(mask)
    result[box] = closed[tuple(slice(p, p + n) for p, n in zip(reach, mask[box].shape))]
    return result


def fill_holes_coarse(mask, spacing, radius_mm, max_area_mm2, axis=2):
    """Hole filling at a coarser scale, slice by slice along `axis`: dilate by radius_mm (closing gaps narrower than
    2 x radius_mm in a bone's shell), fill holes of at most max_area_mm2, erode by radius_mm, and add only the voxels
    near a filled hole (within HOLE_REACH radii), so the outer surface does not grow. A closing alone cannot do this:
    its erosion reopens a gap in a straight or convex wall before any filling. Larger holes (body cavities) stay open.
    """
    in_plane = [s for a, s in enumerate(spacing) if a != axis]
    pad = [int(np.floor(radius_mm / s + DIST_EPS)) + 1 for s in in_plane]
    scaled = np.asarray(in_plane) / radius_mm
    pixel_mm2 = in_plane[0] * in_plane[1]
    r = 1 + DIST_EPS
    out = mask.copy()
    for i in range(mask.shape[axis]):
        index = (slice(None),) * axis + (i,)
        if not mask[index].any():
            continue
        m = np.pad(mask[index], [(p, p) for p in pad])
        dilated = ndi.distance_transform_edt(~m, sampling=scaled) <= r
        holes = ndi.binary_fill_holes(dilated) & ~dilated
        labels, n = ndi.label(holes, structure=np.ones((3, 3), bool))
        if n == 0:
            continue
        small = np.bincount(labels.ravel()) * pixel_mm2 <= max_area_mm2
        small[0] = False
        if not small.any():
            continue
        filled_holes = small[labels]
        with_holes = ndi.distance_transform_edt(dilated | filled_holes, sampling=scaled) > r
        near_hole = ndi.distance_transform_edt(~filled_holes, sampling=scaled) <= HOLE_REACH
        out[index] |= (with_holes & near_hole)[pad[0]:-pad[0], pad[1]:-pad[1]]
    return out
