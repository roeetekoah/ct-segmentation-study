"""Skeleton segmentation by intensity thresholding (HW1, Part B).

segmentation_by_th: threshold a scan and save the mask. skeleton_th_finder (skeloten_th_finder): sweep 25 lower
thresholds, count connected components, and take the first dip of that curve. segment_skeleton (segment_skeloten):
threshold at that value and post-process to a single connected component.
"""
import csv
import logging
from dataclasses import dataclass
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import nibabel as nib
import numpy as np
from scipy import ndimage as ndi

import morphology
from nifti_tools import load_volume, nifti_stem, save_binary_mask

logger = logging.getLogger(__name__)

I_MAX = 1300                                   # above the densest bone
I_MIN_CANDIDATES = tuple(range(150, 500, 14))  # the assignment's 25 candidates: 150, 164, ..., 486
NO_DIP_I_MIN = 192   # used if the component curve has no dip: the median first dip of the other scans, rounded to a candidate


@dataclass(frozen=True)
class SkeletonCleanup:
    """Post-processing of the threshold mask (Section 4.3 of the report); sizes in HU, mm, ml and cm^2."""
    dense_hu: float = 300             # cortical-bone density: the seeds of distance gating and region growing
    gate_mm: float = 8.0              # distance gating: keep thresholded voxels within 8 mm of a dense voxel
    min_component_ml: float = 0.1     # size filtering: drop components smaller than 0.1 ml
    component_p95_hu: float = 800     # intensity filtering: drop components whose 95th percentile is below 800 HU ...
    keep_small: tuple = (15.0, 8.0)   # ... unless no larger than 15 ml and no thicker than 8 mm (rib fragments)
    grow: tuple = (100, 3.0)          # constrained region growing: add voxels >= 100 HU within 3 mm of the dense seeds
    closing_mm: float = 4.0           # anisotropic closing: 4 mm within each axial slice, never across slices
    coarse_fill: tuple = (6.0, 25.0)  # coarse hole filling: 6 mm dilation, holes of at most 25 cm^2


def axial_axis(affine):
    """Index of the array axis that runs head-feet (whose slices are axial)."""
    return next(i for i, code in enumerate(nib.aff2axcodes(affine)) if code in "SI")


def segmentation_by_th(nifti_file, i_min, i_max, *, output_dir=None):
    """Threshold voxel values (HU) inclusively; write <stem>_seg_<i_min>_<i_max>.nii.gz.

    Input: 3D .nii[.gz] scan and integer thresholds in its units. Output: binary mask on the input grid, 1 where
    i_min <= value <= i_max, saved next to the input unless output_dir is given.
    Returns 1 on success; on any error logs the reason and returns 0.
    """
    try:
        if any(isinstance(v, bool) or not isinstance(v, (int, np.integer)) for v in (i_min, i_max)):
            raise ValueError("Thresholds must be integers")
        if i_min > i_max:
            raise ValueError("i_min must be <= i_max")
        nifti_file = Path(nifti_file)
        image, values = load_volume(nifti_file)
        folder = Path(output_dir) if output_dir is not None else nifti_file.parent
        save_binary_mask(image, (values >= i_min) & (values <= i_max),
                         folder / f"{nifti_stem(nifti_file)}_seg_{i_min}_{i_max}.nii.gz")
    except Exception as error:
        logger.error("segmentation_by_th failed for %s: %s: %s", nifti_file, type(error).__name__, error)
        return 0
    return 1


def local_minima(counts):
    """Indices where the curve dips: lower than the previous value and not higher than the next."""
    return [i for i in range(1, len(counts) - 1) if counts[i] < counts[i - 1] and counts[i] <= counts[i + 1]]


def skeleton_th_finder(nifti_file, *, candidates=I_MIN_CANDIDATES, which_minimum=1, output_dir=None):
    """Sweep i_min, count 26-connected components per threshold, and return the first (or second) dip.

    Input: 3D CT .nii[.gz] in HU. Output: the chosen i_min; saves the 25 threshold masks (segmentation_by_th),
    <stem>_th_sweep.csv (i_min, components) and <stem>_th_sweep.png. Without the requested dip it returns
    NO_DIP_I_MIN. Raises if a threshold run fails.
    """
    nifti_file = Path(nifti_file)
    stem = nifti_stem(nifti_file)
    folder = Path(output_dir) if output_dir is not None else nifti_file.parent
    counts = []
    for i_min in candidates:
        if segmentation_by_th(nifti_file, i_min, I_MAX, output_dir=folder) != 1:
            raise RuntimeError(f"segmentation_by_th failed at i_min={i_min}")
        mask = np.asarray(nib.load(folder / f"{stem}_seg_{i_min}_{I_MAX}.nii.gz").dataobj).astype(bool)
        counts.append(int(ndi.label(mask, structure=morphology.CONNECTIVITY_3D)[1]))
        logger.info("%s: i_min %d -> %d components", stem, i_min, counts[-1])
    with (folder / f"{stem}_th_sweep.csv").open("w", newline="", encoding="utf-8") as f:
        csv.writer(f).writerows([("i_min", "components"), *zip(candidates, counts)])
    dips = local_minima(counts)
    if len(dips) >= which_minimum:
        chosen = candidates[dips[which_minimum - 1]]
    else:
        chosen = NO_DIP_I_MIN
        logger.warning("%s: %d dips, dip %d requested; using %d HU", stem, len(dips), which_minimum, chosen)
    plot_sweep(stem, candidates, counts, dips, chosen, folder / f"{stem}_th_sweep.png")
    return chosen


def plot_sweep(stem, candidates, counts, dips, chosen, output):
    """Components against i_min, with every dip and the chosen threshold marked."""
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.plot(candidates, counts, marker="o", color="0.3")
    ax.scatter([candidates[i] for i in dips], [counts[i] for i in dips], color="tab:orange", zorder=3, label="dips")
    ax.axvline(chosen, color="tab:red", linestyle="--", label=f"chosen i_min = {chosen}")
    ax.set_xlabel("i_min (HU), i_max = 1300")
    ax.set_ylabel("connected components (26-connectivity)")
    ax.set_title(f"{stem}: components per lower threshold")
    ax.legend()
    fig.tight_layout()
    fig.savefig(output, dpi=100)
    plt.close(fig)


def clean_skeleton_mask(mask, values, spacing, slice_axis=2, cleanup=SkeletonCleanup()):
    """Post-process a threshold mask to a single connected skeleton; return (mask, {step: (added_ml, removed_ml)}).

    Inputs: boolean threshold mask; CT values (HU) and voxel spacing (mm) of the same grid; the axial axis.
    Steps: distance gating, size filtering, intensity filtering of components, constrained region growing,
    size filtering, anisotropic closing, slice-wise hole filling, coarse hole filling, largest component.
    Components are filtered before growing, so growth cannot connect contrast-filled bowel to the skeleton.
    """
    c = cleanup
    seeds = (values >= c.dense_hu) & (values <= I_MAX)
    low_hu, grow_mm = c.grow
    radius_mm, max_cm2 = c.coarse_fill

    def gate(m):
        return m & (ndi.distance_transform_edt(~seeds, sampling=spacing) <= c.gate_mm)

    def grow(m):
        near_seed = ndi.distance_transform_edt(~(m & seeds), sampling=spacing) <= grow_mm
        return m | ((values >= low_hu) & (values <= I_MAX) & near_seed)

    steps = [
        ("distance_gating", gate),
        ("size_filtering", lambda m: morphology.remove_small_components(m, spacing, c.min_component_ml)),
        ("intensity_filtering", lambda m: morphology.filter_components_by_percentile(
            m, values, spacing, c.component_p95_hu, c.keep_small)),
        ("region_growing", grow),
        ("size_filtering_after_growth", lambda m: morphology.remove_small_components(m, spacing, c.min_component_ml)),
        ("anisotropic_closing", lambda m: morphology.close(
            m, spacing, morphology.flat_disc(c.closing_mm, spacing, slice_axis=slice_axis))),
        ("slice_hole_filling", lambda m: morphology.fill_holes_2d(m, axis=slice_axis)),
        ("coarse_hole_filling", lambda m: morphology.fill_holes_coarse(m, spacing, radius_mm, max_cm2 * 100,
                                                                        axis=slice_axis)),
        ("largest_component", morphology.keep_largest_component),
    ]
    changes = {}
    for name, operation in steps:
        new = operation(mask)
        changes[name] = morphology.change_ml(mask, new, spacing)
        mask = new
    return mask, changes


def segment_skeleton(nifti_file, *, output_dir=None, which_minimum=1, cleanup=SkeletonCleanup()):
    """Threshold at the i_min from skeleton_th_finder and post-process to one connected component.

    Input: 3D CT .nii[.gz] in HU. Output: <stem>_SkelotenSegmentation.nii.gz (the assignment's spelling), 1 = bone,
    on the input grid, next to the input unless output_dir is given. Returns the i_min used, or -1 on failure
    (the reason is logged).
    """
    try:
        return run_skeleton_pipeline(Path(nifti_file), output_dir, which_minimum, cleanup)
    except Exception as error:
        logger.error("segment_skeleton failed for %s: %s: %s", nifti_file, type(error).__name__, error)
        return -1


def run_skeleton_pipeline(nifti_file, output_dir, which_minimum, cleanup):
    """Sweep -> threshold mask at the chosen i_min -> clean_skeleton_mask -> save; raises on any problem."""
    stem = nifti_stem(nifti_file)
    folder = Path(output_dir) if output_dir is not None else nifti_file.parent
    i_min = skeleton_th_finder(nifti_file, which_minimum=which_minimum, output_dir=folder)
    seg = folder / f"{stem}_seg_{i_min}_{I_MAX}.nii.gz"
    if not seg.exists() and segmentation_by_th(nifti_file, i_min, I_MAX, output_dir=folder) != 1:
        raise RuntimeError(f"segmentation_by_th failed at i_min={i_min}")
    mask = np.asarray(nib.load(seg).dataobj).astype(bool)
    image, values = load_volume(nifti_file)
    spacing = tuple(float(s) for s in image.header.get_zooms()[:3])
    mask, changes = clean_skeleton_mask(mask, values, spacing, axial_axis(image.affine), cleanup)
    logger.info("%s: i_min %d, %s", stem, i_min, cleanup)
    for step, (added_ml, removed_ml) in changes.items():
        logger.info("%s: %s +%.2f ml / -%.2f ml", stem, step, added_ml, removed_ml)
    save_binary_mask(image, mask, folder / f"{stem}_SkelotenSegmentation.nii.gz")
    return i_min


# The assignment's spellings.
skeloten_th_finder = skeleton_th_finder
segment_skeloten = segment_skeleton
