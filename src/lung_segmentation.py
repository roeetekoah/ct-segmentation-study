"""HW1 lung segmentation with TotalSegmentator."""
import logging
from dataclasses import dataclass
from pathlib import Path

import numpy as np

import morphology
import totalseg
from nifti_tools import load_nifti, nifti_stem, save_binary_mask

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class LungCleanup:
    """Post-processing settings; None disables a step. Sizes in ml / mm."""
    min_component_ml: float | None = 10.0
    closing_mm: float | None = None  # tested, off: fixed no visible defect and joined the lungs at 2 mm
    fill_holes: bool = True


NO_CLEANUP = LungCleanup(min_component_ml=None, closing_mm=None, fill_holes=False)

# Label IDs of the five lobes in TotalSegmentator's "total" class map.
LUNG_LOBES = {
    'lung_upper_lobe_left': 10, 'lung_lower_lobe_left': 11,
    'lung_upper_lobe_right': 12, 'lung_middle_lobe_right': 13,
    'lung_lower_lobe_right': 14,
}


def predict_lobes(ct_image):
    """Run TotalSegmentator for the five lobes; return its label array on the CT grid.

    Output: 0 = background, 10-14 = lobes (see LUNG_LOBES). Raises as totalseg.predict_classes.
    """
    return totalseg.predict_classes(ct_image, LUNG_LOBES)


def clean_lung_mask(mask, spacing, cleanup=LungCleanup()):
    """Apply the enabled cleanup steps in order; return (mask, changes).

    changes maps each step name to (added_ml, removed_ml) for reporting.
    Order: drop specks first, then close gaps, then fill holes (closing can
    seal a gap into a new hole).
    """
    changes = {}
    if cleanup.min_component_ml is not None:
        new = morphology.remove_small_components(mask, spacing, cleanup.min_component_ml)
        changes["remove_small_components"] = morphology.change_ml(mask, new, spacing)
        mask = new

    if cleanup.closing_mm is not None:
        new = morphology.close(mask, spacing, cleanup.closing_mm)
        changes["close"] = morphology.change_ml(mask, new, spacing)
        mask = new

    if cleanup.fill_holes:
        new = morphology.fill_holes(mask)
        changes["fill_holes"] = morphology.change_ml(mask, new, spacing)
        mask = new

    return mask, changes


def segment_lungs(nifti_file, *, output_dir=None, cleanup=LungCleanup()):
    """Segment both lungs; write <stem>_LungSegmentation.nii.gz.

    Input: 3D grayscale CT .nii[.gz]. Output: binary mask on the input grid,
    1 = lung, 0 otherwise, saved next to the input unless output_dir is given.
    Method: union of the five TotalSegmentator lobes, then clean_lung_mask.
    Returns 1 on success; on any error logs the reason and returns 0.
    """
    try:
        run_lung_pipeline(Path(nifti_file), output_dir, cleanup)
    except Exception as error:
        logger.error("segment_lungs failed for %s: %s: %s", nifti_file, type(error).__name__, error)
        return 0

    return 1


def run_lung_pipeline(nifti_file, output_dir, cleanup):
    """Load -> predict lobes -> union -> clean -> save; raise on any problem; return the saved path."""
    stem = nifti_stem(nifti_file)
    ct_image = load_nifti(nifti_file)

    labels = predict_lobes(ct_image)
    lung_mask = np.isin(labels, list(LUNG_LOBES.values()))
    if not lung_mask.any():
        raise ValueError(f"No lung voxels found in {nifti_file.name}")

    spacing = ct_image.header.get_zooms()[:3]
    lung_mask, changes = clean_lung_mask(lung_mask, spacing, cleanup)
    logger.info("%s: %s", stem, cleanup)
    for step, (added_ml, removed_ml) in changes.items():
        logger.info("%s: %s +%.2f ml / -%.2f ml", stem, step, added_ml, removed_ml)

    folder = Path(output_dir) if output_dir is not None else nifti_file.parent
    output = save_binary_mask(ct_image, lung_mask, folder / f"{stem}_LungSegmentation.nii.gz")
    logger.info("%s: saved %.0f ml of lung to %s", stem, lung_mask.sum() * morphology.voxel_ml(spacing), output)
    return output
