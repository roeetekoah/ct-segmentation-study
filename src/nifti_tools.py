"""Loading and saving 3D NIfTI volumes and binary masks."""
import numpy as np
from pathlib import Path

import nibabel as nib


def nifti_stem(path):
    """Return a filename stem, removing the complete .nii.gz or .nii suffix."""
    name = Path(path).name
    for suffix in (".nii.gz", ".nii"):
        if name.lower().endswith(suffix):
            return name[:-len(suffix)]

    raise ValueError(f"Expected a NIfTI filename: {name}")


def load_nifti(path):
    """Lazily load a 3D NIfTI image (header now, voxels on demand).

    Raise if the file is missing, not NIfTI, or not 3D.
    """
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f"NIfTI file not found: {path}")

    image = nib.load(path)
    if not isinstance(image, nib.Nifti1Image):  # Nifti2Image is a subclass
        raise ValueError(f"Expected a NIfTI image, got {type(image).__name__}")
    if len(image.shape) != 3:
        raise ValueError(f"Expected a 3D volume, got {image.shape}")

    return image


def load_volume(path):
    """Load a finite 3D NIfTI; return (image, float32 scaled voxel values).

    nibabel applies NIfTI slope/intercept scaling. No reorientation or HU
    conversion is inferred. Raise on non-3D or nonfinite input.
    """
    image = load_nifti(path)
    values = image.get_fdata(dtype=np.float32)
    if not np.isfinite(values).all():
        raise ValueError("Volume contains NaN or infinite values")

    return image, values


def save_binary_mask(reference, mask, output):
    """Write uint8 0/1 voxels with the reference grid, qform, and sform.

    Input: loaded NIfTI reference, same-shape boolean/0-1 array, output path.
    Output: .nii.gz file; return its Path. Overwrite an existing output.
    Method: copy header and geometry, reset intensity scaling for label values.
    """
    mask = np.asarray(mask)
    if mask.shape != reference.shape or not np.isin(mask, (0, 1)).all():
        raise ValueError("Mask must be binary and match the input shape")

    output = Path(output)

    output.parent.mkdir(parents=True, exist_ok=True)
    header = reference.header.copy()
    header.set_data_dtype(np.uint8)
    result = reference.__class__(mask.astype(np.uint8), reference.affine, header)
    qform, qcode = reference.get_qform(coded=True)
    sform, scode = reference.get_sform(coded=True)
    result.set_qform(qform, int(qcode))
    result.set_sform(sform, int(scode))
    result.header.set_slope_inter(1, 0)
    result.header['cal_min'] = 0
    result.header['cal_max'] = 1
    nib.save(result, str(output))

    return output