"""Run the pretrained TotalSegmentator model on a loaded CT, for a chosen set of classes."""
import numpy as np

SEG_TASK = "total"


def predict_classes(ct_image, class_names):
    """Run TotalSegmentator (task "total") restricted to class_names; return its label array.

    Input: 3D Nifti1Image; class names from TotalSegmentator's "total" class map.
    Output: integer array on the CT grid, 0 = background, otherwise the class's label ID.
    Raises if the model fails or its output does not lie on the input grid.
    """
    import torch
    from totalsegmentator.python_api import totalsegmentator

    device = "gpu" if torch.cuda.is_available() else "cpu"
    try:
        label_image = totalsegmentator(
            input=ct_image,
            output=None,
            task=SEG_TASK,
            roi_subset=list(class_names),
            device=device,
        )
    except Exception as error:
        raise RuntimeError(f"TotalSegmentator failed on {device}: {error}") from error

    same_shape = label_image.shape == ct_image.shape
    same_affine = np.allclose(label_image.affine, ct_image.affine, rtol=0, atol=1e-4)
    if not (same_shape and same_affine):
        raise ValueError("TotalSegmentator output does not match the CT grid")

    return np.asarray(label_image.dataobj)
