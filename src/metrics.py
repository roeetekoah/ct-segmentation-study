"""Scoring a skeleton mask against the reference: overlap, error volumes, surface distances, ribs, error types.

The reference and the scoring labels are used here only, never by a segmentation method.
"""
import numpy as np
from scipy import ndimage as ndi

import morphology

# TotalSegmentator "total" labels used only to classify errors and to find the ribs in the reference.
RIB_NAMES = {**{f"rib_left_{i}": 91 + i for i in range(1, 13)}, **{f"rib_right_{i}": 103 + i for i in range(1, 13)}}
RIB_LABELS = list(RIB_NAMES.values())  # 92-115
SCORING_LABELS = {"heart": 51, "aorta": 52, "spinal_cord": 79, **RIB_NAMES}
RIM_MM, NEAR_MM, CANAL_MM, RIB_MM = 1.0, 5.0, 3.0, 2.0


def surface(mask):
    """Voxels of the mask that touch the background (6-connectivity)."""
    return mask & ~ndi.binary_erosion(mask)


class Evaluator:
    """Precomputes everything that depends only on the reference, then scores any number of masks."""

    def __init__(self, ref, spacing, labels):
        self.ref, self.spacing = ref, tuple(float(s) for s in spacing)
        self.ml = morphology.voxel_ml(self.spacing)
        self.dist_to_ref = ndi.distance_transform_edt(~ref, sampling=self.spacing).astype(np.float32)
        self.ref_surface = surface(ref)
        self.dist_to_ref_surface = ndi.distance_transform_edt(~self.ref_surface, sampling=self.spacing).astype(np.float32)
        self.blood = np.isin(labels, [SCORING_LABELS["heart"], SCORING_LABELS["aorta"]])
        cord = labels == SCORING_LABELS["spinal_cord"]
        self.canal = ndi.distance_transform_edt(~cord, sampling=self.spacing) <= CANAL_MM if cord.any() else np.zeros_like(ref)
        ribs = np.isin(labels, RIB_LABELS)
        self.rib_ref = ref & (ndi.distance_transform_edt(~ribs, sampling=self.spacing) <= RIB_MM) if ribs.any() else None

    def score(self, mask):
        ref, ml = self.ref, self.ml
        tp, fp, fn = int((mask & ref).sum()), int((mask & ~ref).sum()), int((ref & ~mask).sum())
        out = {
            "dice": round(2 * tp / (2 * tp + fp + fn), 4),
            "precision": round(tp / max(tp + fp, 1), 4),
            "recall": round(tp / max(tp + fn, 1), 4),
            "nonbone_ml": round(fp * ml, 1),
            "missed_ml": round(fn * ml, 1),
            "volume_ratio": round((tp + fp) / max(tp + fn, 1), 3),
            "pieces": int(ndi.label(mask, structure=morphology.CONNECTIVITY_3D)[1]),
        }
        out.update(self.surface_distances(mask))
        out["rib_recall"] = round(float((mask & self.rib_ref).sum() / self.rib_ref.sum()), 4) if self.rib_ref is not None else None
        out["errors_ml"] = self.error_types(mask)
        return out

    def surface_distances(self, mask):
        """Mean symmetric surface distance and the 95th-percentile Hausdorff distance (mm)."""
        mask_surface = surface(mask)
        if not mask_surface.any():
            return {"assd_mm": None, "hd95_mm": None}
        nonzero = np.nonzero(mask_surface | self.ref_surface)
        box = tuple(slice(int(i.min()), int(i.max()) + 1) for i in nonzero)
        to_mask = ndi.distance_transform_edt(~mask_surface[box], sampling=self.spacing)
        a = self.dist_to_ref_surface[mask_surface]          # our boundary -> reference boundary
        b = to_mask[self.ref_surface[box]]                   # reference boundary -> our boundary
        return {"assd_mm": round(float((a.sum() + b.sum()) / (a.size + b.size)), 2),
                "hd95_mm": round(float(max(np.percentile(a, 95), np.percentile(b, 95))), 1)}

    def error_types(self, mask):
        """Non-bone kept, split by what it is (first matching type wins), and missed bone by distance."""
        fp = mask & ~self.ref
        types = {}
        remaining = fp.copy()
        for name, region in (("heart_aorta", self.blood), ("spinal_canal", self.canal),
                             ("rim_le_1mm", self.dist_to_ref <= RIM_MM), ("near_1_5mm", self.dist_to_ref <= NEAR_MM)):
            part = remaining & region
            types[name] = round(float(part.sum() * self.ml), 1)
            remaining &= ~part
        types["other"] = round(float(remaining.sum() * self.ml), 1)
        return types
