"""Show how a single-component mask can lose ribs. All geometry is synthetic."""
import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap
from matplotlib.patches import Patch
import numpy as np
from scipy import ndimage

from morphology import keep_largest_component


def make_phantom():
    """Construct a 3D spine and five pairs of ribs, then interrupt selected ribs."""
    y, x, z = np.ogrid[:108, :140, :15]
    center = 69
    spine = (((x - center) / 5) ** 2 + ((z - 7) / 5) ** 2 <= 1) & (y >= 12) & (y <= 91)
    ribs = np.zeros(spine.shape, dtype=bool)
    t = np.linspace(0, 1, 180)
    for base, reach in [(18, 33), (33, 45), (48, 54), (63, 56), (78, 50)]:
        vertebra = ((x - center) / 8) ** 2 + ((y - base) / 6) ** 2 + ((z - 7) / 6) ** 2 <= 1
        spine |= vertebra
        for side in (-1, 1):
            axis = np.zeros_like(spine)
            xs = np.rint(center + side * (4 + reach * np.sin(t * 1.48))).astype(int)
            ys = np.rint(base - 6 * np.sin(t * np.pi) + 6 * t ** 3).astype(int)
            zs = np.rint(7 + 2 * np.sin(t * np.pi)).astype(int)
            axis[ys, xs, zs] = True
            ribs |= ndimage.distance_transform_edt(~axis) <= 1.8
    candidate = spine | ribs
    for base, side in [(33, 1), (48, -1), (63, -1), (78, 1)]:
        cut = (np.abs(x - (center + side * 22)) <= 2) & (y >= base - 10) & (y <= base + 2)
        candidate &= ~cut
    return candidate


def draw(output):
    candidate = make_phantom()
    retained = keep_largest_component(candidate)
    dropped = candidate & ~retained
    if not dropped.any():
        raise ValueError("The phantom must have detached ribs to demonstrate the filter.")
    background, mint, amber = "#12282b", "#81d8bf", "#edaf78"
    palette = ListedColormap([background, mint, amber])
    fig, axes = plt.subplots(1, 2, figsize=(9, 4.5), facecolor=background)
    panels = (
        ("Candidate mask", candidate.any(axis=2).astype(int)),
        ("After component filtering", retained.any(axis=2).astype(int) + 2 * dropped.any(axis=2)),
    )
    for ax, (title, projection) in zip(axes, panels):
        ax.imshow(projection, cmap=palette, vmin=0, vmax=2, interpolation="nearest")
        ax.set_title(title, fontsize=15, color="#f0f6ed", loc="left", pad=7)
        ax.axis("off")
    fig.legend(
        handles=[Patch(color=mint, label="Mask"), Patch(color=amber, label="Removed fragments")],
        loc="lower center", ncol=2, frameon=False, labelcolor="#dae9e3", fontsize=11,
    )
    fig.subplots_adjust(left=0.025, right=0.975, bottom=0.12, top=0.90, wspace=0.08)
    output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output, dpi=160, facecolor=background)
    plt.close(fig)
    print(f"Saved the synthetic projection to {output}")
    print(f"Candidate voxels: {candidate.sum()}; retained: {retained.sum()}; removed: {dropped.sum()}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("outputs/synthetic-rib-phantom.png"))
    draw(parser.parse_args().output)
