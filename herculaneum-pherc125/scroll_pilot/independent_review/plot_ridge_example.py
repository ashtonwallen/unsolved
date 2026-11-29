"""Draw a PHerc. 125 candidate and the CT ridge through it."""

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Ellipse
import numpy as np
import tifffile


HERE = Path(__file__).resolve().parent
PILOT = HERE.parent
WORK = PILOT.parent


def main():
    region = np.s_[258:694, 349:785]
    raw = np.load(WORK / "scroll_target/render_v3_s7/surface_full.npy", mmap_mode="r")
    center = len(raw) // 2
    maps = [
        tifffile.imread(PILOT / f"target_s7/reader-v3_original_{offset:+}.tif")[region]
        for offset in (3, 0, -3)
    ]
    ct = [
        raw[center - 4][region],
        raw[center + 4][region],
        np.ptp(raw[center - 8:center + 9, region[0], region[1]], axis=0),
    ]
    labels = [
        "Reader V3 · +3 voxels",
        "Reader V3 · Nominal depth",
        "Reader V3 · −3 voxels",
        "CT slice · −4 voxels",
        "CT slice · +4 voxels",
        "CT intensity range · ±8 voxels",
    ]
    figure, axes = plt.subplots(2, 3, figsize=(9.8, 6.8), layout="constrained")
    figure.suptitle("PHerc. 125 · One candidate across depth", weight="bold", x=0.028, ha="left", fontsize=17)
    for axis, label, values in zip(axes.flat, labels, [*maps, *ct]):
        low, high = np.percentile(values, (5, 99))
        axis.imshow(values, cmap="gray", vmin=low, vmax=high, interpolation="nearest")
        axis.set_title(label, loc="left", fontsize=10)
        axis.set_axis_off()
        axis.add_patch(Ellipse(
            (251, 264), 177, 208, angle=-12, fill=False, edgecolor="#f5b462", linewidth=1.3, linestyle="--"
        ))
    figure.supxlabel("All panels show the same ~4.1 mm square on winding s7. Display contrast is adjusted per panel.",
                      fontsize=9)
    figure.savefig(HERE / "pherc125_ridge_example.png", dpi=155, facecolor="white")


if __name__ == "__main__":
    main()
