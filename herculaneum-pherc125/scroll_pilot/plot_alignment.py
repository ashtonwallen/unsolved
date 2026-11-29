"""Show a PHerc. 125 CT crop with the proposed bounded mesh correction."""

import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("source", type=Path)
    cli.add_argument("results", type=Path)
    cli.add_argument("output", type=Path)
    args = cli.parse_args()
    raw = np.load(args.source / "surface_full.npy", mmap_mode="r")
    score = np.load(args.results / "recto_scores.npy", mmap_mode="r")
    offset = np.load(args.results / "offsets.npy")
    fixed = np.load(args.results / "corrected28.npy", mmap_mode="r")
    center = raw[len(raw)//2]
    limits = np.percentile(center[center > 0], [5, 95])
    images = [("Original CT surface", center, "gray", limits),
              ("Predicted sheet at original surface", score[len(score)//2], "gray", [0, 255]),
              ("Depth correction in voxels", offset, "coolwarm", [-3, 3]),
              ("Corrected CT surface", fixed[len(fixed)//2], "gray", limits)]
    fig, axes = plt.subplots(1, len(images), figsize=(13.2, 3.7))
    fig.subplots_adjust(left=0.035, bottom=0.16, right=0.98, top=0.79, wspace=0.08)
    fig.text(0.035, 0.94, "PHerc. 125 · Following one sheet of papyrus", ha="left", va="top",
             fontsize=15, weight="bold")
    for ax, (name, pixels, cmap, (low, high)) in zip(axes, images):
        panel = ax.imshow(pixels, cmap=cmap, vmin=low, vmax=high, interpolation="nearest")
        ax.set_title(name, fontsize=10, loc="left")
        ax.set_axis_off()
        if name == "Depth correction in voxels":
            fig.colorbar(panel, ax=ax, orientation="horizontal", fraction=0.06, pad=0.035, ticks=[-3, 0, 3])
    fig.text(0.035, 0.07, "Native CT at 9.36 µm per voxel. Both CT panels use the same brightness scale.",
             fontsize=9, color="#475569")
    fig.savefig(args.output, dpi=170, facecolor="white")


if __name__ == "__main__":
    main()
