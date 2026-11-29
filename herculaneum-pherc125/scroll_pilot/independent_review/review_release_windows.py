"""Compare original and recentered reads on published PHerc. 125 windings."""

import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.ndimage import binary_erosion, gaussian_filter
import tifffile

from check_strokes import PILOT, TARGET


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--pattern", default="*")
    parser.add_argument("--path", type=Path, default=PILOT / "release_predictions")
    parser.add_argument("--geometry", type=Path, default=TARGET / "release_windows")
    parser.add_argument("--detector", default="reader-v3")
    parser.add_argument("--original-only", action="store_true")
    parser.add_argument("--start", type=int, default=0)
    parser.add_argument("--count", type=int)
    args = parser.parse_args()
    windows = []
    directions = ("", "_reverse")
    for window in sorted(args.path.glob(args.pattern)):
        files = [window / f"{args.detector}_original_+0{direction}.tif" for direction in directions]
        if not all(path.exists() for path in files):
            continue
        windows.append(window)
    if not windows:
        raise SystemExit("No completed prediction pairs.")
    names = ("Native CT", "Original forward", "Original reverse", "Recentered forward", "Recentered reverse")
    variants = ("original",) if args.original_only else ("original", "corrected")
    names = names[:1 + 2 * len(variants)]
    stop = len(windows) if args.count is None else args.start + args.count
    windows = windows[args.start:stop]
    if not windows:
        raise SystemExit("No completed windows in this range.")
    figure, panels = plt.subplots(len(windows), len(names), figsize=(15.5, 1.8*len(windows)+0.5),
                                  squeeze=False, layout="constrained")
    figure.suptitle("PHerc. 125 · Public winding windows", x=0.018, ha="left", weight="bold", fontsize=16)
    for row, (window, axes) in enumerate(zip(windows, panels)):
        source = args.geometry / window.name
        valid = binary_erosion(np.load(source / "valid.npy", allow_pickle=False).astype(bool), iterations=16)
        raw = np.load(source / "original.npy", mmap_mode="r", allow_pickle=False)
        ct = raw[raw.shape[0]//2].astype(np.float32)
        ct -= gaussian_filter(ct, 12)
        views = [ct]
        for variant in variants:
            for direction in directions:
                path = window / f"{args.detector}_{variant}_+0{direction}.tif"
                views.append(tifffile.imread(path).squeeze() if path.exists() else None)
        for column, (image, axis, name) in enumerate(zip(views, axes, names)):
            if not row:
                axis.set_title(name, loc="left", fontsize=10)
            if image is None:
                axis.set_axis_off()
                continue
            low, high = np.percentile(image[valid], (1, 99.5))
            fill = np.nan if not column else 0
            axis.imshow(np.where(valid, image, fill), cmap="gray", vmin=low, vmax=high, interpolation="nearest")
            if not column:
                axis.text(.02, .97, window.name, ha="left", va="top", transform=axis.transAxes,
                          fontsize=8, color="white", bbox={"boxstyle":"square,pad=.2","facecolor":"#16191c","linewidth":0})
            axis.set_axis_off()
    figure.supxlabel(f"Contrast is normalized per view. Bright areas in {args.detector} maps have higher model scores.",
                     fontsize=9)
    figure.savefig(args.output, dpi=140, facecolor="white")
    print(f"Reviewed {len(windows)} window pairs.", flush=True)


if __name__ == "__main__":
    main()
