"""Compare persistent detector responses with their original CT samples."""

import argparse
from collections import defaultdict
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.ndimage import binary_erosion, gaussian_filter
import tifffile


PILOT = Path(__file__).resolve().parents[1]
WORK = PILOT.parent
TARGET = WORK / "scroll_target"


def load_group(paths, valid):
    maps = []
    for path in paths:
        data = (np.load(path, allow_pickle=False) if path.suffix == ".npy"
                else tifffile.imread(path)).squeeze()
        if data.shape != valid.shape:
            raise ValueError(f"{path} has shape {data.shape}; expected {valid.shape}")
        low, high = np.percentile(data[valid], [50, 99.5])
        maps.append(np.clip((data.astype(np.float32) - low) / max(high - low, 1e-8), 0, 1))
    return maps


def candidate_centers(score, valid, size, count):
    border = size // 2 + 1
    guard = valid.copy()
    guard[:border] = guard[-border:] = guard[:, :border] = guard[:, -border:] = False
    ridge = np.maximum(gaussian_filter(score, 2) - gaussian_filter(score, 16), 0)
    priority = gaussian_filter(ridge * valid, 30)
    priority[~guard] = 0
    iy, ix = np.ogrid[:score.shape[0], :score.shape[1]]
    for _ in range(count):
        y, x = np.unravel_index(priority.argmax(), priority.shape)
        if priority[y, x] <= 0:
            break
        yield y, x
        priority[(np.abs(iy - y) < border) & (np.abs(ix - x) < border)] = 0


def review_folder(folder, dest, size, count, detector, treatment):
    if folder.name in {"target_s0", "target_s7"}:
        source = TARGET / ("render_v3_" + folder.name.split("_")[1])
        stack_path = source / "surface_full.npy"
    elif (TARGET / "atlas_windows" / folder.name).is_dir():
        source = TARGET / "atlas_windows" / folder.name
        stack_path = source / "surface.npy"
    elif (TARGET / "search_windows" / folder.name).is_dir():
        source = TARGET / "search_windows" / folder.name
        stack_path = source / "surface.npy"
    else:
        source = TARGET / "release_windows" / folder.name
        stack_path = source / f"{treatment}.npy"
    valid = np.load(source / "valid.npy", allow_pickle=False).astype(bool)
    valid = binary_erosion(valid, iterations=16)
    if not valid.any():
        return False
    raw = np.load(stack_path, mmap_mode="r", allow_pickle=False)
    settings = defaultdict(dict)
    for path in sorted(folder.glob(f"{detector}_{treatment}_*.tif")):
        params = path.stem.split("_")
        direction = "reverse" if len(params) > 3 else "forward"
        settings[direction][int(params[2])] = path
    anytime = False
    for direction, offsets in settings.items():
        opposite_direction = "reverse" if direction == "forward" else "forward"
        if len(offsets) != 3 or len(settings.get(opposite_direction, {})) != 3:
            continue
        offsets = dict(sorted(offsets.items()))
        maps = load_group(offsets.values(), valid)
        consensus = np.median(maps, axis=0)
        cross_direction = np.median(load_group(settings[opposite_direction].values(), valid), axis=0)
        candidates = list(candidate_centers(consensus, valid, size, count))
        if not candidates:
            continue
        fig, axes = plt.subplots(len(candidates), 8, figsize=(16, 2 * len(candidates) + 0.75), squeeze=False)
        fig.suptitle(f"{folder.name} · {detector} {direction} depth", x=0.028, ha="left", weight="bold", fontsize=16)
        fig.subplots_adjust(left=0.02, right=0.985, top=0.88, bottom=0.07, wspace=0.045, hspace=0.25)
        fig.text(0.028, 0.015, "Detector views share relative contrast. CT slices and depth range use local contrast.", size=9)
        for row, (y, x) in enumerate(candidates):
            delta = size // 2
            region = np.s_[y-delta:y+delta, x-delta:x+delta]
            center = raw.shape[0] // 2
            depth_crop = raw[:, region[0], region[1]]
            opposite = cross_direction[region]
            images = [(f"({y}, {x})   {off:+} voxels", m[region], (0, 1)) for off, m in zip(offsets, maps)]
            images.extend([
                ("Median agreement", consensus[region], (0, 1)),
                ("Opposite orientation", opposite, (0, 1)),
                ("CT −4 voxels", depth_crop[center - 4], None),
                ("CT +4 voxels", depth_crop[center + 4], None),
                ("CT depth range ±8", np.ptp(depth_crop[center - 8:center + 9], axis=0), None),
            ])
            for axis, (name, data, fixed) in zip(axes[row], images):
                limits = fixed if fixed is not None else np.percentile(data, (3, 97))
                axis.imshow(data, cmap="gray", interpolation="nearest", vmin=limits[0], vmax=limits[1])
                axis.set_title(name, loc="left", size=8)
                axis.set_axis_off()
        output = dest / f"{folder.name}_{detector}_{treatment}_{direction}.png"
        fig.savefig(output, dpi=135, facecolor="white")
        plt.close(fig)
        print(f"{output.name}: {candidates}", flush=True)
        anytime = True
    return anytime


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("windows", type=Path, nargs="+")
    parser.add_argument("--size", type=int, default=384)
    parser.add_argument("--count", type=int, default=4)
    parser.add_argument("--detector", default="reader-v3")
    parser.add_argument("--treatment", default="original")
    args = parser.parse_args()
    for folder in args.windows:
        review_folder(folder, Path(__file__).resolve().parent, args.size, args.count, args.detector, args.treatment)


if __name__ == "__main__":
    main()
