"""Render an inspection sheet and report the coverage of processed target windows."""

import argparse
import csv
from collections import defaultdict
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.ndimage import gaussian_filter

from score_ink import read_map


HERE = Path(__file__).resolve().parent
WORK = HERE.parent


def normalize_map(image, valid):
    low, high = np.percentile(image[valid], (10, 99.5))
    return np.clip((image.astype(np.float32) - low) / max(high - low, 1), 0, 1)


def score_candidate(response, valid):
    # Rank patches for inspection, not words, glyphs, or significance.
    peaks = gaussian_filter(response, 2.0) - gaussian_filter(response, 12.0)
    peaks[~valid] = 0
    density = gaussian_filter(np.maximum(peaks, 0), 20)
    density[:48] = density[-48:] = density[:, :48] = density[:, -48:] = 0
    point_yx = np.unravel_index(density.argmax(), density.shape)
    return float(density[point_yx]), point_yx


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("output", type=Path)
    p.add_argument("csv", type=Path)
    p.add_argument("--detector", default="reader-v3")
    p.add_argument("--treatment", default="original")
    p.add_argument("--predictions", type=Path, default=HERE / "search_predictions")
    p.add_argument("--windows", type=Path, default=WORK / "scroll_target/search_windows")
    args = p.parse_args()
    panels = []
    coverage = defaultdict(list)
    for folder in sorted(args.predictions.glob("*")):
        if not folder.is_dir():
            continue
        target = args.windows / folder.name
        zero = folder / f"{args.detector}_{args.treatment}_+0.tif"
        reverse = zero.with_stem(zero.stem + "_reverse")
        if not zero.exists() or not reverse.exists():
            continue
        valid = np.load(target / "valid.npy", allow_pickle=False)
        if not valid.any():
            continue
        facts = json.loads((target / "provenance.json").read_text())
        grouped = []
        total = 0
        for reversed_stack in (False, True):
            maps = []
            for offset in (0, -4, 4):
                candidate = folder / (f"{args.detector}_{args.treatment}_{offset:+d}"
                                       f"{'_reverse' if reversed_stack else ''}.tif")
                if candidate.is_file():
                    maps.append(normalize_map(read_map(candidate), valid))
            total += len(maps)
            grouped.append(np.median(maps, axis=0))
        image = np.maximum(*grouped)
        image[~valid] = 0
        rank, point = score_candidate(image, valid)
        panels.append((rank, folder.name, image[::2, ::2], total, point, valid.sum(), facts))
        mesh = Path(facts["mesh"]).stem
        scale_x, scale_y = facts.get("mesh_scale", (0.05, 0.05))
        row, col = facts["mesh_center_yx"]
        center_y, center_x = round(row / scale_y), round(col / scale_x)
        coverage[mesh].append((center_y - valid.shape[0] // 2, center_x - valid.shape[1] // 2, valid))
    if not panels:
        raise SystemExit("There are no completed predictions to inspect.")
    panels.sort(reverse=True, key=lambda panel: panel[0])
    areas = {}
    for mesh, boxes in coverage.items():
        y0, x0 = min(y for y, x, m in boxes), min(x for y, x, m in boxes)
        y1 = max(y + m.shape[0] for y, x, m in boxes)
        x1 = max(x + m.shape[1] for y, x, m in boxes)
        union = np.zeros((y1 - y0, x1 - x0), dtype=bool)
        for y, x, mask in boxes:
            union[y-y0:y-y0+mask.shape[0], x-x0:x-x0+mask.shape[1]] |= mask
        areas[mesh] = float(union.sum() * (9.362 / 10000)**2)

    with args.csv.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(["window", "search_priority", "maps", "peak_row", "peak_col", "usable_pixels", "world_center_xyz"])
        for rank, name, _, total, point, pixels, facts in panels:
            writer.writerow([name, rank, total, *point, pixels, facts["center_point_xyz"]])
    print(json.dumps({"windows": len(panels), "union_area_cm2_by_mesh": areas,
                      "summed_mesh_area_cm2_before_cross_mesh_overlap": sum(areas.values())}, indent=2))
    ncols = min(4, len(panels))
    nrows = (len(panels) + ncols - 1) // ncols
    fig, axes = plt.subplots(nrows, ncols, squeeze=False, figsize=(2.65 * ncols, 2.5 * nrows + 0.65))
    fig.subplots_adjust(left=0.03, right=0.97, bottom=0.10, top=0.89, wspace=0.08, hspace=0.22)
    fig.text(0.03, 0.965, "PHerc. 125 · Ink-detector search windows", weight="bold", size=16, va="top")
    for ax, (_, name, img, total, point, _, _) in zip(axes.flat, panels):
        ax.imshow(img, vmin=0, vmax=1, interpolation="nearest", cmap="gray")
        ax.set_title(name.removeprefix("PHerc0125_"), fontsize=10, loc="left")
        ax.set_axis_off()
    for ax in axes.flat:
        ax.set_axis_off()
    fig.text(0.03, 0.04, "Each window is contrast-adjusted for inspection. Bright regions require review in the underlying CT.",
             size=8.5, color="#475569")
    fig.savefig(args.output, dpi=160, facecolor="white")


if __name__ == "__main__":
    main()
