"""Measure and plot the across-episode displacement in one projected grid."""

import json
from itertools import combinations, product
from math import hypot

import matplotlib.pyplot as plt
import numpy as np
import rasterio
from scipy.ndimage import label

from centroids import FOLDER


DATES = (
    ("19930518", "1993-05-18", "#7851a9"),
    ("19930806", "1993-08-06", "#927ec4"),
    ("20010321", "2001-03-21", "#c36d25"),
    ("20230214", "2023-02-14", "#137e88"),
)
PANEL_THRESHOLD = .065


def by_date(source, target, date, threshold=.065):
    key = next(k for k in source if k.startswith(target + "_") and date in k)
    return key, next(entry for entry in source[key] if entry["threshold"] == threshold)


def distance(first, second):
    return hypot(first["easting"] - second["easting"], first["northing"] - second["northing"])


def layer(file, threshold):
    with np.load(file) as arr:
        assert int(arr["crs"]) == 32639
        affine = rasterio.Affine(*arr["affine"])
        rows, cols = np.indices(arr["nir08"].shape)
        x, y = affine * (cols + .5, rows + .5)
        mask = ((arr["nir08"] * .0000275 - .2 > threshold)
                & (arr["swir16"] * .0000275 - .2 > threshold))
    groups, count = label(mask)
    masses = np.bincount(groups.ravel(), minlength=count + 1)
    masses[0] = 0
    return x, y, groups == np.argmax(masses)


def main():
    source = json.loads((FOLDER / "centroids.json").read_text(encoding="utf-8"))
    keys, measurements = zip(*(by_date(source, "kumani", raw_day) for raw_day, _, _ in DATES),
                             strict=True)
    reference = measurements[-1]
    x0, y0 = reference["easting"], reference["northing"]
    report = {
        "projected_crs": "EPSG:32639",
        "comparison_threshold": PANEL_THRESHOLD,
        "kumani": [
            entry | {"scene": key, "distance_from_2023_m": round(distance(entry, reference))}
            for key, entry in zip(keys, measurements, strict=True)
        ],
    }
    for target in ("sangi-control", "dashli-control"):
        control = [by_date(source, target, raw_day)[1] for raw_day, _, _ in DATES]
        report[target] = {
            "max_pairwise_offset_m": round(max(distance(u, v) for u, v in combinations(control, 2))),
            "from_2023_m": [round(distance(entry, control[-1])) for entry in control],
        }
    thresholds = (.045, .065, .085, .105)
    old = [by_date(source, "kumani", raw_day, level)[1]
           for raw_day, _, _ in DATES[:-1] for level in thresholds]
    modern = [by_date(source, "kumani", DATES[-1][0], level)[1] for level in thresholds]
    offsets = [distance(a, b) for a, b in product(old, modern)]
    report["threshold_sensitivity_m"] = [round(min(offsets)), round(max(offsets))]
    (FOLDER / "displacement.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")

    fig, ax = plt.subplots(figsize=(9, 5.3))
    for key, entry, (_, heading, color) in zip(keys, measurements, DATES, strict=True):
        x, y, mask = layer(FOLDER / "centroid_windows" / f"{key}.npz", PANEL_THRESHOLD)
        ax.contourf(x-x0, y-y0, mask, levels=[.5, 1.5], colors=[color], alpha=.12)
        ax.contour(x-x0, y-y0, mask, levels=[.5], colors=[color], linewidths=1.6)
        ax.scatter(entry["easting"] - x0, entry["northing"] - y0,
                   color=color, label=heading, s=38, zorder=5)
    first = measurements[0]
    vx, vy = first["easting"] - x0, first["northing"] - y0
    arrow = dict(arrowstyle="<->", color="#19272e", lw=1.4, shrinkA=5, shrinkB=5)
    ax.annotate("", (0, 0), (vx, vy), arrowprops=arrow)
    ax.text(vx / 2 - 25, vy / 2 + 28, f"{distance(first, reference):.0f} m", fontsize=11)
    ax.set_title("Kumani Bank’s exposed land formed farther west in 2023", pad=12)
    ax.set(xlabel="Meters east of February 2023 center",
           ylabel="Meters north of February 2023 center",
           xlim=(-225, 800), ylim=(-365, 240), aspect="equal")
    ax.legend(loc="upper right", ncols=2, frameon=False, markerscale=.9, fontsize=9)
    ax.grid(alpha=.18)
    ax.spines[["right", "top"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(FOLDER / "kumani-displacement.png", dpi=165)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
