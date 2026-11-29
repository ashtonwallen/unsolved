from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import MultipleLocator
import numpy as np

from iras_scan_test import matched_filter, scan_data


def main():
    scans = [scan_data(number) for number in range(1, 13)]
    rows = scans[3][3]
    template = np.array([(float(row[0]), float(row[4])) for row in rows
                         if len(row) == 6 and abs(float(row[0])) < 4])
    tx, ty = template.T
    tx += 0.15
    ty /= ty.max()
    grid = np.linspace(-45, 45, 901)
    results = [matched_filter(grid, xy, grid, tx, ty) for _, _, xy, _ in scans]
    subsets = [list(range(3, 9)), list(range(9, 12))]
    labels = ["July 9–10 · 6 scans", "August 28–September 1 · 3 scans"]
    fig, axes = plt.subplots(ncols=2, sharex=True, sharey=True, figsize=(11, 4.0))
    fig.subplots_adjust(left=0.075, bottom=0.20, right=0.98, top=0.79, wspace=0.1)
    fig.text(0.075, 0.94, "The 1983 infrared source stays near the same position",
             fontsize=16, weight="bold")
    fig.text(0.075, 0.865, "IRAS 60 µm scans of F02211−4844, combined within two groups of visits",
             fontsize=10, color="#374151")
    for index, (axis, title, scans) in enumerate(zip(axes, labels, subsets)):
        amplitudes = np.stack([results[k][0] for k in scans])
        weights = 1 / np.array([results[k][1] for k in scans])**2
        mean = np.average(amplitudes, axis=0, weights=weights) * 1000
        center = np.abs(grid) < 1.5
        noise = mean[(np.abs(grid) > 10) & (np.abs(grid) < 37)]
        rms = 1.4826 * np.median(np.abs(noise - np.median(noise)))
        peak = grid[center][np.argmax(mean[center])]
        print(title, "peak arcmin:", round(peak, 2), "peak mJy:", round(mean[center].max(), 1),
              "empirical noise mJy:", round(rms, 1))
        axis.set_title(title, loc="left", fontsize=11, weight="bold")
        axis.axhline(0, color="#9ca3af", linewidth=0.8)
        axis.axvline(0, color="#536274", linewidth=0.8, ls="--")
        if index:
            for lo, hi in [(-5.45, -3.73), (3.73, 5.45)]:
                axis.axvspan(lo, hi, color="#edaa4c", alpha=0.23, linewidth=0)
            axis.text(0.02, 0.95, "Expected shift for a 500–700 AU object",
                      transform=axis.transAxes, color="#834d08", va="top", fontsize=9)
        axis.plot(grid, mean, color="#145773", lw=1.85)
        axis.set_xlim(-8, 8)
        axis.set_ylim(-215, 400)
        axis.xaxis.set_major_locator(MultipleLocator(2))
        axis.spines[["top", "right"]].set_visible(False)
        for side in ["left", "bottom"]:
            axis.spines[side].set_color("#9ca3af")
        axis.set_xlabel("Offset along scan (arcmin)", fontsize=10)
    axes[0].set_ylabel("Point-source fit (mJy)", fontsize=10)
    fig.text(0.075, 0.047, "Shaded bands show both possible scan-axis signs with the moving model anchored at the July position.",
             fontsize=9, color="#4b5563")
    out = Path(__file__).resolve().parent / "iras_parallax_check.png"
    fig.savefig(out, dpi=175, facecolor="white")


if __name__ == "__main__":
    main()
