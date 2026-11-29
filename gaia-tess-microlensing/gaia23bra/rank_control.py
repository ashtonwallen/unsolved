"""Rank short brightenings in the public MIT TESS Sector 64 control file."""
from bisect import bisect_left
from collections import defaultdict
from pathlib import Path
from statistics import median
import argparse
import csv


parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("photometry", type=Path)
parser.add_argument("output", type=Path)
args = parser.parse_args()

with args.photometry.open() as source:
    rows = [
        tuple(map(float, line.split()))
        for line in source
        if line.strip() and not line.startswith("#")
    ]
times = [row[0] for row in rows]
corrected_fluxes = [row[2] - row[7] for row in rows]

bins_per_day = 120
groups = defaultdict(list)
for time, flux in zip(times, corrected_fluxes):
    groups[int(time * bins_per_day)].append(flux)


def flux_between(start, end):
    first = bisect_left(times, start)
    last = bisect_left(times, end)
    return corrected_fluxes[first:last]


rankable_peaks = []
for index, peak_fluxes in groups.items():
    if len(peak_fluxes) < 3:
        continue
    time = (index + 0.5) / bins_per_day
    before = flux_between(time - 0.35, time - 0.15)
    after = flux_between(time + 0.15, time + 0.35)
    if min(len(before), len(after)) < 66:
        continue
    before_median = median(before)
    after_median = median(after)
    peak_median = median(peak_fluxes)
    excess = peak_median - (before_median + after_median) / 2
    residuals = [abs(flux - before_median) for flux in before]
    residuals.extend(abs(flux - after_median) for flux in after)
    scatter = 1.4826 * median(residuals)
    rankable_peaks.append(
        (time, excess, peak_median, before_median, after_median, scatter, len(peak_fluxes))
    )

distinct_peaks = []
for peak in sorted(rankable_peaks, key=lambda peak: peak[1], reverse=True):
    if all(abs(other[0] - peak[0]) >= 0.9 for other in distinct_peaks):
        distinct_peaks.append(peak)

with args.output.open("w", newline="") as destination:
    writer = csv.writer(destination)
    writer.writerow(
        (
            "rank", "BTJD_bin_center", "peak_above_local_reference_e_per_s",
            "peak_corrected_e_per_s", "before_shoulder_e_per_s",
            "after_shoulder_e_per_s", "shoulder_sigma_MAD_e_per_s", "peak_cadences",
        )
    )
    for rank, peak in enumerate(distinct_peaks, 1):
        writer.writerow((rank, *peak))

print(f"Ranked {len(rankable_peaks)} eligible bins and kept {len(distinct_peaks)} distinct peaks.")
