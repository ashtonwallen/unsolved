"""Check whether an isolated off-center event in one IRAS 100-um scan repeats."""

import numpy as np

from iras_scan_test import matched_filter, scan_data


def main():
    grid = np.linspace(-45, 45, 901)
    template = np.arange(-4, 4.01, 0.1)
    windows = [np.abs(grid) < 1.5, (grid <= -3.73) & (grid >= -5.45),
               (grid >= 3.73) & (grid <= 5.45)]
    print("width_arcmin,scans,center_peak_mjy,negative_offset_peak_mjy,positive_offset_peak_mjy,off_source_rms_mjy")
    for width in (1.8, 2.5, 3.2):
        gaussian = np.exp(-0.5 * (template / (width / 2.355))**2)
        results = {k: matched_filter(grid, scan_data(k, 100)[2], grid, template, gaussian)
                   for k in (5, 6, 7, 8, 9, 10, 12, 13, 14)}
        # Scan 11 has missing samples near the target and is omitted.
        for scans in ((5, 6, 7, 8, 9), (10, 12, 13, 14), (10, 13, 14), (12,)):
            weights = [results[k][1]**-2 for k in scans]
            mean = np.average([results[k][0] for k in scans], axis=0, weights=weights) * 1e3
            noise = mean[(np.abs(grid) > 10) & (np.abs(grid) < 37)]
            rms = 1.4826 * np.median(np.abs(noise - np.median(noise)))
            values = [mean[window].max() for window in windows] + [rms]
            print(f"{width},{'+'.join(map(str, scans))}," + ",".join(f"{value:.1f}" for value in values))


if __name__ == "__main__":
    main()
