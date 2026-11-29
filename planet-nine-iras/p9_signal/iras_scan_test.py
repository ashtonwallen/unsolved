from datetime import datetime
from pathlib import Path
import re
import sys

import numpy as np
from astropy.time import Time
from scipy.signal import correlate


HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "p9_orbit_check"))
from orbit_footprint import (  # noqa: E402
    IRAS_DIRECTION, MJD_YEAR_DAYS, coordinates, observer, orbit_family, propagate,
)


def scan_data(number, band=60):
    body = (HERE / f"scan{band}_{number}.tbl").read_text(encoding="utf-8-sig")
    headers = dict(re.findall(r"^\\(\w+)\s+=\s*(.*?)\s*$", body, flags=re.M))
    dt = datetime.strptime(headers["utcs_start"], "%m/%d/%y %H:%M:%S.%f")
    rows = [line.split() for line in body.splitlines() if line.startswith(" ") and line.strip()]
    xy = np.array([(float(row[0]), float(row[1])) for row in rows])
    return dt, float(headers["pa"]), xy, rows


def matched_filter(grid, scan, shift_grid, template_x, template_y):
    x, y = scan.T
    if np.any(np.diff(x) > 0.11):
        # Use the source neighborhood only if all scan samples are available.
        assert np.all(np.diff(x[(x > -25) & (x < 25)]) < 0.11)
    y = np.interp(grid, x, y)
    kernel_x = np.arange(-3, 3.01, 0.1)
    kernel_y = np.interp(kernel_x, template_x, template_y, left=0, right=0)
    # Local level and slope are free. Center and shape remain fixed.
    kernel_y -= np.polyval(np.polyfit(kernel_x, kernel_y, 1), kernel_x)
    filt = correlate(y, kernel_y, mode="same") / (kernel_y @ kernel_y)
    noise = filt[(np.abs(grid) > 10) & (np.abs(grid) < 37)]
    noise_sigma = 1.4826 * np.median(np.abs(noise - np.median(noise)))
    return np.interp(shift_grid, grid, filt), noise_sigma


def main():
    scans = [scan_data(number) for number in range(1, 13)]
    source_template = np.array([(float(row[0]), float(row[4])) for row in scans[3][3]
                                if len(row) == 6 and abs(float(row[0])) < 4])
    tx, ty = source_template.T
    tx += 0.15  # Fitted template peak listed in the SCANPI summary was -0.15'.
    ty /= np.max(ty)
    grid = np.linspace(-45, 45, 901)
    results = [matched_filter(grid, xy, grid, tx, ty) for _, _, xy, _ in scans]
    positions, velocities, epochs = orbit_family()
    # Regular subsample of the published-orbit grid. Treat both scans axis signs.
    positions, velocities, epochs = positions[::30], velocities[::30], epochs[::30]
    sat, svm = [np.zeros((2, len(epochs))) for _ in range(2)]
    calib = np.deg2rad(IRAS_DIRECTION[1])
    print("scan,UTC,pa_deg,central_fit_mJy,filter_noise_mJy,orbit_min_arcmin,orbit_max_arcmin")
    for index, ((dt, pa, _, _), (amplitudes, sigma)) in enumerate(zip(scans, results), 1):
        time = Time(dt)
        days = (time.tdb.jd - epochs) / MJD_YEAR_DAYS
        sky = propagate(positions, velocities, days) - observer(time)
        ra, dec = coordinates(sky)
        east = (ra - IRAS_DIRECTION[0]) * np.cos(calib) * 60
        north = (dec - IRAS_DIRECTION[1]) * 60
        angle = np.deg2rad(pa)
        along = east * np.sin(angle) + north * np.cos(angle)
        for j, sign in enumerate((-1, 1)):
            sat[j] += np.interp(sign * along, grid, amplitudes) / sigma**2
            svm[j] += 1 / sigma**2
        print(f"{index},{dt.isoformat()},{pa:.2f},{amplitudes[450]*1e3:.1f},"
              f"{sigma*1e3:.1f},{along.min():.2f},{along.max():.2f}")
    static_amplitude = sum(a[450] / s**2 for a, s in results) / svm[0, 0]
    print(f"stationary centered 60 um amplitude (mJy): {static_amplitude * 1e3:.1f}")
    print(f"best moving 60 um amplitudes (mJy; both scan sign conventions): {np.max(sat/svm, axis=1)*1e3}")
    print("Approximate matched-filter comparison. Scans from the same visit may be correlated;")
    print("common flux is evaluated without a cross-scan throughput correction.")


if __name__ == "__main__":
    main()
