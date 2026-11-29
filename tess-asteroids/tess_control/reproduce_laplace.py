"""Verify the TIC 81720355 / (4628) Laplace signal in TESS Sector 45."""

import csv
from datetime import datetime
import json
import os
from pathlib import Path

import numpy as np
from astropy.io import fits
from astropy.time import Time
from astropy.wcs import WCS
from scipy.ndimage import median_filter

HERE = Path(__file__).resolve().parent
os.environ.setdefault("MPLCONFIGDIR", str(HERE / "matplotlib-cache"))

import matplotlib.pyplot as plt
from matplotlib.colors import TwoSlopeNorm

PLOT_RANGE = (2540.50, 2541.20)
ASTEROID_CROSSING = (2540.72, 2541.05)
DIP_WINDOWS = ((2540.809, 2540.854), (2540.946, 2540.994))
JULIAN_OFFSET = 2457000


def median(series, subset):
    return np.nanmedian(series[subset], axis=0)


def load_observations():
    with fits.open(next(HERE.glob("*fast-tp.fits"))) as hdus:
        table = hdus[1].data
        use = (table["TIME"] >= PLOT_RANGE[0]) & (table["TIME"] <= PLOT_RANGE[1])
        use &= table["QUALITY"] == 0
        selected = table[use]
        wcs = WCS(hdus[2].header)
        masks = np.asarray(hdus[2].data)
        cube = np.asarray(selected["FLUX"])
        bg_cube = np.asarray(selected["FLUX_BKG"])
    with fits.open(next(HERE.glob("*fast-lc.fits"))) as hdus:
        table = hdus[1].data
        indices = np.searchsorted(table["CADENCENO"], selected["CADENCENO"])
        np.testing.assert_equal(table["CADENCENO"][indices], selected["CADENCENO"])
        published_flux = np.asarray(table["SAP_FLUX"][indices])
    return selected, cube, bg_cube, published_flux, masks, wcs


def asteroid_path(selected, wcs):
    raw = (HERE / "horizons_laplace_2m.txt").read_text(encoding="utf-8")
    table = raw.split("$$SOE")[1].split("$$EOE")[0]
    lines = list(csv.reader(line for line in table.splitlines() if line.strip()))
    dt = [datetime.strptime(row[0].strip(), "%Y-%b-%d %H:%M:%S") for row in lines]
    jd_utc = Time(dt, scale="utc").jd
    ra = np.array([float(row[3]) for row in lines])
    dec = np.array([float(row[4]) for row in lines])
    spacecraft_time = Time(JULIAN_OFFSET + selected["TIME"] - selected["TIMECORR"], format="jd", scale="tdb")
    source_ra = np.interp(spacecraft_time.utc.jd, jd_utc, ra)
    source_dec = np.interp(spacecraft_time.utc.jd, jd_utc, dec)
    x, y = wcs.all_world2pix(source_ra, source_dec, 0)
    return x, y


def draw_results(t, x, y, masks, image_residual, old_flux, fixed_flux, baseline, plot_file):
    fig = plt.figure(figsize=(10, 6.0), layout="constrained")
    grid = fig.add_gridspec(2, 3, height_ratios=(1.2, 1))
    target = np.argwhere(masks & 2)
    background = np.argwhere(masks & 4)
    for j, time in enumerate((2540.825, 2540.89, 2540.967)):
        ax = fig.add_subplot(grid[0, j])
        frame = median(image_residual, np.abs(t - time) < 0.01)
        panel = ax.imshow(frame, origin="lower", cmap="RdBu_r", norm=TwoSlopeNorm(vmin=-10, vcenter=0, vmax=30))
        ax.scatter(background[:, 1], background[:, 0], marker="s", s=170, lw=0.8, facecolors="none", edgecolors="#103a9f")
        ax.scatter(target[:, 1], target[:, 0], marker="s", s=170, lw=1.4, facecolors="none", edgecolors="#2d7520")
        in_stamp = (x > -0.3) & (y > -0.3) & (x < 10.3) & (y < 10.3)
        ax.plot(x[in_stamp], y[in_stamp], color="#4a1865", lw=1)
        k = np.argmin(np.abs(t - time))
        ax.scatter(x[k], y[k], s=44, lw=1.5, marker="x", c="#4a1865")
        ax.set_title(f"BTJD {time:.3f}")
        ax.set_xlabel("Pixel column")
        if j == 0:
            ax.set_ylabel("Pixel row")
    fig.colorbar(panel, ax=fig.axes, label="Calibrated residual (electrons/s)", shrink=0.8)
    ax = fig.add_subplot(grid[1, :])
    ax.axhline(baseline, c="0.40", lw=0.9, ls="--")
    for lo, hi in DIP_WINDOWS:
        ax.axvspan(lo, hi, color="0.8", alpha=0.35)
    ax.plot(t, median_filter(old_flux.astype(float), size=61), color="#945000", label="Published SPOC SAP")
    ax.plot(t, median_filter(fixed_flux.astype(float), size=61), color="#185e80", label="Clean background estimate")
    ax.set(xlabel="TESS Barycentric Julian Date", ylabel="Aperture flux (electrons/s)", xlim=PLOT_RANGE)
    ax.legend(loc="lower left")
    fig.suptitle("The known Laplace transit-like artifact in TESS Sector 45")
    fig.savefig(plot_file, dpi=155)


def main():
    cadence, cube, bg, published, masks, wcs = load_observations()
    time = cadence["TIME"]
    x, y = asteroid_path(cadence, wcs)
    xd, yd = np.meshgrid(np.arange(cube.shape[2]), np.arange(cube.shape[1]))
    separation = np.hypot(x[:, None, None] - xd, y[:, None, None] - yd)
    cross = (time >= ASTEROID_CROSSING[0]) & (time <= ASTEROID_CROSSING[1])
    outside = ~cross
    target_mask = (masks & 2) != 0
    sky_mask = (masks & 4) != 0
    kept_background = sky_mask & (separation.min(axis=0) >= 2.3)
    calibrated = cube + bg
    residual = calibrated - median(calibrated, outside)
    new_background = np.nanmedian(residual[:, kept_background], axis=1) * target_mask.sum()
    raw_target = np.nansum(calibrated[:, target_mask], axis=1)
    cleaned = raw_target - new_background
    cleaned += median(published, outside) - median(cleaned, outside)

    aperture_flux = np.nansum(cube[:, target_mask], axis=1)
    result = {
        "sector": 45,
        "tic": 81720355,
        "asteroid": "4628 Laplace",
        "source_pixels": int(target_mask.sum()),
        "original_background_pixels": int(sky_mask.sum()),
        "clean_background_pixels": int(kept_background.sum()),
        "original_outside_median": float(median(published, outside)),
        "aperture_minus_SAP_max_absolute": float(np.nanmax(np.abs(aperture_flux - published))),
        "nearest_source_pixel_center_distance_pixels": float(separation[:, target_mask].min()),
        "dips": [],
    }
    for lo, hi in DIP_WINDOWS:
        population = (time >= lo) & (time <= hi)
        cleaned_change = median(cleaned, population) - median(cleaned, outside)
        published_change = median(published, population) - median(published, outside)
        result["dips"].append({
            "btjd_window": [lo, hi],
            "quality_zero_cadences": int(population.sum()),
            "published_delta_electrons_s": float(published_change),
            "cleaned_delta_electrons_s": float(cleaned_change),
            "cleaned_shift_minus_SAP_shift_electrons_s": float(cleaned_change - published_change),
        })
    text = json.dumps(result, indent=2)
    (HERE / "laplace_result.json").write_text(text + "\n", encoding="utf-8")
    print(text)
    draw_results(time, x, y, masks, residual, published, cleaned, median(published, outside), HERE / "laplace_control.png")


if __name__ == "__main__":
    main()
