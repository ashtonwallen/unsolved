"""Reproduce the (486) Cremona match and background test for TESS TOI 225.01."""

import argparse
import csv
import json
from pathlib import Path

from astropy.io import fits
from astropy.time import Time
from astropy.wcs import WCS
import matplotlib.pyplot as plt
from matplotlib.colors import TwoSlopeNorm
import numpy as np


EVENT = 1355.118626
PHASES = (-2.5, -1.5, -0.5, 0.5, 1.5, 2.0)


def read_track(path, wcs):
    table = path.read_text(encoding="utf-8").split("$$SOE")[1].split("$$EOE")[0]
    rows = [row.split(",") for row in table.strip().splitlines()]
    days = Time(
        [row[0].strip().replace("Aug", "08") for row in rows],
        format="iso",
        scale="utc",
    ).jd
    x, y = wcs.world_to_pixel_values(
        [float(row[3]) for row in rows],
        [float(row[4]) for row in rows],
    )
    return days, x, y


def relative_ppm(y, baseline):
    return 1e6 * (y / np.median(y[baseline]) - 1)


def run(tpf_path, lightcurve_path, horizons_path, output):
    with fits.open(tpf_path) as hdus:
        rows = hdus[1].data
        good = np.isfinite(rows["TIME"]) & (rows["QUALITY"] == 0)
        time = np.array(rows["TIME"][good], dtype=float)
        corr = np.array(rows["TIMECORR"][good], dtype=float)
        flux = rows["FLUX"][good].astype(float)
        back = rows["FLUX_BKG"][good].astype(float)
        cadence = rows["CADENCENO"][good]
        wcs = WCS(hdus[2].header)
        aperture = (hdus[2].data & 2) != 0
        pipeline_background_pixels = (hdus[2].data & 4) != 0
    with fits.open(lightcurve_path) as hdus:
        rows = hdus[1].data
        sap_rows = np.searchsorted(rows["CADENCENO"], cadence)
        if not np.array_equal(rows["CADENCENO"][sap_rows], cadence):
            raise ValueError("Target pixels and light curve have different cadence numbers")
        sap = rows["SAP_FLUX"][sap_rows].astype(float)
        pdc = rows["PDCSAP_FLUX"][sap_rows].astype(float)
        sap_back = rows["SAP_BKG"][sap_rows].astype(float)

    hours = 24 * (time - EVENT)
    jd_utc = Time(time - corr + 2457000.0, format="jd", scale="tdb").utc.jd
    track_jd, track_x, track_y = read_track(horizons_path, wcs)
    x = np.interp(jd_utc, track_jd, track_x, left=np.nan, right=np.nan)
    y = np.interp(jd_utc, track_jd, track_y, left=np.nan, right=np.nan)
    yy, xx = np.indices(aperture.shape)
    baseline = ((hours > -12) & (hours < -5)) | ((hours > 6) & (hours < 12))
    calibrated = flux + back
    reference = np.nanmedian(calibrated[baseline], axis=0)
    residual = calibrated - reference

    star_x, star_y = wcs.world_to_pixel_values(343.88039, -24.409733)
    away_from_star = np.hypot(xx - star_x, yy - star_y) > 4
    # This mask is chosen geometrically from the orbit and stays fixed over the event.
    # Use a finer interpolated path so the minimum is meaningful between Horizons samples.
    curve_jd = np.linspace(track_jd[0], track_jd[-1], 401)
    orbit_x = np.interp(curve_jd, track_jd, track_x)
    orbit_y = np.interp(curve_jd, track_jd, track_y)
    distance = np.hypot(xx - orbit_x[:, None, None], yy - orbit_y[:, None, None])
    safe = (distance.min(axis=0) > 2.5) & away_from_star
    clean_background = np.nanmedian(residual[:, safe], axis=1)
    residual -= clean_background[:, None, None]
    reconstructed = np.sum(calibrated[:, aperture], axis=1)
    cleaned = reconstructed - clean_background * aperture.sum()
    curves = {
        "archived_sap": relative_ppm(sap, baseline),
        "archived_pdcsap": relative_ppm(pdc, baseline),
        "clean_fixed_background": relative_ppm(cleaned, baseline),
    }
    result = []
    panels = []
    for offset in PHASES:
        chosen = np.abs(hours - offset) < 0.18
        image = np.nanmedian(residual[chosen], axis=0)
        px, py = np.nanmedian(x[chosen]), np.nanmedian(y[chosen])
        neighbourhood = np.hypot(xx - px, yy - py) < 2
        obs_y, obs_x = np.unravel_index(
            np.nanargmax(np.where(neighbourhood, image, -np.inf)), image.shape
        )
        ranked_peak = 1 + np.count_nonzero(image > image[obs_y, obs_x])
        result.append({
            "hours_from_event": offset,
            "predicted_x": float(px),
            "predicted_y": float(py),
            "observed_peak_x": int(obs_x),
            "observed_peak_y": int(obs_y),
            "separation_pixels": float(np.hypot(px - obs_x, py - obs_y)),
            "peak_electrons_per_second": float(image[obs_y, obs_x]),
            "peak_brightness_rank_in_stamp": int(ranked_peak),
            "peak_pixel_in_pipeline_background_mask": bool(pipeline_background_pixels[obs_y, obs_x]),
        })
        panels.append((image, px, py))
    with (output / "cremona-track.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=result[0].keys())
        writer.writeheader()
        writer.writerows(result)
    with (output / "cremona-lightcurve.csv").open("w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(("btjd_tdb", *curves, "archived_sap_bkg_electrons_per_second"))
        keep = np.abs(hours) <= 12
        writer.writerows(zip(time[keep], *[curve[keep] for curve in curves.values()], sap_back[keep]))
    central = (hours > -0.5) & (hours < 1)
    mid = (hours > 0.35) & (hours < 0.65)
    sensitivity = {}
    for clearance in (2.0, 2.5, 3.0):
        alternate = (distance.min(axis=0) > clearance) & away_from_star
        alternate_background = np.nanmedian(calibrated[:, alternate] - reference[alternate], axis=1)
        alternate_clean = reconstructed - alternate_background * aperture.sum()
        sensitivity[str(clearance)] = {
            "background_pixels": int(alternate.sum()),
            "central_median_ppm": float(np.median(relative_ppm(alternate_clean, baseline)[central])),
        }
    metrics = {
        "event_btjd": EVENT,
        "aperture_pixels": int(aperture.sum()),
        "clean_background_pixels": int(safe.sum()),
        "quality_zero_baseline_cadences": int(baseline.sum()),
        "archived_median_bg_difference_electrons_per_second": float(
            np.median(sap_back[central]) - np.median(sap_back[baseline])
        ),
        "central_median_ppm": {
            name: float(np.median(curve[central])) for name, curve in curves.items()
        },
        "plus_half_hour_median_ppm": {
            name: float(np.median(curve[mid])) for name, curve in curves.items()
        },
        "max_tested_track_separation_pixels": max(row["separation_pixels"] for row in result),
        "clearance_sensitivity_pixels": sensitivity,
    }
    print(json.dumps(metrics, indent=2))
    (output / "cremona-metrics.json").write_text(json.dumps(metrics, indent=2) + "\n")

    fig = plt.figure(figsize=(12, 6.8), facecolor="white", layout="constrained")
    grid = fig.add_gridspec(2, 6, height_ratios=(1, 1.45))
    for i, ((image, px, py), offset) in enumerate(zip(panels, PHASES)):
        ax = fig.add_subplot(grid[0, i])
        ax.imshow(
            image, origin="lower", cmap="RdBu_r",
            norm=TwoSlopeNorm(vmin=-30, vcenter=0, vmax=110),
        )
        ax.contour(aperture, levels=[0.5], colors=["#777777"], linewidths=0.85)
        ax.plot(px, py, marker="+", color="#ffbc21", markersize=11, markeredgewidth=1.45)
        ax.set_title(f"{offset:+.1f} h", fontsize=10)
        ax.set(xticks=[], yticks=[])
    ax = fig.add_subplot(grid[1, :])
    span = np.abs(hours) <= 5
    ax.scatter(
        hours[span], curves["archived_sap"][span] / 1e4, s=11,
        color="#a52618", alpha=0.64, label="Archived TESS photometry",
    )
    ax.scatter(
        hours[span], curves["clean_fixed_background"][span] / 1e4, s=11,
        color="#005ba6", alpha=0.65, label="Stable background pixels",
    )
    ax.axhline(0, lw=1, color="#888888")
    ax.axvline(0, lw=0.85, ls=":", color="#333333")
    ax.set(xlabel="Hours from reported event midpoint", ylabel="Relative flux change (%)")
    ax.legend(frameon=False, loc="lower left")
    fig.suptitle("Asteroid (486) Cremona in the TESS images of TOI 225.01", fontsize=15)
    ax.set_title("Difference images above. Yellow crosses mark predicted positions. Gray outlines show the stellar aperture.", fontsize=10)
    fig.savefig(output / "cremona-control.png", dpi=180)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data_dir", type=Path, nargs="?", default=Path(__file__).resolve().parent)
    args = parser.parse_args()
    d = args.data_dir
    run(
        next(d.glob("*_tp.fits")), next(d.glob("*_lc.fits")),
        d / "cremona-horizons.txt", d,
    )


if __name__ == "__main__":
    main()
