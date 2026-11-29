"""Compare a TESS pixel movie and aperture light curve with a JPL asteroid track."""

import argparse
import csv
import json
import os
from pathlib import Path

import numpy as np
import requests
from astropy.io import fits
from astropy.time import Time
from astropy.wcs import WCS
from scipy.ndimage import median_filter

from mast_download import HERE, download, product_keys


os.environ.setdefault("MPLCONFIGDIR", str(HERE / "matplotlib-cache"))
import matplotlib.pyplot as plt
from matplotlib.colors import TwoSlopeNorm


HORIZONS = "https://ssd.jpl.nasa.gov/api/horizons.api"
JULIAN_OFFSET = 2457000


def observations(tic, sector, midpoint, range_hours):
    products = product_keys(tic, sector)
    lc, tpf = (download(*products["s", kind], HERE / "fits") for kind in ("lc", "tp"))
    with fits.open(tpf) as hdus:
        table = hdus[1].data
        subset = (np.abs(table["TIME"] - midpoint) < range_hours / 24) & (table["QUALITY"] == 0)
        pixels = table[subset]
        aperture = hdus["APERTURE"]
        mask = aperture.data.copy()
        wcs = WCS(aperture.header)
    with fits.open(lc) as hdus:
        table = hdus[1].data
        indices = np.searchsorted(table["CADENCENO"], pixels["CADENCENO"])
        if not np.array_equal(table["CADENCENO"][indices], pixels["CADENCENO"]):
            raise RuntimeError("The two SPOC products disagree on cadence numbers")
        curve = table[indices]
    return pixels, curve, mask, wcs, tpf.name, lc.name


def horizon_predictions(asteroid, spacecraft_utc, save):
    start = Time(np.min(spacecraft_utc) - 1 / 1440, format="jd").iso
    stop = Time(np.max(spacecraft_utc) + 9 / 1440, format="jd").iso
    parameters = {
        "format": "json", "COMMAND": f"'{asteroid};'", "CENTER": "'500@-95'",
        "EPHEM_TYPE": "'OBSERVER'", "TIME_TYPE": "'UT'",
        "START_TIME": f"'{start}'", "STOP_TIME": f"'{stop}'", "STEP_SIZE": "'8m'",
        "QUANTITIES": "'1,3,9,20'", "CSV_FORMAT": "'YES'", "TIME_DIGITS": "'FRACSEC'",
        "ANG_FORMAT": "'DEG'",
    }
    if save.exists():
        data = save.read_text(encoding="utf-8")
    else:
        response = requests.get(HORIZONS, params=parameters, timeout=32)
        response.raise_for_status()
        data = response.json().get("result", "")
        if "$$SOE" not in data:
            raise RuntimeError(data)
        save.write_text(data, encoding="utf-8")
    table = data.split("$$SOE")[1].split("$$EOE")[0]
    rows = [row for row in csv.reader(table.splitlines()) if row]
    sample_times = Time.strptime([row[0].strip() for row in rows], "%Y-%b-%d %H:%M:%S.%f", scale="utc")
    sample_ras = np.unwrap(np.radians([float(row[3]) for row in rows]))
    sample_decs = np.array([float(row[4]) for row in rows])
    if np.min(spacecraft_utc) < np.min(sample_times.jd) or np.max(spacecraft_utc) > np.max(sample_times.jd):
        raise ValueError("The stored Horizons ephemeris does not cover the observations")
    return np.degrees(np.interp(spacecraft_utc, sample_times.jd, sample_ras)) % 360, np.interp(spacecraft_utc, sample_times.jd, sample_decs)


def light_curves(pixels, mask, x, y, hour, duration):
    cube = np.asarray(pixels["FLUX"])
    calibrated = cube + pixels["FLUX_BKG"]
    source = (mask & 2) != 0
    sky = (mask & 4) != 0
    yy, xx = np.indices(source.shape)
    separation = np.hypot(x[:, None, None] - xx, y[:, None, None] - yy)
    kept_background = sky & (separation.min(axis=0) >= 2.1)
    if np.sum(kept_background) < 4:
        raise RuntimeError("Too few background pixels left after masking the track")
    outside = np.abs(hour) >= max(3.2, duration / 2 + 1.2)
    if np.sum(outside) < 10:
        raise RuntimeError("Too few reference cadences")
    residual = calibrated - np.nanmedian(calibrated[outside], axis=0)
    replacement_background = np.nanmedian(residual[:, kept_background], axis=1) * np.sum(source)
    cleaned = np.nansum(calibrated[:, source], axis=1) - replacement_background
    sap = np.nansum(cube[:, source], axis=1)
    cleaned += np.nanmedian(sap[outside]) - np.nanmedian(cleaned[outside])
    return residual, sap, cleaned, outside, source, sky, kept_background, separation


def measurement(residual, hour, x, y, when, width):
    use = np.abs(hour - when) < width
    if not np.any(use):
        return None
    predicted_x, predicted_y = np.nanmedian(x[use]), np.nanmedian(y[use])
    frame = np.nanmedian(residual[use], axis=0)
    rad = np.hypot(np.arange(frame.shape[1])[None, :] - predicted_x,
                   np.arange(frame.shape[0])[:, None] - predicted_y)
    subset = np.where(rad <= 1.45, frame, np.nan)
    if not np.isfinite(subset).any():
        return None
    y_peak, x_peak = np.unravel_index(np.nanargmax(subset), frame.shape)
    signal = float(frame[y_peak, x_peak] - np.nanmedian(frame))
    peak = tuple(map(int, (x_peak, y_peak)))
    return {
        "hour": float(when),
        "predicted_xy": [float(predicted_x), float(predicted_y)],
        "peak_xy_within_1p45px search radius": peak,
        "offset_px": float(rad[y_peak, x_peak]),
        "local_peak_above_median_e_per_s": signal,
        "cadences": int(use.sum()),
    }, frame


def plot_image(ax, frame, proof, source, sky, x, y, color_limit):
    max_value = max(1, color_limit)
    image = ax.imshow(frame, origin="lower", cmap="RdBu_r",
                      norm=TwoSlopeNorm(vmin=-max_value * 0.45, vcenter=0, vmax=max_value))
    for mask, color in ((sky, "#2c6baf"), (source, "#277625")):
        yy, xx = np.where(mask)
        ax.scatter(xx, yy, marker="s", s=150, lw=0.7, facecolors="none", edgecolors=color)
    ax.plot(x, y, color="#3b145b", lw=0.8, alpha=0.7)
    ax.scatter(*proof["predicted_xy"], color="#3b145b", marker="x", s=55, lw=1.9)
    ax.set(xlim=(-0.5, frame.shape[1] - 0.5), ylim=(-0.5, frame.shape[0] - 0.5),
           title=f"{proof['hour']:+.1f} h from dip")
    return image


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("tic", type=int)
    parser.add_argument("sector", type=int)
    parser.add_argument("btjd", type=float)
    parser.add_argument("duration", type=float, help="Approximate dip duration in hours")
    parser.add_argument("asteroid", type=int, help="Numbered asteroid")
    parser.add_argument("--label", required=True)
    parser.add_argument("--range-hours", type=float, default=9)
    args = parser.parse_args()

    pixels, curve, mask, wcs, tpf_name, lc_name = observations(
        args.tic, args.sector, args.btjd, args.range_hours
    )
    hour = 24 * (pixels["TIME"] - args.btjd)
    utc = Time(JULIAN_OFFSET + pixels["TIME"] - pixels["TIMECORR"], format="jd", scale="tdb").utc.jd
    ra, dec = horizon_predictions(args.asteroid, utc, HERE / f"{args.label}-horizons.txt")
    x, y = wcs.all_world2pix(ra, dec, 0)
    residual, sap, cleaned, outside, source, sky, kept, separation = light_curves(
        pixels, mask, x, y, hour, args.duration
    )
    frame_distance = np.hypot(x - np.clip(x, 0, source.shape[1] - 1),
                              y - np.clip(y, 0, source.shape[0] - 1))
    available = frame_distance < 0.95
    if np.any(available):
        times = np.linspace(hour[available].min() + 0.15, hour[available].max() - 0.15, 5)
    else:
        times = [-2, -1, 0, 1, 2]
    extracted = [m for t in times if (m := measurement(residual, hour, x, y, t, 0.22)) is not None]
    central = np.abs(hour) <= args.duration / 2
    baseline = np.nanmedian(sap[outside])
    delta = lambda flux: float(np.nanmedian(flux[central]) - np.nanmedian(flux[outside]))
    details = {
        "tic": args.tic, "sector": args.sector, "btjd": args.btjd, "duration_hours": args.duration,
        "asteroid_number": args.asteroid, "tpf": tpf_name, "lc": lc_name,
        "original_background_pixels": int(sky.sum()), "retained_background_pixels": int(kept.sum()),
        "min_distance_to_source_pixel_center_px": float(separation[:, source].min()),
        "min_distance_to_background_pixel_center_px": float(separation[:, sky].min()),
        "fits_sap_reconstruction_max_abs_e_s": float(np.nanmax(np.abs(curve["SAP_FLUX"] - sap))),
        "dip_in_published_sap_ppm": 1e6 * delta(sap) / float(baseline),
        "dip_after_background_removal_ppm": 1e6 * delta(cleaned) / float(baseline),
        "original_background_change_e_s": delta(curve["SAP_BKG"]),
        "track_image_samples": [m[0] for m in extracted],
    }
    serialized = json.dumps(details, indent=2)
    (HERE / f"{args.label}-pixels.json").write_text(serialized + "\n", encoding="utf-8")
    print(serialized, flush=True)

    count = max(1, len(extracted))
    figure = plt.figure(figsize=(max(8, count * 2.25), 5.7), layout="constrained")
    grid = figure.add_gridspec(2, count, height_ratios=(1, 1.25))
    if extracted:
        color_limit = np.nanmax([np.nanpercentile(frame, 99.4) for _, frame in extracted])
        axes = []
        for index, (proof, frame) in enumerate(extracted):
            axis = figure.add_subplot(grid[0, index])
            image = plot_image(axis, frame, proof, source, sky, x, y, color_limit)
            axes.append(axis)
        figure.colorbar(image, ax=axes, label="Residual electrons/s")
    light_curve = figure.add_subplot(grid[1, :])
    light_curve.axvspan(-args.duration / 2, args.duration / 2, color="#ebebeb")
    light_curve.axhline(0, color="0.6", lw=0.8)
    light_curve.plot(hour, 1e6 * (median_filter(sap, 11) / baseline - 1),
                     c="#945000", label="SPOC simple aperture photometry")
    light_curve.plot(hour, 1e6 * (median_filter(cleaned, 11) / baseline - 1),
                     c="#185e80", label="Re-estimated with track masked")
    light_curve.set(xlabel="Hours from published dip center", ylabel="Relative flux (ppm)")
    light_curve.legend(loc="best")
    figure.suptitle(f"TIC {args.tic} with JPL track for asteroid ({args.asteroid})")
    figure.savefig(HERE / f"{args.label}-comparison.png", dpi=145)


if __name__ == "__main__":
    main()
