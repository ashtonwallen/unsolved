"""Check a JPL track in a larger TESS full-frame image cutout."""

import argparse
from io import BytesIO
import json
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import requests
from astropy.io import fits
from astropy.time import Time
from astropy.wcs import WCS

from track_pixels import HERE, JULIAN_OFFSET, horizon_predictions, measurement, plot_image, plt


def cutout(label, ra, dec, sector, size):
    path = HERE / "fits" / f"{label}-ffi.fits"
    if path.exists():
        return path
    path.parent.mkdir(parents=True, exist_ok=True)
    parameters = {"ra": ra, "dec": dec, "x": size, "y": size, "sector": sector}
    url = "https://mast.stsci.edu/tesscut/api/v0.1/astrocut"
    response = requests.get(url, params=parameters, timeout=(10, 115))
    response.raise_for_status()
    with ZipFile(BytesIO(response.content)) as package:
        name = next(name for name in package.namelist() if name.endswith(".fits"))
        path.write_bytes(package.read(name))
    return path


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("label")
    p.add_argument("ra", type=float)
    p.add_argument("dec", type=float)
    p.add_argument("sector", type=int)
    p.add_argument("btjd", type=float)
    p.add_argument("asteroid", type=int)
    p.add_argument("--pixel-size", type=int, default=23)
    p.add_argument("--hours", type=float, nargs="+", default=[-4, -2, 0, 2, 4])
    args = p.parse_args()
    path = cutout(args.label, args.ra, args.dec, args.sector, args.pixel_size)
    with fits.open(path) as file:
        table = file["PIXELS"].data
        within = (np.abs(table["TIME"] - args.btjd) < 1.5) & (table["QUALITY"] == 0)
        relevant = table[within]
        wcs = WCS(file["APERTURE"].header)
    elapsed = 24 * (relevant["TIME"] - args.btjd)
    reference = (np.abs(elapsed) > 12) & (np.abs(elapsed) < 28)
    sampled = np.abs(elapsed) < 11
    utc = Time(JULIAN_OFFSET + relevant["TIME"][sampled] - relevant["TIMECORR"][sampled],
               format="jd", scale="tdb").utc.jd
    source = np.asarray(relevant["FLUX"])
    background = source - np.nanmedian(source[reference], axis=0)
    quiet_offset = np.nanmedian(background, axis=(1, 2))
    residual = background - quiet_offset[:, None, None]
    residual = residual[sampled]
    ra, dec = horizon_predictions(args.asteroid, utc, HERE / f"{args.label}-ffi-horizons.txt")
    x, y = wcs.all_world2pix(ra, dec, 0)
    center_x, center_y = wcs.all_world2pix(args.ra, args.dec, 0)
    target = np.zeros(residual.shape[1:], dtype=bool)
    xx = int(round(float(center_x)))
    yy = int(round(float(center_y)))
    target[yy, xx] = True
    elapsed = elapsed[sampled]
    measurements = []
    for time in args.hours:
        evidence = measurement(residual, elapsed, x, y, time, 0.43)
        if evidence is None:
            continue
        proof, frame = evidence
        px, py = proof["predicted_xy"]
        proof["asteroid_distance_from_target_pixels"] = float(np.hypot(px - center_x, py - center_y))
        rr, cc = np.indices(frame.shape)
        local_ring = (np.hypot(rr - py, cc - px) >= 1.9) & (np.hypot(rr - py, cc - px) < 4.5)
        local_median = np.nanmedian(frame[local_ring])
        local_mad = np.nanmedian(np.abs(frame[local_ring] - local_median))
        peak_x, peak_y = proof["peak_xy_within_1p45px search radius"]
        proof["local_ring_median_e_s"] = float(local_median)
        proof["local_ring_robust_scatter_e_s"] = float(1.4826 * local_mad)
        proof["track_peak_minus_ring_median_e_s"] = float(frame[peak_y, peak_x] - local_median)
        measurements.append((proof, frame))
    serialized = json.dumps({
        "asteroid_number": args.asteroid, "sector": args.sector, "cutout": path.name,
        "btjd": args.btjd, "target_xy": [float(center_x), float(center_y)],
        "measurements": [proof for proof, _ in measurements],
    }, indent=2)
    print(serialized, flush=True)
    (HERE / f"{args.label}-ffi-metrics.json").write_text(serialized + "\n", encoding="utf-8")
    if measurements:
        fig, axes = plt.subplots(1, len(measurements), figsize=(3 * len(measurements), 3.25), layout="constrained")
        max_brightness = max(2, max(np.nanpercentile(data, 99) for _, data in measurements))
        for ax, (proof, frame) in zip(np.atleast_1d(axes), measurements):
            image = plot_image(ax, frame, proof, target, np.zeros_like(target), x, y, max_brightness)
        fig.colorbar(image, ax=np.atleast_1d(axes).tolist(), label="Residual electrons/s", shrink=0.8)
        fig.suptitle(f"TESS Sector {args.sector} full-frame cutouts and predicted path of ({args.asteroid})")
        fig.savefig(HERE / f"{args.label}-ffi-track.png", dpi=150)


if __name__ == "__main__":
    main()
