"""Check archival repeat dips and localize the two events of TOI 5564.01."""

import json
import os
from pathlib import Path

from astropy.io import fits
from astropy.wcs import WCS
import numpy as np

HERE = Path(__file__).resolve().parent
os.environ.setdefault("MPLCONFIGDIR", str(HERE / "matplotlib-cache"))

import matplotlib.pyplot as plt
from matplotlib.colors import TwoSlopeNorm

EVENTS = (
    ("772.02", 10, 2458569.4424147, 4.31058, "tess2019085135100-s0010-0000000286864983-0140-s_lc.fits"),
    ("772.02", 37, 2459313.643175, 4.31058, "tess2021091135823-s0037-0000000286864983-0208-s_lc.fits"),
    ("772.02", 64, 2460057.8439353, 4.31058, "tess2023096110322-s0064-0000000286864983-0257-s_lc.fits"),
    ("772.02", 90, 2460769.700648, 4.31058, "tess2025071122000-s0090-0000000286864983-0287-s_lc.fits"),
    ("772.02", 101, 2461125.626702, 4.31058, "tess2026060005000-s0101-0000000286864983-0303-s_lc.fits"),
    ("4326.01", 2, 2458363.771288, 4.14742, "tess2018234235059-s0002-0000000303586471-0121-s_lc.fits"),
    ("4326.01", 69, 2460189.85032042, 4.14742, "tess2023237165326-s0069-0000000303586471-0264-s_lc.fits"),
    ("5564.01", 19, 2458840.5352, 6.888856, "hlsp_qlp_tess_ffi_s0019-0000000127505658_tess_v01_llc.fits"),
    ("5564.01", 59, 2459936.322499, 6.888856, "hlsp_qlp_tess_ffi_s0059-0000000127505658_tess_v01_llc.fits"),
    ("5564.01", 59, 2459936.322499, 6.888856, "tess2022330142927-s0059-0000000127505658-0248-s_lc.fits"),
)

PIXEL_PRODUCTS = (
    (19, 1840.5352, "tic127505658_s19_ffic.fits", False),
    (59, 2936.322499, "tess2022330142927-s0059-0000000127505658-0248-s_tp.fits", True),
)
TIC_POSITION = 80.947217, 35.417549


def subsets(time, duration_hours):
    duration_days = duration_hours / 24
    return np.abs(time) < duration_days / 2, (np.abs(time) > duration_days / 1.4) & (np.abs(time) < 0.55)


def measure_event(toi, sector, epoch, hours, filename):
    with fits.open(HERE / filename) as hdus:
        table = hdus[1].data
        origin = hdus[1].header["BJDREFI"] + hdus[1].header.get("BJDREFF", 0)
        times = table["TIME"].astype(float) + origin
        relative = times - epoch
        quality = table["QUALITY"]
        event, side = subsets(relative, hours)
        cflag, nflag = np.unique(quality[event], return_counts=True)
        result = {
            "toi": toi,
            "sector": sector,
            "central_bjd_tdb": epoch,
            "duration_hours": hours,
            "light_curve": filename,
            "quality_flags_in_event": {str(flag): int(n) for flag, n in zip(cflag, nflag)},
            "crowdsap": hdus[1].header.get("CROWDSAP"),
            "flux_columns": {},
        }
        good = (quality == 0) & np.isfinite(relative)
        for name in ("SAP_FLUX", "PDCSAP_FLUX", "KSPSAP_FLUX", "DET_FLUX"):
            if name not in table.names:
                continue
            flux = table[name].astype(float)
            inside = event & good & np.isfinite(flux)
            outside = side & good & np.isfinite(flux)
            if inside.sum() < 2 or outside.sum() < 3:
                continue
            baseline = np.polyval(np.polyfit(relative[outside], flux[outside], deg=1), relative)
            deficit = 1e6 * (1 - flux / baseline)
            result["flux_columns"][name] = {
                "median_depth_ppm": float(np.median(deficit[inside])),
                "quality_zero_event_count": int(inside.sum()),
                "quality_zero_baseline_count": int(outside.sum()),
            }
    return result


def difference_image(sector, btjd, filename, correct_pointing):
    with fits.open(HERE / filename) as hdus:
        table = hdus[1].data
        time = table["TIME"].astype(float) - btjd
        near = (table["QUALITY"] == 0) & np.isfinite(time) & (np.abs(time) < 0.55)
        time = time[near]
        values = table["FLUX"][near].astype(float)
        values -= np.nanmedian(values, axis=(1, 2))[:, None, None]
        height, width = values.shape[1:]
        values = values.reshape(len(time), -1)
        covariates = [np.ones(len(time)), time]
        if correct_pointing:
            covariates.extend(table[column][near].astype(float) for column in ("POS_CORR1", "POS_CORR2"))
        design = np.column_stack(covariates)
        event, side = subsets(time, 6.888856)
        coeff = np.linalg.lstsq(design[side], values[side], rcond=None)[0]
        difference = np.nanmedian(design[event] @ coeff - values[event], axis=0).reshape(height, width)
        peak_row, peak_col = np.unravel_index(np.nanargmax(difference), difference.shape)
        star_col, star_row = WCS(hdus[2].header).all_world2pix(*TIC_POSITION, 0)
        details = {
            "sector": sector,
            "btjd": btjd,
            "pixel_product": filename,
            "target_xy": [float(star_col), float(star_row)],
            "strongest_fading_pixel_xy": [int(peak_col), int(peak_row)],
            "predicted_target_to_strongest_fading_pixel_center": float(np.hypot(star_col - peak_col, star_row - peak_row)),
            "quality_zero_event_count": int(event.sum()),
            "quality_zero_baseline_count": int(side.sum()),
        }
    return details, difference


def plot_difference(results, arrays):
    fig, axes = plt.subplots(1, 2, figsize=(8.4, 4.3), layout="constrained")
    for ax, record, image in zip(axes, results, arrays):
        center = record["target_xy"]
        peak = np.nanmax(image)
        panel = ax.imshow(image, cmap="RdBu_r", norm=TwoSlopeNorm(vmin=-peak, vcenter=0, vmax=peak), origin="lower")
        ax.scatter(*center, c="black", marker="x", s=60, label="Catalog position")
        if ax == axes[0]:
            ax.legend(loc="upper right")
        ax.set(title=f"Sector {record['sector']} · BTJD {record['btjd']:.4f}", xlabel="Pixel column", ylabel="Pixel row")
        fig.colorbar(panel, ax=ax, shrink=0.68, label="Flux deficit (electrons/s)")
    fig.suptitle("Flux loss near TOI 5564.01 in two TESS sectors")
    fig.savefig(HERE / "toi_5564_repeat_pixels.png", dpi=160)


def main():
    event_checks = [measure_event(*event) for event in EVENTS]
    records, images = zip(*(difference_image(*event) for event in PIXEL_PRODUCTS))
    plot_difference(records, images)
    data = {"light_curve_checks": event_checks, "toi_5564_pixel_checks": records}
    report = json.dumps(data, indent=2)
    (HERE / "repeat_event_results.json").write_text(report + "\n", encoding="utf-8")
    print(report)


if __name__ == "__main__":
    main()
