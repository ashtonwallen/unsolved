"""2010 SPT-SZ coverage and conditional moving source photometry.

Run: uv run --python 3.13 --with astropy --with scipy --with matplotlib python spt_sz_check.py
Maps, source catalog, and source profiles:
https://lambda.gsfc.nasa.gov/product/spt/spt_everett2020_ps_catalog_get.html
Window in Table 5 of https://lss.fnal.gov/archive/2022/pub/fermilab-pub-22-769-ppd.pdf
"""

import csv
from pathlib import Path
import sys

from astropy.io import fits
from astropy.time import Time
from astropy.wcs import WCS
import numpy as np
from scipy.ndimage import map_coordinates
from scipy.optimize import brentq
from scipy.signal import fftconvolve


ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT.parent / "p9_orbit_check"))
import orbit_footprint as orbit


OBS_DATES = ("2010-06-19", "2010-07-28")


def iras_blackbody():
    c_um_ghz = 299792.458
    h_over_k_ghz = 0.04799243073
    sed = lambda ghz, t: ghz**3 / np.expm1(h_over_k_ghz * ghz / t)
    f60, f100 = c_um_ghz / 60, c_um_ghz / 100
    temp = brentq(lambda t: sed(f60, t) / sed(f100, t) - 0.24 / 0.52, 10, 100)
    return temp, {f: 520 * sed(f, temp) / sed(f100, temp)
                  for f in (90, 95, 150, 220, 353, 545, 857)}


def spt_tracks(wcs):
    pos, vel, epochs = orbit.orbit_family()
    chosen = np.linspace(0, len(pos) - 1, 4000, dtype=int)
    pos, vel, epochs = pos[chosen], vel[chosen], epochs[chosen]
    days = np.linspace(*Time(OBS_DATES).jd, 40)
    tracks = []
    for jd in days:
        t = Time(jd, format="jd")
        sky = orbit.propagate(pos, vel, (t.tdb.jd - epochs) / 365.25) - orbit.observer(t)
        ras, decs = orbit.coordinates(sky)
        tracks.append(np.array(wcs.world_to_pixel_values(ras, decs)).T)
    return np.asarray(tracks)


def make_profile(kernel, trajectory_xy):
    center = (np.array(kernel.shape) - 1) / 2
    ys, xs = np.mgrid[-48:49, -48:49]
    sample = lambda x, y: map_coordinates(
        kernel, [center[0] - ys + y, center[1] - xs + x], order=1, mode="nearest"
    )
    psf0 = map_coordinates(kernel, center[:, None], order=1)[0]
    return sum(sample(x, y) for x, y in trajectory_xy) / (len(trajectory_xy) * psf0)


def main():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    from matplotlib.patches import Rectangle

    paths = {b: ROOT / f"spt_E20_map_mjy_ptsrc_filtered_clean4p5sig_ra2h30dec-50_{b}GHz.fits.gz"
             for b in (90, 150, 220)}
    wcs = WCS(fits.getheader(paths[150]))
    all_tracks = spt_tracks(wcs)
    track = np.median(all_tracks, axis=1)
    mid_xy = np.rint(track.mean(axis=0)).astype(int)
    x0, y0 = mid_xy
    min_x, min_y = np.floor(all_tracks.min((0, 1)) - 8).astype(int)
    max_x, max_y = np.ceil(all_tracks.max((0, 1)) + 8).astype(int)
    print("2010 season coordinate midpoint/ends:", wcs.pixel_to_world_values(*mid_xy),
          wcs.pixel_to_world_values(*track[0]), wcs.pixel_to_world_values(*track[-1]))
    print("Track span median/max arcmin:", np.median(np.linalg.norm(all_tracks[-1] - all_tracks[0], axis=1)) * .25,
          np.max(np.linalg.norm(all_tracks[-1] - all_tracks[0], axis=1)) * .25)
    print("Pixels tested with 2-arcmin axis-wise astrometric allowance:", min_x, max_x, min_y, max_y)
    print("Blackbody temperature and Jy-scaled mJy predictions:", iras_blackbody())

    with (ROOT / "Everett20_SPT-SZ_PS_catalog_v3.dat").open() as file:
        records = [row for row in csv.reader(file, delimiter="\t") if row and not row[0].startswith("#")]
    ras, decs = np.asarray([[float(row[1]), float(row[2])] for row in records]).T
    xy = np.asarray(wcs.world_to_pixel_values(ras, decs)).T
    dist = np.hypot(xy[:, 0] - x0, xy[:, 1] - y0)
    near = np.argsort(dist)[:3]
    in_box = ((xy[:, 0] >= min_x) & (xy[:, 0] <= max_x) &
              (xy[:, 1] >= min_y) & (xy[:, 1] <= max_y))
    print("Catalog sources in tested box:", in_box.sum())
    for n in near:
        print("Catalog neighbor:", records[n][0], dist[n] * .25, "arcmin", records[n][3:18])

    fig = plt.figure(figsize=(13, 4.9), layout="constrained")
    grid = fig.add_gridspec(2, 3, height_ratios=[1, .075])
    axes = [fig.add_subplot(grid[0, index]) for index in range(3)]
    caption_bar = fig.add_subplot(grid[1, :])
    caption_bar.axis("off")
    halfwidth = 170
    ys, xs = np.mgrid[-halfwidth:halfwidth + 1, -halfwidth:halfwidth + 1]
    xy_range = (x0 - halfwidth, x0 + halfwidth + 1, y0 - halfwidth, y0 + halfwidth + 1)
    read_x, end_x, read_y, end_y = xy_range
    radius = np.hypot(xs, ys) * .25
    noise_annulus = (radius >= 12) & (radius <= 29)
    central = (xs + x0 >= min_x) & (xs + x0 <= max_x) & (ys + y0 >= min_y) & (ys + y0 <= max_y)

    results = []
    band_data = []
    band_psfs = []
    for (band, path), ax in zip(paths.items(), axes):
        data = fits.getdata(path)[read_y:end_y, read_x:end_x].astype(float)
        if not np.isfinite(data).all():
            raise ValueError("Cutout contains unobserved pixels")
        emp_sigma = 1.4826 * np.median(np.abs(data[noise_annulus] - np.median(data[noise_annulus])))
        psf = fits.getdata(ROOT / f"spt_E20_beam_and_filter_kernel_{band}GHz.fits.gz").astype(float)
        band_data.append(data)
        band_psfs.append(psf)
        template = make_profile(psf, track - mid_xy)
        window = np.hypot(*np.indices(template.shape) - 48) <= 28
        template = np.where(window, template, 0)
        template -= window * (template.sum() / window.sum())
        fit_map = fftconvolve(data, template[::-1, ::-1], mode="same") / np.sum(template**2)
        shifted_sig = 1.4826 * np.median(np.abs(fit_map[noise_annulus] -
                                               np.median(fit_map[noise_annulus])))
        central_peak = np.max(fit_map[central])
        raw_max = np.max(data[central])
        print(f"{band} GHz: map peak {raw_max:.3f} mJy, local pixel rms {emp_sigma:.3f}; "
              f"uniform-time profile peak fraction {template.max():.3f}; "
              f"largest profile amplitude {central_peak:.3f} mJy, "
              f"shifted profile RMS {shifted_sig:.3f} mJy")
        results.append((band, raw_max, emp_sigma, template.max(), central_peak, shifted_sig))

        crop = (abs(xs) <= 55) & (abs(ys) <= 55)
        image = data[crop].reshape((111, 111))
        graphic = ax.imshow(image, origin="lower", interpolation="nearest",
                            extent=(-13.875, 13.875, -13.875, 13.875), cmap="RdBu_r",
                            vmin=-4 * emp_sigma, vmax=4 * emp_sigma)
        for subtrack in np.moveaxis(all_tracks[:, ::20, :], 1, 0):
            ax.plot(*(0.25 * (subtrack - mid_xy)).T, color="#173129", alpha=.08, lw=.6)
        ax.plot(*(0.25 * (track - mid_xy)).T, color="#00a089", linewidth=2,
                label="Median predicted path")
        ax.add_patch(Rectangle((.25 * (min_x - x0), .25 * (min_y - y0)),
                               .25 * (max_x - min_x), .25 * (max_y - min_y),
                               fill=False, edgecolor="#175842", linewidth=1.2, linestyle="--"))
        ax.set(xlabel="West offset (arcmin)", title=f"{band} GHz")
        fig.colorbar(graphic, ax=ax, pad=.025, shrink=.78, label="Filtered flux (mJy)")
    axes[0].set_ylabel("North offset (arcmin)")
    caption_bar.legend(handles=[
        Line2D([0], [0], color="#00a089", linewidth=2, label="Median predicted path"),
        Line2D([0], [0], color="#173129", alpha=.4, label="Sampled paths"),
        Line2D([0], [0], color="#175842", linestyle="--", label="Search area with a 2′ margin"),
    ], loc="center", ncols=3, frameon=False)
    fig.suptitle("SPT-SZ maps along the published infrared candidate's predicted 2010 path",
                 fontweight="bold")
    fig.savefig(ROOT / "spt_sz_candidate.png", dpi=170)
    with (ROOT / "spt_sz_results.csv").open("w", newline="") as resultfile:
        writer = csv.writer(resultfile)
        writer.writerow(["band_ghz", "raw_peak_mjy", "local_pixel_rms_mjy", "smear_peak_fraction",
                         "max_template_fit_mjy", "translated_template_rms_mjy"])
        writer.writerows(results)
    _, predicted = iras_blackbody()
    color = np.array([predicted[f] / predicted[150] for f in paths])
    joint_rows = []
    trajectory = track - mid_xy
    for name, weights in [
        ("uniform", trajectory),
        ("early_weight", np.concatenate([trajectory, np.repeat(trajectory[:10], 3, axis=0)])),
        ("late_weight", np.concatenate([trajectory, np.repeat(trajectory[-10:], 3, axis=0)])),
        ("endpoints", np.concatenate([trajectory[:8], trajectory[-8:]])),
    ]:
        fitted = []
        for data, psf in zip(band_data, band_psfs):
            template = make_profile(psf, weights)
            window = np.hypot(*np.indices(template.shape) - 48) <= 28
            template = np.where(window, template, 0)
            template -= window * (template.sum() / window.sum())
            fitted.append(fftconvolve(data, template[::-1, ::-1], mode="same") / np.sum(template**2))
        fitted = np.array(fitted)
        background = fitted[:, noise_annulus]
        bg_median = np.median(background, axis=1)
        bg_sig = 1.4826 * np.median(np.abs(background - bg_median[:, None]), axis=1)
        keep = (np.abs(background - bg_median[:, None]) < 4 * bg_sig[:, None]).all(axis=0)
        cov = np.cov(background[:, keep])
        precision_times_color = np.linalg.solve(cov, color)
        den = color @ precision_times_color
        joint = np.einsum("i,ijk->jk", precision_times_color, fitted - bg_median[:, None, None]) / den
        max_y, max_x = np.unravel_index(np.nanargmax(np.where(central, joint, np.nan)), joint.shape)
        peak_flux, expected_flux = joint[max_y, max_x], predicted[150]
        joint_rms = 1 / np.sqrt(den)
        coord = wcs.pixel_to_world_values(read_x + max_x, read_y + max_y)
        nominal = joint[halfwidth, halfwidth]
        print(f"Joint {name}: max {peak_flux:.3f} mJy (at 150 GHz) at {coord}, "
              f"band fits {np.round(fitted[:, max_y, max_x], 3)}, "
              f"nominal {nominal:.3f}, local RMS {joint_rms:.3f}, "
              f"model {expected_flux:.3f} mJy")
        joint_rows.append((name, peak_flux, *coord, nominal, joint_rms, expected_flux))
    with (ROOT / "spt_sz_joint.csv").open("w", newline="") as resultfile:
        writer = csv.writer(resultfile)
        writer.writerow(["time_weight", "peak_equiv_mjy150", "peak_ra", "peak_dec",
                         "nominal_equiv_mjy150", "background_rms_mjy150", "model_mjy150"])
        writer.writerows(joint_rows)


if __name__ == "__main__":
    main()
