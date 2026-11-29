from pathlib import Path

import numpy as np
from astropy.coordinates import SkyCoord, BarycentricMeanEcliptic
from astropy.io import fits
from astropy.wcs import WCS
from scipy.optimize import least_squares


HERE = Path(__file__).resolve().parent
LOCATIONS = {
    "IRAS FSC": (35.740746, -48.512474),
    "AllWISE galaxy": (35.75439526, -48.51134070),
    "AKARI December": (35.18379, -49.21350),
    "AKARI June prediction": (35.43292, -49.07632),
}
FWHM_ALT = {"N60": 63.4, "WideS": 77.8, "WideL": 88.3}


def band_data(band):
    with fits.open(HERE / f"akari_{band}.fits") as hdus:
        data = hdus[0].data.copy()
        wcs = WCS(hdus[0].header)
        unit = hdus[0].header.get("BUNIT")
    return data, wcs, unit


def pixel(wcs, ra, dec):
    ecliptic = SkyCoord(ra, dec, unit="deg").transform_to(BarycentricMeanEcliptic())
    return wcs.world_to_pixel_values(ecliptic.lon.deg, ecliptic.lat.deg)


def probe(data, wcs, ra, dec, fwhm):
    px, py = (float(value) for value in pixel(wcs, ra, dec))
    if not (24 <= px < data.shape[1] - 24 and 24 <= py < data.shape[0] - 24):
        return f"outside tile at ({px:.1f}, {py:.1f})"
    ix, iy = int(round(px)), int(round(py))
    y, x = np.mgrid[iy-22:iy+23, ix-22:ix+23]
    patch = data[y, x]
    x, y = 15 * (x - px), 15 * (y - py)
    r = np.hypot(x, y)
    valid = np.isfinite(patch) & (r < 300)
    sky = patch[(r > 120) & valid]
    xx, yy, zz = x[valid], y[valid], patch[valid]
    sigma = fwhm / 2.355

    def residual(params):
        level, sx, sy, amp, dx, dy = params
        gaussian = np.exp(-((xx - dx)**2 + (yy - dy)**2) / (2 * sigma**2))
        return level + sx * xx + sy * yy + amp * gaussian - zz

    background = np.median(sky)
    scale = 1.4826 * np.median(np.abs(sky - background))
    fit = least_squares(residual, [background, 0, 0, 0, 0, 0],
                        bounds=([-np.inf]*4 + [-55, -55], [np.inf]*4 + [55, 55]))
    ap = ((r < 90) & valid)
    ap_jy = np.sum(patch[ap] - background) * (np.deg2rad(15/3600)**2) * 1e6
    return (f"local median={background:.3f}, MAD noise={scale:.3f}, "
            f"peak delta={patch[iy-(iy-22),ix-(ix-22)]-background:.3f}, "
            f"fitted amplitude={fit.x[3]:.3f}, dx={fit.x[4]:.1f} dy={fit.x[5]:.1f}, "
            f"uncorrected 90-arcsec aperture={ap_jy:.3f} Jy")


if __name__ == "__main__":
    for band, fwhm in FWHM_ALT.items():
        data, wcs, unit = band_data(band)
        print(band, unit)
        for label, position in LOCATIONS.items():
            print(f"  {label}: {probe(data, wcs, *position, fwhm)}")
