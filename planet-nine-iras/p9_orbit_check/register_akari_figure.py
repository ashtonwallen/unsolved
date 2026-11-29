"""Exploratory registration of the published AKARI probability panels.

This compares a high-pass Wide-S coadded map to the adjacent June figure
panels. Only an independently reproducible registration could justify using
the unlabeled figure as a check on the parallax-shifted June prediction.
"""

from pathlib import Path

from astropy.coordinates import SkyCoord, BarycentricMeanEcliptic
from astropy.io import fits
from astropy.wcs import WCS
import numpy as np
from PIL import Image
from scipy.ndimage import gaussian_filter, map_coordinates
from scipy.optimize import differential_evolution


HERE = Path(__file__).parent
SOUTH_CENTER = (35.18379, -49.21350)
JUNE_CENTER = (35.43292, -49.07632)
PANEL_X = [12, 322, 632]
PANEL_Y = 22
PANEL_SIZE = 282


def map_xy(wcs, ra, dec):
    position = SkyCoord(ra, dec, unit='deg').transform_to(BarycentricMeanEcliptic())
    return np.asarray(wcs.world_to_pixel_values(position.lon.deg, position.lat.deg))


def image_data(png):
    raw = np.asarray(Image.open(png).convert('RGB')) / 255.0
    lut = raw[675, 15:925:4].copy()
    panels = []
    for left in PANEL_X:
        panel = raw[PANEL_Y:PANEL_Y+PANEL_SIZE, left:left+PANEL_SIZE]
        color_distance = ((panel[:, :, None] - lut[None, None, :])**2).sum(axis=-1)
        val = color_distance.argmin(axis=-1).astype(float) / (len(lut) - 1)
        valid = panel.max(axis=-1) > 0.15
        valid[0:4] = False
        valid[-4:] = False
        valid[:, 0:4] = False
        valid[:, -4:] = False
        val -= gaussian_filter(val, 8)
        yy, xx = np.indices(val.shape)
        valid &= (np.hypot(xx - 140, yy - 141) > 15)
        panels.append((val, valid))
    return panels


def transform(x, y, angle, scale, flip):
    a = np.deg2rad(angle)
    return scale * np.array([[np.cos(a), -np.sin(a) * flip],
                             [np.sin(a), np.cos(a) * flip]]) @ np.vstack([x, y])


def main():
    panels = image_data(HERE / 'Pair12-AKARI_Map.png')
    with fits.open(HERE.parent / 'p9_signal' / 'akari_WideS.fits') as hdus:
        data = hdus[0].data.astype(float)
        wcs = WCS(hdus[0].header)
    anchor = map_xy(wcs, *SOUTH_CENTER)
    june = map_xy(wcs, *JUNE_CENTER)
    cx, cy = np.round(anchor).astype(int)
    x0 = max(cx - 120, 0)
    y0 = max(cy - 120, 0)
    patch = data[y0:cy+121, x0:cx+121].copy()
    patch = np.nan_to_num(patch, nan=np.nanmedian(patch))
    patch -= gaussian_filter(patch, 5)
    patch = gaussian_filter(patch, .7)
    yy, xx = np.indices(panels[0][0].shape)
    stride = (xx % 3 == 0) & (yy % 3 == 0)
    av = np.ma.mean(np.ma.array([p for p,_ in panels], mask=[~v for _,v in panels]), axis=0)
    combined = (av.filled(0.), ~np.ma.getmaskarray(av))

    for trial, (values, valid) in enumerate([combined, *panels]):
        valid &= stride
        x = xx[valid] - 140
        y = yy[valid] - 141
        response = values[valid]
        response -= response.mean()
        response /= np.linalg.norm(response)

        def loss(p, flip):
            angle, scale, dx, dy = p
            xp, yp = transform(x, y, angle, scale, flip)
            pred = map_coordinates(patch, np.array([yp + cy - y0 + dy, xp + cx - x0 + dx]), order=1)
            pred -= pred.mean()
            return -(response @ pred) / np.linalg.norm(pred)

        for flip in (1, -1):
            result = differential_evolution(loss, [(-180, 180), (.405,.45), (-3,3),(-3,3)],
                                            args=(flip,), seed=2026, tol=1e-3)
            angle, scale, dx, dy = result.x
            transform_matrix = transform([1,0], [0,1], angle, scale, flip)
            px, py = np.linalg.solve(transform_matrix, june - ([cx + dx, cy + dy])) + [140,141]
            rejection = loss([0, .425, *(anchor - [cx,cy])], flip)
            print(trial, flip, 'score,opt', -result.fun, result.x, 'predicted June xy', (px,py),
                  'axis aligned score', -rejection)


if __name__ == '__main__':
    main()
