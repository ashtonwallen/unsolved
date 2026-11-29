"""Measure VV backscatter over Kumani's southwest remnant and adjacent water."""

import csv
import json
from pathlib import Path

import numpy as np
from rasterio.transform import Affine, rowcol, xy
from rasterio.warp import transform
from scipy import ndimage


ROOT = Path(__file__).resolve().parent
SOUTHWEST = 49.586143, 39.562767


def local_metrics(root, row):
    with np.load(root / f"{row['date']}-{row['orbit']}.npz") as crop:
        affine = Affine(*crop['affine'])
        crs = str(crop['crs'])
        vv = ndimage.median_filter(crop['vv_db'], size=3)
    east, north = transform('EPSG:4326', crs, [SOUTHWEST[0]], [SOUTHWEST[1]])
    center_row, center_column = rowcol(affine, east[0], north[0])
    y, x = np.indices(vv.shape)
    distance = np.hypot(y - center_row, x - center_column) * 10
    core = distance <= 22.5
    peak_zone = distance <= 55
    reference = (distance >= 80) & (distance <= 170)
    median_water = np.nanmedian(vv[reference])
    peak_y, peak_x = np.unravel_index(np.nanargmax(np.where(peak_zone, vv, np.nan)), vv.shape)
    east, north = xy(affine, peak_y, peak_x)
    lon, lat = transform(crs, 'EPSG:4326', [east], [north])
    return {'date': row['date'], 'relative_orbit': row['orbit'], 'scene_id': row['id'],
            'water_median_dB': round(float(median_water), 2),
            'core_contrast_dB': round(float(np.nanmedian(vv[core]) - median_water), 2),
            'peak_contrast_dB': round(float(vv[peak_y, peak_x] - median_water), 2),
            'peak_lon': round(lon[0], 6), 'peak_lat': round(lat[0], 6)}


def main():
    all_rows = []
    for parent in ('kumani', 'remnant-2025', 'remnant-holdout'):
        directory = ROOT / parent
        source = json.loads((directory / 'metrics.json').read_text())
        all_rows.extend(local_metrics(directory, record) for record in source['scenes'])
    all_rows.sort(key=lambda row: (row['date'], row['relative_orbit']))
    with (ROOT / 'southwest-lobe-vv.csv').open('w', newline='', encoding='utf-8') as output:
        writer = csv.DictWriter(output, fieldnames=all_rows[0].keys())
        writer.writeheader()
        writer.writerows(all_rows)


if __name__ == '__main__':
    main()
