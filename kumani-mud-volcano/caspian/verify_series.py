"""Measure Kumani's fixed location and find repeated detections at other sites."""

from collections import defaultdict
from datetime import date
import json
from pathlib import Path

import numpy as np
import rasterio
from rasterio.warp import transform
from scipy import ndimage

from screen import ROOT, pixels


CENTROID = (49.58783, 39.56366)
CORE_RADIUS_M = 220


def kumani_measurements(directory):
    per_day = {}
    for path in sorted(directory.glob('*.npz')):
        with np.load(path) as image:
            clear, land = pixels(image)
            affine = rasterio.Affine(*image['transform'])
            x, y = transform('EPSG:4326', f"EPSG:{int(image['crs'])}",
                             [CENTROID[0]], [CENTROID[1]])
            col, row = ~affine * (x[0], y[0])
            rows, cols = np.indices(land.shape) + .5
            distances = np.hypot((rows - row) * affine.e, (cols - col) * affine.a)
            core = distances <= CORE_RADIUS_M
            coverage = float(clear[core].mean())
            if coverage < .88:
                continue
            labels, _ = ndimage.label(land & core, structure=np.ones((3, 3)))
            sizes = np.bincount(labels.ravel(), minlength=2)
            sizes[0] = 0
            size = int(sizes.max())
            day = str(image['dt'])[:10]
            item = {
                'day': day,
                'scene': path.stem,
                'core_clear_fraction': round(coverage, 4),
                'largest_component_pixels': size,
                'planar_pixel_area_m2': round(abs(affine.a * affine.e)),
            }
            alternatives = per_day.setdefault(day, [])
            alternatives.append(item)
    return dict(sorted(per_day.items()))


def repeat_pairs(directory):
    data = json.loads((directory / 'screen.json').read_text(encoding='utf-8'))
    first = data['observations'][0][1]
    with np.load(directory / f'{first}.npz') as image:
        pixel_size = abs(image['transform'][0])
    dates = defaultdict(list)
    for day, scene, mass, row, col, _, _ in data['large_components']:
        dates[date.fromisoformat(day)].append((scene, mass, row, col))
    results = []
    days = sorted(dates)
    for index, first_day in enumerate(days):
        for next_day in days[index + 1:]:
            if (next_day - first_day).days > 55:
                break
            for a in dates[first_day]:
                for b in dates[next_day]:
                    distance = round(float(np.hypot(a[2] - b[2], a[3] - b[3]) * pixel_size), 1)
                    if distance <= 100 and max(a[1], b[1]) <= 3 * min(a[1], b[1]):
                        results.append({'passes': [a, b], 'days': (next_day-first_day).days,
                                        'centroid_distance_m': distance})
    return {'usable_dates': data['usable_dates'], 'initial_components': len(data['large_components']),
            'repeat_pairs': results}


def main():
    folders = ROOT / 'sentinel2'
    periods = ('kumani-2022-11-01-2023-02-18-h90-s1', 'kumani-2024-01-01-2026-11-22-h90-s1')
    metrics = {name: kumani_measurements(folders / name) for name in periods}
    report = ROOT / 'kumani-time-series.json'
    report.write_text(json.dumps(metrics, indent=2), encoding='utf-8')
    directories = sorted(folders.glob('*/screen.json'))
    comparisons = {p.parent.name: repeat_pairs(p.parent) for p in directories
                   if not p.parent.name.startswith(('kumani-', 'sabail-southeast-'))}
    (ROOT / 'offshore-repeats.json').write_text(json.dumps(comparisons, indent=2), encoding='utf-8')
    for name, data in comparisons.items():
        print(name, data['usable_dates'], data['initial_components'], len(data['repeat_pairs']))


if __name__ == '__main__':
    main()
