"""Read small Sentinel-2 windows from public COGs and screen for new land."""

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import json
import os
from pathlib import Path

import numpy as np
import rasterio
from rasterio.enums import Resampling
from rasterio.warp import transform as project
from rasterio.windows import Window
from requests import Session
from scipy import ndimage


ROOT = Path(__file__).resolve().parent
SEARCH = 'https://earth-search.aws.element84.com/v1/search'
SITES = {
    # Kumani is the published 2023 control. The next two centers are charted
    # navigation aids, so their windows include the surrounding bank.
    'kumani': (39.566667, 49.589862),
    'balygly': (39.690278, 49.645556),
    'yanan-tava': (39.486667, 49.470000),
    'dashli': (39.620278, 49.711944),
    'chigil': (39.64092, 49.43791),
    'qara-su': (39.83499, 49.53196),
    'sangi-mugan': (39.75649, 49.58296),
    'gil': (39.94862, 49.48146),
    'khara-zira': (39.99549, 49.64356),
    'zambil': (40.04167, 49.58750),
    # Approximate figure-derived coordinates, not surveyed vent positions.
    'sabail': (39.514, 49.773),
    'mugan-deniz': (39.256, 49.595),
    'aran-deniz': (39.7241, 49.6482),
    'atashgah': (39.3548, 49.5669),
}


def catalog(lat, lon, start, end):
    params = {
        'collections': 'sentinel-2-l2a',
        'bbox': f'{lon - .001},{lat - .001},{lon + .001},{lat + .001}',
        'datetime': f'{start}T00:00:00Z/{end}T23:59:59Z',
        'limit': 100,
    }
    results = {}
    with Session() as conn:
        url = SEARCH
        while url:
            response = conn.get(url, params=params, timeout=35)
            response.raise_for_status()
            page = response.json()
            for item in page['features']:
                results[item['id']] = item
            next_link = next((link for link in page['links'] if link.get('rel') == 'next'), None)
            url = next_link['href'] if next_link else None
            params = None
    return sorted(results.values(), key=lambda item: item['properties']['datetime'])


def read_item(item, lat, lon, half, sample, directory):
    dest = directory / (item['id'] + '.npz')
    if dest.exists():
        return dest
    options = {
        'GDAL_DISABLE_READDIR_ON_OPEN': 'EMPTY_DIR',
        'GDAL_HTTP_CONNECTTIMEOUT': '8',
        'GDAL_HTTP_TIMEOUT': '16',
        'GDAL_HTTP_MAX_RETRY': '1',
        'VSI_CACHE': 'TRUE',
    }
    with rasterio.Env(**options):
        assets = item['assets']
        with rasterio.open(assets['nir']['href']) as ds:
            x, y = project('EPSG:4326', ds.crs, [lon], [lat])
            row, col = ds.index(x[0], y[0])
            shape = (2 * half + 1, 2 * half + 1)
            width = shape[1] * sample
            win = Window(col - half * sample, row - half * sample, width, width)
            if win.col_off < 0 or win.row_off < 0 or win.col_off + win.width > ds.width or win.row_off + win.height > ds.height:
                return None
            nir = ds.read(1, window=win, out_shape=shape, resampling=Resampling.nearest)
            transform = ds.window_transform(win) * rasterio.Affine.scale(sample, sample)
            bounds = rasterio.windows.bounds(win, ds.transform)
            crs = ds.crs.to_epsg()
        with rasterio.open(assets['green']['href']) as ds:
            green = ds.read(1, window=ds.window(*bounds), out_shape=nir.shape,
                            resampling=Resampling.nearest)
        with rasterio.open(assets['scl']['href']) as ds:
            scl = ds.read(1, window=ds.window(*bounds), out_shape=nir.shape,
                          resampling=Resampling.nearest)
    tmp = dest.with_suffix('.new.npz')
    np.savez_compressed(tmp, green=green, nir=nir, scl=scl, transform=tuple(transform)[:6],
                        crs=crs, dt=item['properties']['datetime'])
    os.replace(tmp, dest)
    return dest


def pixels(image):
    nir, green = image['nir'].astype(float), image['green'].astype(float)
    scl = image['scl']
    clear = ~np.isin(scl, (0, 1, 3, 8, 9, 10, 11)) & (nir > 0) & (green > 0)
    water = clear & (scl == 6)
    if water.sum() < 100:
        return clear, np.zeros(clear.shape, dtype=bool)
    # Both contrasts are independent of a common additive processing offset.
    # Read on a local water background, since Caspian sediments vary by site.
    water_median = np.median(nir[water])
    water_spread = np.percentile(nir[water], 75) - np.percentile(nir[water], 25)
    excess = nir - water_median
    land = clear & (excess > max(125, 4 * water_spread)) & ((nir - green) > -160)
    return clear, land


def inspect(directory):
    frames = []
    for path in sorted(directory.glob('*.npz')):
        with np.load(path) as im:
            clear, land = pixels(im)
            if clear.mean() < .30:
                continue
            frames.append((str(im['dt'])[:10], path.stem, clear, land))
    if not frames:
        return {'usable_dates': 0, 'large_components': []}
    # Some sites are in overlapping tiles. Keep the clearest view on each day.
    by_date = {}
    for frame in sorted(frames, key=lambda f: f[2].mean()):
        by_date[frame[0]] = frame
    frames = [by_date[day] for day in sorted(by_date)]
    seen = np.sum([f[2] for f in frames], axis=0)
    exposed = np.sum([f[3] for f in frames], axis=0)
    persistent = (seen >= 5) & (exposed > .5 * seen)
    separated = ndimage.distance_transform_edt(~persistent) >= 6 if persistent.any() else ~persistent
    results = []
    summaries = []
    for day, name, clear, land in frames:
        candidates = land & separated & (seen >= min(3, len(frames)))
        labels, _ = ndimage.label(candidates, structure=np.ones((3, 3)))
        areas = np.bincount(labels.ravel())
        components = []
        for component_id in np.flatnonzero(areas[1:] >= 20) + 1:
            rows, cols = np.where(labels == component_id)
            component = [int(len(rows)), round(float(rows.mean()), 1),
                         round(float(cols.mean()), 1), int(np.ptp(rows)), int(np.ptp(cols))]
            components.append(component)
        summaries.append([day, name, round(float(clear.mean()), 3), int(land.sum())])
        for component in sorted(components, reverse=True)[:12]:
            results.append([day, name, *component])
    return {'usable_dates': len(frames), 'observations': summaries, 'large_components': results}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('site', choices=SITES)
    parser.add_argument('start')
    parser.add_argument('end')
    parser.add_argument('--half', type=int, default=125, help='Window radius in output pixels')
    parser.add_argument('--sample', type=int, default=1, help='Output spacing in units of 10 m')
    parser.add_argument('--workers', type=int, default=8)
    parser.add_argument('--stride', type=int, default=1)
    parser.add_argument('--read-only', action='store_true', help='Summarize downloaded windows')
    args = parser.parse_args()
    lat, lon = SITES[args.site]
    subdirectory = f'{args.site}-{args.start}-{args.end}-h{args.half}-s{args.stride}'
    if args.sample > 1:
        subdirectory += f'-p{args.sample}'
    directory = ROOT / 'sentinel2' / subdirectory
    directory.mkdir(parents=True, exist_ok=True)
    if not args.read_only:
        items = catalog(lat, lon, args.start, args.end)
        # The global tile cloud percentage is only a bandwidth prefilter;
        # the per-window scene classification determines usable observations.
        items = [item for item in items if item['properties'].get('eo:cloud_cover', 0) < 93][::args.stride]
        (directory / 'catalog.json').write_text(json.dumps(items), encoding='utf-8')
        print(f'{args.site}: fetching {len(items)} catalogued scenes', flush=True)
        errors = {}
        with ThreadPoolExecutor(max_workers=args.workers) as pool:
            jobs = {pool.submit(read_item, item, lat, lon, args.half, args.sample, directory): item['id']
                    for item in items}
            for index, job in enumerate(as_completed(jobs), 1):
                try:
                    job.result()
                except (OSError, rasterio.errors.RasterioError, ValueError) as error:
                    errors[jobs[job]] = str(error)
                if index % 50 == 0:
                    print(f'{args.site}: {index}/{len(items)} complete, {len(errors)} errors', flush=True)
        (directory / 'errors.json').write_text(json.dumps(errors, indent=2), encoding='utf-8')
    result = inspect(directory)
    (directory / 'screen.json').write_text(json.dumps(result, indent=2), encoding='utf-8')
    print(f'{args.site}: {result["usable_dates"]} usable dates, {len(result["large_components"])} candidate components')


if __name__ == '__main__':
    main()
