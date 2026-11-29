"""Find recurring compact bright changes at a South Caspian offshore site."""

import argparse
import concurrent.futures
import json
import sys
from pathlib import Path
from urllib.parse import urlencode, urlsplit

import numpy as np
import rasterio
from rasterio.transform import from_origin, xy
from rasterio.vrt import WarpedVRT
from rasterio.warp import transform
from scipy import ndimage

from rtc_control import COLLECTION, STAC, get_json, sign


def search(lon, lat, dates, orbit):
    query = urlencode(dict(collections=COLLECTION, bbox=f'{lon},{lat},{lon},{lat}', datetime=dates,
                           limit=100, query=json.dumps({'sat:relative_orbit': {'eq': orbit}})))
    url = f'{STAC}/search?{query}'
    unique = {}
    while url:
        page = get_json(url)
        for row in page['features']:
            properties = row['properties']
            if properties['sat:relative_orbit'] == orbit:
                unique[row['id']] = row
        url = next((link['href'] for link in page['links'] if link['rel'] == 'next'), None)
    return sorted(unique.values(), key=lambda row: row['properties']['datetime'])


def crop(row, token, crs, affine, size, resolution, target):
    path = target / f"{row['id']}.npy"
    if path.exists():
        return np.load(path)
    href = row['assets']['vv']['href']
    overview_level = int(np.log2(resolution / 10)) - 1
    options = {'OVERVIEW_LEVEL': str(overview_level)} if overview_level >= 0 else {}
    with rasterio.Env(GDAL_DISABLE_READDIR_ON_OPEN='EMPTY_DIR'):
        with rasterio.open(href + '?' + token, **options) as dataset:
            with WarpedVRT(dataset, crs=crs, transform=affine, height=size, width=size) as warped:
                raw = warped.read(1, masked=True).astype(np.float32).filled(np.nan)
    raw[raw <= 0] = np.nan
    db = 10 * np.log10(raw)
    db = ndimage.median_filter(np.nan_to_num(db, nan=-60), size=3)
    np.save(path, db)
    return db


def persistent_candidates(arrays, rows, affine, crs, resolution):
    valid = arrays > -50
    background = np.nanmedian(np.where(valid, arrays, np.nan), axis=(1, 2))
    anomaly = ((arrays > np.maximum(-15, background + 6)[:, None, None]) & valid)
    frequent = anomaly.sum(axis=0) > np.maximum(8, valid.sum(axis=0) * 0.20)
    anomaly &= ~ndimage.binary_dilation(frequent, iterations=2)
    days = np.array([np.datetime64(row['properties']['datetime'][:10]) for row in rows])
    earlier = valid.cumsum(axis=0)
    later = earlier[-1] - earlier
    active = []
    for i, day in enumerate(days):
        end = days.searchsorted(day + np.timedelta64(60, 'D'), 'right')
        if end - i < 3 or i < 3:
            continue
        repeat = anomaly[i:end].sum(axis=0)
        support = (repeat >= 3) & (earlier[i - 1] >= 3) & (later[end - 1] >= 3)
        labels, count = ndimage.label(support, structure=np.ones((3, 3), bool))
        if not count:
            continue
        for label, window in enumerate(ndimage.find_objects(labels), start=1):
            clusters = labels[window] == label
            size = np.count_nonzero(clusters)
            if size < 4:
                continue
            region = anomaly[(slice(None),) + window][:, clusters]
            fraction = region.mean(axis=1)
            dates = [str(date) for date in days[fraction >= 0.33]]
            if len(dates) < 3 or len(dates) > 0.2 * len(days):
                continue
            ri, ci = ndimage.center_of_mass(clusters)
            ri += window[0].start
            ci += window[1].start
            x, y = xy(affine, ri, ci)
            lon, lat = transform(crs, 'EPSG:4326', [x], [y])
            active.append({'lon': lon[0], 'lat': lat[0], 'area_m2': int(size) * resolution * resolution,
                           'repeat_dates': dates, 'screen_start': str(day), 'pixel': [ri, ci]})
    active.sort(key=lambda result: result['area_m2'], reverse=True)
    reduced = []
    for row in active:
        if not any(np.linalg.norm(np.subtract(row['pixel'], other['pixel'])) < 5 for other in reduced):
            reduced.append(row)
    return reduced


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('lon', type=float)
    parser.add_argument('lat', type=float)
    parser.add_argument('output', type=Path)
    parser.add_argument('--dates', default='2022-01-01T00:00:00Z/2026-11-13T23:59:59Z')
    parser.add_argument('--orbit', type=int, default=108)
    parser.add_argument('--radius', type=int, default=5400)
    parser.add_argument('--resolution', type=int, default=40)
    parser.add_argument('--workers', type=int, default=6)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    rows = search(args.lon, args.lat, args.dates, args.orbit)
    if not rows:
        raise RuntimeError('The catalog returned no scenes')
    crs = f'EPSG:{32601 + int((args.lon + 180) // 6)}'
    x, y = transform('EPSG:4326', crs, [args.lon], [args.lat])
    resolution = args.resolution
    east = round(x[0] / resolution) * resolution
    north = round(y[0] / resolution) * resolution
    affine = from_origin(east - args.radius, north + args.radius, resolution, resolution)
    size = int(2 * args.radius / resolution)
    tokens = {}
    print(f'{len(rows)} scenes, relative orbit {args.orbit}, {2*args.radius} m square', flush=True)
    for row in rows:
        href = row['assets']['vv']['href']
        host = urlsplit(href).hostname
        if host not in tokens:
            tokens[host] = sign(href)

    results, failures = {}, []
    with concurrent.futures.ThreadPoolExecutor(args.workers) as pool:
        tasks = {pool.submit(crop, row, tokens[urlsplit(row['assets']['vv']['href']).hostname], crs, affine,
                             size, resolution, args.output): row['id'] for row in rows}
        for i, task in enumerate(concurrent.futures.as_completed(tasks), start=1):
            key = tasks[task]
            try:
                results[key] = task.result()
            except Exception as exc:
                failures.append({'id': key, 'type': type(exc).__name__})
            if i % 25 == 0:
                print(i, 'finished', len(failures), 'failures', flush=True)
    if not results:
        sys.exit('No scenes could be opened')
    used = [row for row in rows if row['id'] in results]
    arrays = np.array([results[row['id']] for row in used])
    report = {'input': {'lon': args.lon, 'lat': args.lat, 'resolution_m': resolution, 'radius_m': args.radius,
                        'range': args.dates, 'orbit': args.orbit, 'affine': tuple(affine)[:6], 'crs': crs},
              'used_scenes': [{'id': row['id'], 'datetime': row['properties']['datetime']} for row in used],
              'failures': failures,
              'candidates': persistent_candidates(arrays, used, affine, crs, resolution)}
    (args.output / 'screen.json').write_text(json.dumps(report, indent=2), encoding='utf-8')
    print(json.dumps(report['candidates'][:20], indent=2))


if __name__ == '__main__':
    main()
