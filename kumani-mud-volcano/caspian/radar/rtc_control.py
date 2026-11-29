"""Recover the published Kumani emergence in public Sentinel-1 radar scenes."""

import argparse
import concurrent.futures
import json
from pathlib import Path
from urllib.parse import urlencode, urlsplit
from urllib.request import urlopen

import numpy as np
import rasterio
from rasterio.transform import from_origin, rowcol, xy
from rasterio.vrt import WarpedVRT
from rasterio.warp import transform
from scipy import ndimage


STAC = 'https://planetarycomputer.microsoft.com/api/stac/v1'
SAS = 'https://planetarycomputer.microsoft.com/api/sas/v1/token'
COLLECTION = 'sentinel-1-rtc'
HERE = Path(__file__).resolve().parent
EARLY = '2023-01-15T00:00:00Z/2023-03-20T23:59:59Z'
LATE = '2024-12-05T00:00:00Z/2025-01-18T23:59:59Z'
LON, LAT = 49.589862, 39.566667


def get_json(url):
    with urlopen(url, timeout=25) as response:
        return json.load(response)


def scenes(lon, lat, dates):
    query = urlencode(dict(collections=COLLECTION, bbox=f'{lon},{lat},{lon},{lat}', datetime=dates, limit=100))
    data = get_json(f'{STAC}/search?{query}')
    return data['features']


def sign(href):
    url = urlsplit(href)
    account = url.hostname.split('.')[0]
    container = url.path.lstrip('/').split('/')[0]
    return get_json(f'{SAS}/{account}/{container}')['token']


def common_grid(lon, lat):
    zone = int((lon + 180) // 6) + 1
    crs = f'EPSG:{(32600 if lat >= 0 else 32700) + zone}'
    east, north = transform('EPSG:4326', crs, [lon], [lat])
    affine = from_origin(round(east[0] / 10) * 10 - 900, round(north[0] / 10) * 10 + 900, 10, 10)
    return crs, affine


def measure(item, token, crs, affine, out, lon, lat):
    properties = item['properties']
    date = properties['datetime'][:10]
    orbit = properties['sat:relative_orbit']
    power = []
    for band in ('vv', 'vh'):
        href = item['assets'][band]['href']
        with rasterio.Env(GDAL_DISABLE_READDIR_ON_OPEN='EMPTY_DIR'):
            with rasterio.open(href + '?' + token) as dataset:
                with WarpedVRT(dataset, crs=crs, transform=affine, height=180, width=180) as warped:
                    power.append(warped.read(1).astype(np.float32))
    power = np.array(power)
    power[power <= 0] = np.nan
    db = 10 * np.log10(power)
    np.savez_compressed(out / f'{date}-{orbit}.npz', vh_db=db[1], vv_db=db[0], affine=np.array(tuple(affine)[:6]), crs=crs)

    east, north = transform('EPSG:4326', crs, [lon], [lat])
    row, column = rowcol(affine, east[0], north[0])
    rr, cc = np.indices(db.shape[1:])
    distance = np.hypot(rr - row, cc - column)
    background = (distance > 36) & (distance < 78)
    center = distance < 32
    result = {'id': item['id'], 'date': date, 'orbit': orbit, 'clock': properties['datetime'],
              'direction': properties['sat:orbit_state'], 'center': [lon, lat]}
    for name, im in zip(('vv', 'vh'), db):
        smooth = ndimage.median_filter(np.nan_to_num(im, nan=-55.0), size=3)
        control = float(np.nanmedian(smooth[background]))
        top = float(np.nanpercentile(smooth[center], 97))
        maximum = np.argmax(np.where(center, smooth, -100.0))
        ri, ci = np.unravel_index(maximum, smooth.shape)
        ex, ny = xy(affine, ri, ci)
        lons, lats = transform(crs, 'EPSG:4326', [ex], [ny])
        labels, count = ndimage.label((smooth > control + 10) & center)
        groups = np.bincount(labels.ravel())[1:] if count else np.array([0])
        result[name] = {'water_db': round(control, 1), 'core_p97_db': round(top, 1),
                        'contrast_db': round(top - control, 1), 'peak': [lons[0], lats[0]],
                        'largest_10db_component_m2': int(groups.max()) * 100}
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--lon', type=float, default=LON)
    parser.add_argument('--lat', type=float, default=LAT)
    parser.add_argument('--range', action='append', dest='ranges')
    parser.add_argument('--output', type=Path, default=HERE / 'kumani')
    parser.add_argument('--workers', type=int, default=4)
    args = parser.parse_args()

    items = [item for dates in args.ranges or [EARLY, LATE] for item in scenes(args.lon, args.lat, dates)]
    if not items:
        raise RuntimeError('The catalog returned no scenes')
    tokens = {}
    for item in items:
        href = item['assets']['vv']['href']
        key = urlsplit(href).hostname
        if key not in tokens:
            tokens[key] = sign(href)
    args.output.mkdir(parents=True, exist_ok=True)
    crs, affine = common_grid(args.lon, args.lat)
    with concurrent.futures.ThreadPoolExecutor(max_workers=args.workers) as executor:
        work = {
            executor.submit(measure, item, tokens[urlsplit(item['assets']['vv']['href']).hostname],
                            crs, affine, args.output, args.lon, args.lat): item['id']
            for item in items
        }
        report, failures = [], []
        for future in concurrent.futures.as_completed(work):
            try:
                result = future.result()
            except Exception as err:
                failures.append({'id': work[future], 'failure': type(err).__name__})
                print(f"{work[future]} failed: {type(err).__name__}", flush=True)
            else:
                report.append(result)
                print(f"{result['date']} {result['orbit']} {result['vv']} {result['vh']}", flush=True)
    report.sort(key=lambda result: result['clock'])
    (args.output / 'metrics.json').write_text(json.dumps({'scenes': report, 'failures': failures}, indent=2), encoding='utf-8')


if __name__ == '__main__':
    main()
