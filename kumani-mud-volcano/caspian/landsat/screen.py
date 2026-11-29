"""Screen small Landsat surface reflectance windows at South Caspian sites."""

import argparse
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from functools import lru_cache
import json
from pathlib import Path
from time import sleep
from urllib.parse import urlparse

import numpy as np
import rasterio
import requests
from rasterio.warp import transform
from rasterio.windows import Window
from scipy.ndimage import label


BASE = "https://planetarycomputer.microsoft.com"
SEARCH = BASE + "/api/stac/v1/search"
FOLDER = Path(__file__).resolve().parent
SITES = {
    "kumani": (49.58986, 39.56667),
    "dashli": (49.71194, 39.62028),
    "gil": (49.48278, 39.94806),
}
BANDS = ("nir08", "swir16", "qa_pixel")
WIDTH = 51
RADIUS = WIDTH // 2


def search(lon, lat, start, end):
    params = {
        "collections": "landsat-c2-l2",
        "bbox": f"{lon-.002},{lat-.002},{lon+.002},{lat+.002}",
        "datetime": f"{start}T00:00:00Z/{end}T23:59:59Z",
        "limit": 100,
    }
    url = SEARCH
    while url:
        resp = requests.get(url, params=params, timeout=25)
        resp.raise_for_status()
        page = resp.json()
        yield from page["features"]
        url = next((item["href"] for item in page["links"] if item["rel"] == "next"), None)
        params = None


@lru_cache(maxsize=12)
def token(account, container):
    for attempt in range(4):
        suffix = f"{account}/{container}" if attempt % 2 else "landsat-c2-l2"
        resp = requests.get(f"{BASE}/api/sas/v1/token/{suffix}", timeout=15)
        if resp.ok:
            return resp.json()["token"]
        if resp.status_code != 429:
            resp.raise_for_status()
        if attempt < 3:
            sleep(min(12, int(resp.headers.get("Retry-After", "4"))))
    resp.raise_for_status()


def signed(href):
    parsed = urlparse(href)
    return href + "?" + token(parsed.hostname.split(".")[0], parsed.path.split("/")[1])


def window(ds, lon, lat):
    x, y = transform("EPSG:4326", ds.crs, [lon], [lat])
    row, col = ds.index(x[0], y[0])
    return Window(col - RADIUS, row - RADIUS, WIDTH, WIDTH)


def fetch_site(item, site, out):
    fname = out / f"{site}_{item['id']}.npz"
    if fname.exists():
        with np.load(fname) as cached:
            return [cached[band] for band in BANDS]
    arrays = []
    with rasterio.Env(GDAL_DISABLE_READDIR_ON_OPEN="EMPTY_DIR",
                      GDAL_HTTP_TIMEOUT=16, GDAL_HTTP_MAX_RETRY=2):
        for band in BANDS:
            with rasterio.open(signed(item["assets"][band]["href"])) as ds:
                arr = ds.read(1, window=window(ds, *SITES[site]), boundless=True)
                arrays.append(arr)
    np.savez_compressed(fname, **dict(zip(BANDS, arrays, strict=True)))
    return arrays


def summarize(arrays):
    nir, swir, qa = arrays
    nir = nir * .0000275 - .2
    swir = swir * .0000275 - .2
    distance = np.hypot(*np.indices(qa.shape) - RADIUS)
    inside = distance <= 16
    safe = ((qa & 63) == 0) & (qa != 0)
    quality = safe & inside
    land_like = (nir > .040) & (swir > .023) & quality
    labels, _ = label(land_like)
    masses = np.bincount(labels.ravel())
    masses[0] = 0
    background_mask = (distance >= 19) & (distance <= 24) & safe
    if background_mask.sum() >= 100:
        nir_background = np.median(nir[background_mask])
        swir_background = np.median(swir[background_mask])
        contrasted = (land_like & (nir > nir_background + .025)
                      & (swir > swir_background + .018))
        contrast_labels, _ = label(contrasted)
        contrast_sizes = np.bincount(contrast_labels.ravel())
        contrast_sizes[0] = 0
        contrast_peak = int(contrast_sizes.max())
    else:
        contrast_peak = None
    return {
        "clear_fraction": round(float(quality.sum() / inside.sum()), 3),
        "land_like_pixels": int(land_like.sum()),
        "largest_pixels": int(masses.max()),
        "contrast_largest_pixels": contrast_peak,
        "peak_nir": round(float(nir[quality].max()), 4) if quality.any() else None,
        "peak_swir": round(float(swir[quality].max()), 4) if quality.any() else None,
    }


def process(args):
    site, item, out = args
    result = {
        "site": site, "id": item["id"],
        "date": item["properties"]["datetime"][:10],
        "cloud": item["properties"]["eo:cloud_cover"],
    }
    try:
        result.update(summarize(fetch_site(item, site, out)))
    except Exception as exc:
        result["error"] = str(exc).split("?")[0]
    return result


def catalog(site, mode):
    filename = FOLDER / f"catalog_{site}_{mode}.json"
    if filename.exists():
        return json.loads(filename.read_text(encoding="utf-8"))
    groups = defaultdict(list)
    if mode == "control":
        dates = (["2022-11-18", "2023-02-14", "2024-12-25"] if site == "kumani"
                 else ["2021-06-08", "2021-06-24", "2021-07-10", "2021-07-26", "2021-08-11"])
        for day in dates:
            for item in search(*SITES[site], day, day):
                groups[day].append(item)
    elif mode == "extension":
        for year in range(1984, 1993):
            for item in search(*SITES[site], f"{year}-01-01", f"{year}-12-31"):
                if "_T1" in item["id"] and item["properties"]["eo:cloud_cover"] <= 45:
                    groups[item["properties"]["datetime"][:10]].append(item)
    else:
        for year in range(1984, 2016):
            for item in search(*SITES[site], f"{year}-05-01", f"{year}-10-31"):
                if "_T1" not in item["id"] or item["properties"]["eo:cloud_cover"] > 35:
                    continue
                month = int(item["properties"]["datetime"][5:7])
                groups[(year, month // 2)].append(item)
    chosen = [min(items, key=lambda item: item["properties"]["eo:cloud_cover"])
              for items in groups.values()]
    chosen.sort(key=lambda item: item["properties"]["datetime"])
    filename.write_text(json.dumps(chosen), encoding="utf-8")
    return chosen


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("site", choices=SITES)
    p.add_argument("mode", choices=["control", "archive", "extension"])
    cmd = p.parse_args()
    out = FOLDER / "windows"
    out.mkdir(exist_ok=True)
    features = catalog(cmd.site, cmd.mode)
    print(f"Catalogued {len(features)} scenes", flush=True)
    uncached = next((item for item in features
                     if not (out / f"{cmd.site}_{item['id']}.npz").exists()), None)
    if uncached:
        signed(uncached["assets"][BANDS[0]]["href"])
    resultfile = FOLDER / f"metrics_{cmd.site}_{cmd.mode}.jsonl"
    args = [(cmd.site, item, out) for item in features]
    with ThreadPoolExecutor(max_workers=6) as workers, resultfile.open("w", encoding="utf-8") as f:
        for result in workers.map(process, args):
            f.write(json.dumps(result) + "\n")
            f.flush()
            print(json.dumps(result), flush=True)


if __name__ == "__main__":
    main()
