"""Download reproducible, public LoC image sets for backdrop comparisons."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from io import BytesIO
import json
from pathlib import Path
from urllib.error import HTTPError
from urllib.parse import urlencode
from urllib.request import Request, urlopen

from PIL import Image

HERE = Path(__file__).resolve().parent
CACHE = HERE / "ppoc-cache"
API = "https://www.loc.gov/pictures/search/"
AGENT = "HistoricalBackdropResearch/1.1 (archive metadata reading)"
QUERIES = {
    "backdrop": {"q":"backdrop"},
    "backdrop_subject": {"fi":"subject", "q":"Backdrops--1860-1870"},
    "bridge": {"q":"bridge"},
    "tent": {"q":"tent"},
    "zouave": {"q":"Zouave"},
    "cannon": {"q":"cannon"},
    "landscape": {"q":"landscape"},
}


def get(url, timeout=20):
    request = Request(url, headers={"User-Agent": AGENT})
    with urlopen(request, timeout=timeout) as response:
        return response.read()


def save_json(path, record):
    path.write_text(json.dumps(record, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def catalog_query(entry):
    key, args = entry
    records = []
    i = 1
    expected = 0
    urls = []
    failure = None
    while True:
        url = API + "?" + urlencode({
            "co":"lilj", "st":"gallery", "fo":"json", "c":100, "sp":i, **args,
        })
        try:
            payload = json.loads(get(url))
        except (HTTPError, OSError, ValueError) as error:
            failure = str(error)
            break
        urls.append(url)
        expected = payload["search"]["hits"]
        records.extend(payload["results"])
        if i >= payload["pages"]["total"]:
            break
        i += 1
    return key, {"hits":expected, "records":records, "urls":urls, "failure":failure}


def download(entry):
    item_id, record = entry
    path = CACHE / f"{item_id}.jpg"
    if path.exists():
        return None
    image = record["image"]
    for url in (image.get("full"), image.get("thumb")):
        if not url:
            continue
        try:
            data = get(url)
            with Image.open(BytesIO(data)) as im:
                im.verify()
            path.write_bytes(data)
            return None
        except HTTPError as error:
            if error.code == 429:
                return {"id":item_id, "status":429, "retry_after":error.headers.get("Retry-After")}
            if error.code not in (403,404):
                return {"id":item_id, "status":error.code}
        except (OSError,ValueError) as error:
            return {"id":item_id, "error":str(error)}
    return {"id":item_id, "status":"no preview"}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--metadata-only", action="store_true")
    args = parser.parse_args()
    index = {}
    memberships = {}
    manifest = HERE / "ppoc-catalog.json"
    if manifest.exists():
        result = json.loads(manifest.read_text(encoding="utf-8"))
        index = result["images"]
        memberships = result["queries"]
    else:
        # Spool each query separately so successes remain if another query fails.
        with ThreadPoolExecutor(max_workers=3) as pool:
            for name, output in pool.map(catalog_query, QUERIES.items()):
                for result in output.pop("records"):
                    item_id = result["pk"]
                    if result.get("image",{}).get("full"):
                        index[item_id] = result
                    index_entry = memberships.setdefault(name, {"items":[]})
                    index_entry["items"].append(item_id)
                memberships.setdefault(name, {"items":[]}).update(output)
                print(name,output["hits"],len(memberships[name]["items"]),output["failure"],flush=True)
                save_json(manifest, {"queries":memberships, "images":index})
    print(f"{len(index)} distinct LoC item records with preview URLs",flush=True)
    if args.metadata_only:
        return
    entries = list(index.items())
    CACHE.mkdir(exist_ok=True)
    failures = []
    with ThreadPoolExecutor(max_workers=5) as pool:
        for offset in range(0,len(entries),24):
            batch = entries[offset:offset+24]
            recent = [error for error in pool.map(download,batch) if error]
            failures.extend(recent)
            if offset % 120 == 0:
                print(f"Considered {offset+len(batch)}/{len(entries)} LoC previews",flush=True)
            if any(error.get("status") == 429 for error in recent):
                print("LoC signals a rate limit. Stopping requests for this run.",flush=True)
                break
    save_json(HERE / "ppoc-download-errors.json", failures)
    print(f"{len(list(CACHE.glob('*.jpg')))} LoC images, {len(failures)} errors",flush=True)


if __name__ == "__main__":
    main()
