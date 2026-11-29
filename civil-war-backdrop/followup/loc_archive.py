"""Resolve the source archive previews for previously unscored Commons records."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from io import BytesIO
import json
from pathlib import Path
import re
import subprocess
from urllib.error import HTTPError
from urllib.parse import urlencode, urlsplit
from urllib.request import Request, urlopen

from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
OUT = Path(__file__).resolve().parent
CACHE = OUT / "loc-cache"
COMMONS = "https://commons.wikimedia.org/w/api.php"
USER_AGENT = "HistoricBackdropResearch/1.1 (catalog image comparisons)"
DIRECT = re.compile(
    r'https?://(?:tile\.|cdn\.|www\.)?loc\.gov/(?:storage-services/)?service/pnp/'
    r'([-a-zA-Z0-9_/]+?)(?:v\.jpg|r\.jpg|_150px\.jpg|u\.tif)'
)
DIGITAL_ID = re.compile(r'loc\.pnp/(ppmsca|ppmsc|cph)\.(\w+)\b')


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def write_json(path, value):
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def preview_url(path):
    return "https://tile.loc.gov/storage-services/service/pnp/" + path + "r.jpg"


def image_path(body):
    match = DIRECT.search(body)
    if match:
        return match[1]
    match = DIGITAL_ID.search(body)
    if match and match[1] in ("ppmsca", "ppmsc") and match[2].isdigit():
        ident = int(match[2])
        return f"{match[1]}/{ident // 100 * 100}/{ident}"
    return None


def get_metadata(items):
    page_ids = "|".join(item["id"] for item in items)
    params = urlencode(dict(
        action="query", pageids=page_ids, prop="revisions", rvslots="main",
        rvprop="content", formatversion=2, format="json",
    ))
    raw = subprocess.check_output([
        "curl.exe", "-fsSL", "--max-time", "35", "-A", USER_AGENT,
        COMMONS + "?" + params,
    ])
    sources = {}
    for page in json.loads(raw).get("query", {}).get("pages", []):
        slots = page.get("revisions", [{}])[0].get("slots", {})
        body = slots.get("main", {}).get("content", "")
        path = image_path(body)
        if path:
            sources[str(page["pageid"])] = path
    return sources


def download(row):
    out = CACHE / (row["id"] + ".jpg")
    if out.is_file():
        return None
    url = row["url"]
    for candidate in (url, url[:-5] + "v.jpg"):
        try:
            with urlopen(Request(candidate, headers={"User-Agent": USER_AGENT}), timeout=20) as response:
                data = response.read()
            with Image.open(BytesIO(data)) as image:
                image.verify()
            out.write_bytes(data)
            return None
        except HTTPError as error:
            if error.code == 429:
                return (row["id"], "429", error.headers.get("Retry-After"))
            if error.code != 404:
                return (row["id"], str(error.code), None)
        except (OSError, ValueError) as error:
            return (row["id"], str(error), None)
    return (row["id"], "404 both sizes", None)


def priority(title):
    keywords = ("zouave", "bridge", "cannon", "camp", "tent", "artillery", "new york",
                "new jersey", "bayonet", "unidentified soldier", "african american")
    return -sum(word in title.casefold() for word in keywords)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--limit", type=int, default=1607)
    args = parser.parse_args()
    all_items = read_json(ROOT / "commons-catalog.json")
    previous = {p.stem for folder in ("image-cache", "loc-supplement")
                for p in (ROOT / folder).glob("*.jpg")}
    selected = sorted(
        [row for row in all_items if row["id"] not in previous],
        key=lambda row: (priority(row["title"]), row["title"]),
    )[:args.limit]
    manifest = OUT / "loc-source-map.json"
    if manifest.exists():
        mapped = read_json(manifest)
    else:
        mapped = []
        for offset in range(0, len(selected), 48):
            items = selected[offset:offset+48]
            exact = get_metadata(items)
            for item in items:
                path = exact.get(item["id"])
                if path:
                    mapped.append({**item, "url": preview_url(path), "digital_path": path})
        write_json(manifest, mapped)
    get_ids = {row["id"] for row in selected}
    mapped = [row for row in mapped if row["id"] in get_ids]
    print(f"{len(mapped)} direct previews mapped for {len(selected)} records", flush=True)
    CACHE.mkdir(exist_ok=True)
    errors = []
    paths = set()
    unique = []
    for row in mapped:
        if row["digital_path"] not in paths:
            paths.add(row["digital_path"])
            unique.append(row)
    with ThreadPoolExecutor(max_workers=5) as pool:
        for offset in range(0, len(unique), 20):
            batch = unique[offset:offset+20]
            recent = [result for result in pool.map(download, batch) if result]
            errors.extend(recent)
            if offset % 100 == 0:
                print(f"Considered {offset+len(batch)}/{len(unique)}; {len(errors)} errors", flush=True)
            if any(error[1] == "429" for error in recent):
                print("LoC preview service signaled a rate limit. Stopping this batch.", flush=True)
                break
    write_json(OUT / "loc-download-errors.json", errors)
    print(f"{len(list(CACHE.glob('*.jpg')))} image files cached", flush=True)


if __name__ == "__main__":
    main()
