
import argparse
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import subprocess
import urllib.parse

ROOT = Path(__file__).parent
CACHE = ROOT / "image-cache"
SOURCES = ROOT / "sources"
USER_AGENT = "CivilWarBackdropResearch/1.0 (independent historical catalog image research)"
COMMONS = "https://commons.wikimedia.org/w/api.php"
COLLECTION = "Category:Liljenquist Family Collection of Civil War Photographs"
ANCHORS = {
    "boy": 36463,
    "zouave": 27235,
    "cyrus": 32077,
    "cyrus-note": 32078,
}

def fetch(url):
    return subprocess.check_output([
        "curl.exe", "-fsSL", "--retry", "1", "--max-time", "25", "-A", USER_AGENT, url
    ], stderr=subprocess.PIPE)

def commons(params):
    return json.loads(fetch(COMMONS + "?" + urllib.parse.urlencode(dict(params, format="json"))))

def catalog():
    cache = ROOT / "commons-catalog.json"
    if cache.exists():
        return json.loads(cache.read_text(encoding="utf-8"))
    params = {
        "action": "query", "generator": "categorymembers", "gcmtitle": COLLECTION,
        "gcmtype": "file", "gcmlimit": 50, "prop": "imageinfo",
        "iiprop": "url|size|mime", "iiurlwidth": 640,
    }
    next_page = {}
    items = []
    while True:
        result = commons(dict(params, **next_page))
        for entry in result["query"]["pages"].values():
            info = entry["imageinfo"][0]
            if info.get("mime") in {"image/jpeg", "image/png", "image/tiff"} and info.get("thumburl"):
                items.append({
                    "id": str(entry["pageid"]), "title": entry["title"],
                    "url": info["thumburl"], "original": info["url"], "source": info["descriptionurl"],
                })
        next_page = result.get("continue")
        if not next_page:
            break
    cache.write_text(json.dumps(items, indent=2, ensure_ascii=False), encoding="utf-8")
    return items

def archive_image(number):
    return f"https://tile.loc.gov/storage-services/service/pnp/ppmsca/{number // 100 * 100}/{number}v.jpg"

def fetch_anchors():
    SOURCES.mkdir(exist_ok=True)
    for name, number in ANCHORS.items():
        out = SOURCES / f"{name}.jpg"
        if not out.exists():
            out.write_bytes(fetch(archive_image(number)))

def fetch_image(item):
    out = CACHE / f"{item['id']}.jpg"
    if not out.exists():
        try:
            out.write_bytes(fetch(item["url"]))
        except subprocess.CalledProcessError as exc:
            return [item["id"], exc.stderr.decode(errors="replace").strip()]
    return None

def main():
    parser = argparse.ArgumentParser(description="Cache public Commons previews in bounded batches")
    parser.add_argument("--limit", type=int, default=100,
                        help="Maximum new image requests in this run")
    args = parser.parse_args()
    fetch_anchors()
    items = catalog()
    CACHE.mkdir(exist_ok=True)
    items.sort(key=lambda item: ("backdrop" not in item["title"].lower(), item["title"]))
    missing = [item for item in items if not (CACHE / f"{item['id']}.jpg").exists()]
    errors = []
    attempted = 0
    with ThreadPoolExecutor(max_workers=3) as pool:
        for start in range(0, min(args.limit, len(missing)), 6):
            batch = missing[start:min(start + 6, args.limit)]
            problems = [problem for problem in pool.map(fetch_image, batch) if problem]
            attempted += len(batch)
            errors.extend(problems)
            if any("429" in error[1] for error in problems):
                print("Commons rate limited the image requests. Stopping the batch.")
                break
    (ROOT / "download-errors.json").write_text(json.dumps(errors, indent=2), encoding="utf-8")
    print(f"{attempted} requests attempted; {len(errors)} errors; {len(items)} indexed records")

if __name__ == "__main__":
    main()

