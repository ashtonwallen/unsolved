
"""Query public Civil War Photo Sleuth regiment results without uploading a photo."""
from concurrent.futures import ThreadPoolExecutor
import http.cookiejar
from io import BytesIO
import json
from pathlib import Path
import re
import time
import urllib.parse
import urllib.request

from PIL import Image

ROOT = Path(__file__).parent
BASE = "https://www.civilwarphotosleuth.com/"
REGIMENTS = (
    ("NJ",33), ("NJ",35), ("NY",5), ("NY",9), ("NY",17),
    ("NY",146), ("NY",165), ("NY",178), ("PA",114), ("MI",5),
)

def catalog(regiment):
    state, number = regiment
    browser = urllib.request.build_opener(
        urllib.request.HTTPCookieProcessor(http.cookiejar.CookieJar())
    )
    browser.addheaders = [("User-Agent","Mozilla/5.0")]
    filters = dict(army="U", regName=state, regNumber=number, branch="Infantry")
    page = BASE + "search/results/?" + urllib.parse.urlencode(filters)
    with browser.open(page, timeout=12) as response:
        html = response.read().decode()
    worker_match = re.search(r"var search_worker_id = \x60([^\x60]+)", html)
    if not worker_match:
        raise RuntimeError("Public search page did not include a worker identifier.")
    suffix = urllib.parse.urlencode(dict(filters, api_key="1234567890", search_worker_id=worker_match[1]))
    req = urllib.request.Request(
        BASE + "api/v1/search/?" + suffix,
        headers={"Referer":page, "X-Requested-With":"XMLHttpRequest"}
    )
    for _ in range(5):
        with browser.open(req, timeout=12) as response:
            result = json.load(response)
        if result.get("success") == "success":
            print(state,number,len(result.get("results",[])),result.get("totalcount"),flush=True)
            return (
                (state,number,len(result.get("results",[])),result.get("totalcount")),
                result.get("results",[]),
            )
        time.sleep(.75)
    raise RuntimeError(f"Public search for {state} {number} did not finish.")

def download(photo):
    ident = str(photo["photo_id"])
    images = photo.get("img_url", [])
    if isinstance(images, str):
        images = [images]
    outputs = []
    for index, url in enumerate(filter(None, images)):
        key = f"{ident}-{index+1}"
        path = ROOT / "cwps-cache" / (key + ".jpg")
        if not path.exists():
            try:
                with urllib.request.urlopen(url, timeout=15) as response:
                    with Image.open(BytesIO(response.read())) as source:
                        source.thumbnail((1200,1200))
                        source.convert("RGB").save(path, quality=91)
            except Exception as exc:
                print(ident, "image retrieval error", type(exc).__name__, flush=True)
                continue
        outputs.append({"id":key, "photo_id":ident, "source":BASE+f"photos/view/{ident}/"})
    return outputs

def main():
    (ROOT / "cwps-cache").mkdir(exist_ok=True)
    rows = {}
    search_counts = []
    for regiment in REGIMENTS:
        try:
            counts, photos = catalog(regiment)
            search_counts.append(counts)
            rows.update({photo["photo_id"]:photo for photo in photos})
        except Exception as exc:
            print(*regiment, type(exc).__name__, str(exc)[:120], flush=True)
    with ThreadPoolExecutor(max_workers=5) as pool:
        images = [row for rows in pool.map(download, rows.values()) for row in rows]
    (ROOT / "cwps-catalog.json").write_text(
        json.dumps({"regiments":search_counts,"images":images}, indent=2), encoding="utf-8"
    )
    print(len(images),"images saved from",len(rows),"public profiles")

if __name__ == "__main__":
    main()

