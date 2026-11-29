
from concurrent.futures import ThreadPoolExecutor
from html import unescape
from html.parser import HTMLParser
import json
from pathlib import Path
from urllib.parse import urlencode

from collect import fetch

ROOT = Path(__file__).parent
WP = "https://www.militaryimagesmagazine-digital.com/wp-json/wp/v2/"
TERMS = ("behind the backdrop", "camp scene backdrops", "backdrop camp scene")

def wordpress(path, params):
    return json.loads(fetch(WP + path + "?" + urlencode(params)))

class Illustrations(HTMLParser):
    def __init__(self):
        super().__init__()
        self.images = []
    def handle_starttag(self, tag, fields):
        attrs = dict(fields)
        if tag == "img" and "src" in attrs:
            self.images.append((attrs["src"], attrs.get("alt", "")))

def catalog():
    hits = set()
    for term in TERMS:
        hits.update(
            row["id"] for row in wordpress(
                "search", {"search": term, "subtype": "post", "per_page": 100}
            )
        )
    found = sorted(hits)
    rows = []
    for start in range(0,len(found),15):
        posts = wordpress("posts", {
            "include": ",".join(str(x) for x in found[start:start+15]), "per_page":15,
            "_fields":"id,link,title,content",
        })
        for post in posts:
            page = Illustrations()
            page.feed(post["content"]["rendered"])
            rows.extend(
                {"id": f"{post['id']}-{i:02d}", "title": unescape(post["title"]["rendered"]),
                 "source": post["link"], "url": src, "caption": alt}
                for i,(src,alt) in enumerate(page.images,1)
                if "/wp-content/uploads/" in src
            )
    return rows

def download(item):
    path = ROOT / "trade-cache" / (item["id"] + ".jpg")
    if not path.exists():
        try:
            path.write_bytes(fetch(item["url"]))
        except Exception as exc:
            return [item["id"], str(exc)]
    return None

def main():
    (ROOT / "trade-cache").mkdir(exist_ok=True)
    metadata = ROOT / "trade-catalog.json"
    if metadata.exists():
        data = json.loads(metadata.read_text(encoding="utf-8"))
    else:
        data = catalog()
        metadata.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
    with ThreadPoolExecutor(max_workers=8) as pool:
        failures = [error for error in pool.map(download, data) if error is not None]
    (ROOT / "trade-errors.json").write_text(json.dumps(failures, indent=2), encoding="utf-8")
    print(f"{len(data)} trade figures, {len(failures)} could not be retrieved")

if __name__ == "__main__":
    main()

