
"""Read the archived storefront's list rows without flattening adjacent items."""
from html.parser import HTMLParser
import json
from pathlib import Path
import re
from urllib.parse import urljoin

ROOT = Path(__file__).parent
ORIGIN = "http://www.sharpsburg-arsenal.com/Images/images.html"

class Inventory(HTMLParser):
    def __init__(self):
        super().__init__()
        self.tables = []
        self.row = None
        self.items = []

    def handle_starttag(self, tag, fields):
        attrs = dict(fields)
        if tag == "table":
            self.tables.append(attrs.get("id", "").lower())
        if tag == "tr" and self.tables and re.fullmatch(r"table\d+", self.tables[-1]):
            self.row = {"text": [], "images": [], "listing_pages": []}
        if self.row is not None and tag == "img":
            url = urljoin(ORIGIN, attrs.get("src", ""))
            if not re.search("clear.?pixel|thumbbutton|back\\.jpg", url, flags=re.I):
                self.row["images"].append(url)
        if self.row is not None and tag == "a":
            url = urljoin(ORIGIN, attrs.get("href", ""))
            if "/images/" in url.lower() and url != ORIGIN:
                self.row["listing_pages"].append(url)

    def handle_endtag(self, tag):
        if tag == "tr" and self.tables and re.fullmatch(r"table\d+", self.tables[-1]) and self.row is not None:
            actual = dict(self.row, text=" ".join(" ".join(self.row["text"]).split()))
            if actual["text"] and actual["images"]:
                self.items.append(actual)
            self.row = None
        if tag == "table" and self.tables:
            self.tables.pop()

    def handle_data(self,text):
        if self.row is not None:
            self.row["text"].append(text)

def main():
    catalog = []
    for page in sorted((ROOT / "pages").glob("*-images.html")):
        parser = Inventory()
        parser.feed(page.read_text(encoding="latin-1"))
        stamp = page.name.split("-",1)[0]
        catalog.extend(dict(item,capture=stamp,page=page.relative_to(ROOT).as_posix()) for item in parser.items)
        print(stamp,len(parser.items))
    (ROOT / "inventory.json").write_text(json.dumps(catalog,indent=2),encoding="utf-8")
    fingerprints = set()
    for item in catalog:
        if any(key in item["text"].lower() for key in ("black","boy","child","african","backdrop","painted","negro","picket")):
            if item["text"] not in fingerprints:
                fingerprints.add(item["text"])
                print(item["capture"],item["text"])

if __name__ == "__main__":
    main()


