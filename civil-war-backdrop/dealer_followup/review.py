"""Build a contact sheet of replayed dealer images and summarize public catalog searches."""

from hashlib import sha256
from html import unescape
import json
from pathlib import Path

from PIL import Image, ImageDraw


ROOT = Path(__file__).parent


def asset_contact_sheet():
    assets = sorted((ROOT / "assets").glob("*.jpg"))
    distinct = {}
    for asset in assets:
        distinct.setdefault(sha256(asset.read_bytes()).hexdigest(), asset)

    columns, width, height = 5, 210, 195
    rows = (len(distinct) + columns - 1) // columns
    sheet = Image.new("RGB", (columns * width, rows * height), "white")
    draw = ImageDraw.Draw(sheet)
    failed = []
    for position, asset in enumerate(distinct.values(), start=1):
        y, x = divmod(position - 1, columns)
        x, y = width * x, height * y
        name = asset.name.split("-", 1)[-1] if asset.name[:1].isdigit() else asset.name
        try:
            with Image.open(asset) as img:
                img.thumbnail((width - 18, height - 28))
                sheet.paste(img.convert("RGB"), (x + (width - img.width) // 2, y))
        except OSError:
            failed.append(asset.name)
        draw.text((x + 4, y + height - 25), f"{position}. {name[:32]}", fill="black")
    sheet.save(ROOT / "archived-assets-contact-sheet.jpg", quality=90)
    print(f"{len(assets)} files, {len(distinct)} distinct payloads, {len(failed)} failed image decodes")
    print(*failed, sep="\n")


def dealer_search_titles():
    seen = {}
    for path in sorted((ROOT / "uniondb").glob("search-*.json")):
        results = json.loads(path.read_text(encoding="utf-8"))
        print(f"{path.stem} returned {len(results)} entries")
        for result in results:
            entry = seen.setdefault(result["id"], {
                "title": unescape(result["name"]),
                "url": result["permalink"],
                "image": result["images"][0]["src"] if result["images"] else None,
                "searches": [],
            })
            entry["searches"].append(path.stem.removeprefix("search-"))
    output = ROOT / "uniondb" / "matched-product-titles.json"
    output.write_text(json.dumps(list(seen.values()), indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"{len(seen)} distinct products across word searches")


if __name__ == "__main__":
    asset_contact_sheet()
    dealer_search_titles()
