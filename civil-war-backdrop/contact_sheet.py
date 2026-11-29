
"""Render a catalog shortlist with the detector's best patch marked."""
import argparse
import json
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).parent

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("results")
    parser.add_argument("--top", type=int, default=24)
    args = parser.parse_args()
    ranked = json.loads((ROOT / args.results).read_text(encoding="utf-8"))["ranked"][:args.top]
    columns = 6
    cell_width, cell_height = 196, 240
    canvas = Image.new("RGB", (cell_width*columns, (len(ranked)+columns-1)//columns*cell_height), "#fff")
    draw = ImageDraw.Draw(canvas)
    font = ImageFont.load_default(size=13)
    for index, row in enumerate(ranked):
        f = ROOT / row["image"]
        if not row["scores"]:
            continue
        name, hit = max(row["scores"].items(), key=lambda pair: pair[1]["score"])
        original = Image.open(f).convert("RGB")
        visual = original.copy()
        visual.thumbnail((cell_width-14,cell_height-35))
        factor = visual.width / original.width / hit["resize_factor"]
        x = index%columns*cell_width + (cell_width-visual.width)//2
        y = index//columns*cell_height + 5
        canvas.paste(visual, (x,y))
        u,v,w,h = hit["rectangle"]
        draw.rectangle((x+u*factor,y+v*factor,x+(u+w)*factor,y+(v+h)*factor), outline="#52e790", width=2)
        cx = index%columns*cell_width+7
        cy = index//columns*cell_height+cell_height-25
        draw.text((cx,cy),f"{f.stem}  {name}  {hit['score']:.3f}",fill="#111",font=font)
    canvas.save(ROOT / (Path(args.results).stem+"-review.png"))

if __name__ == "__main__":
    main()

