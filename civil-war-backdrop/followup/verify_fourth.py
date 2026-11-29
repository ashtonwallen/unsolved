"""Verify and illustrate the backdrop in LoC ppmsca.88917."""
import json
import math
from pathlib import Path
import sys

import cv2 as cv
import numpy as np
from PIL import Image, ImageDraw, ImageFont, ImageOps

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT))
from template_search import backdrop_texture

PATCHES = {
    "flag": (546, 197, 640, 264),
    "tree": (522, 267, 590, 329),
    "crossed support": (573, 424, 615, 465),
    "tent folds": (631, 428, 674, 542),
    "pail": (574, 525, 620, 569),
}
EXPECTED_SCALE = 1.16
EXPECTED_SHIFT = (-143, 62)


def match_detail(reference, candidate, box):
    x0, y0, x1, y1 = box
    patch = reference[y0:y1, x0:x1]
    proposed_x = round(x0*EXPECTED_SCALE + EXPECTED_SHIFT[0])
    proposed_y = round(y0*EXPECTED_SCALE + EXPECTED_SHIFT[1])
    border = 35
    left = proposed_x - border
    top = proposed_y - border
    right = proposed_x + round((x1-x0)*1.24) + border
    bottom = proposed_y + round((y1-y0)*1.24) + border
    window = backdrop_texture(candidate[top:bottom, left:right])
    best = None
    for scale in np.linspace(1.05, 1.24, 20):
        scaled_w = round((x1-x0)*scale)
        scaled_h = round((y1-y0)*scale)
        template = cv.resize(patch, (scaled_w,scaled_h), interpolation=cv.INTER_LINEAR)
        scores = cv.matchTemplate(window, backdrop_texture(template), cv.TM_CCOEFF_NORMED)
        _, score, _, (x, y) = cv.minMaxLoc(scores)
        if best is None or score > best["score"]:
            best = {
                "source_box":box, "target_box":[left+x,top+y,left+x+scaled_w,top+y+scaled_h],
                "score":score, "scale":scale,
            }
    return best


def measure_registration(results):
    def midpoint(box):
        x0, y0, x1, y1 = box
        return complex((x0+x1)/2, (y0+y1)/2)

    anchors = ("flag", "tent folds")
    a,b = (results[name] for name in anchors)
    gain = (midpoint(b["target_box"])-midpoint(a["target_box"])) / (
        midpoint(b["source_box"])-midpoint(a["source_box"])
    )
    offset = midpoint(a["target_box"])-gain*midpoint(a["source_box"])
    detail_checks = {}
    for name, row in results.items():
        predicted = midpoint(row["source_box"])*gain + offset
        measured = midpoint(row["target_box"])
        detail_checks[name] = {
            "predicted_center":[predicted.real, predicted.imag],
            "measured_center":[measured.real, measured.imag],
            "residual_pixels":abs(predicted-measured),
            "fit_anchor":name in anchors,
        }
    return {
        "scale":abs(gain),
        "rotation_degrees":math.degrees(math.atan2(gain.imag, gain.real)),
        "detail_checks":detail_checks,
    }


def portrait_panel(paths):
    canvas = Image.new("RGB", (1552, 615), "#f6f3ec")
    draw = ImageDraw.Draw(canvas)
    heading = ImageFont.load_default(size=26)
    normal = ImageFont.load_default(size=18)
    draw.text((20, 14), "Four Civil War portraits with the same painted backdrop", fill="#222222", font=heading)
    for n, (title, id_, path, box) in enumerate(paths):
        x = 20 + n*385
        with Image.open(path) as image:
            detail = ImageOps.autocontrast(image.convert("L").crop(box), cutoff=(0.5,0.5))
            detail.thumbnail((355,490), Image.Resampling.LANCZOS)
        canvas.paste(detail, (x+(355-detail.width)//2, 62))
        draw.text((x, 557), title, fill="#222222", font=normal)
        draw.text((x, 581), f"Library of Congress · {id_}", fill="#444444", font=normal)
    canvas.save(HERE / "four-matching-portraits.png")


def comparison(ref_img, new_img, results):
    labels = ("flag", "tent folds", "pail")
    canvas = Image.new("RGB", (1014, 530), "#f6f3ec")
    draw = ImageDraw.Draw(canvas)
    title = ImageFont.load_default(size=25)
    font = ImageFont.load_default(size=17)
    draw.text((14, 11), "Backdrop details in two separate photographs", fill="#222222", font=title)
    draw.text((14, 46), "Top: Zouave portrait, ppmsca.27235   |   Bottom: fourth portrait, ppmsca.88917",
              fill="#222222", font=font)
    result = {key:results[key] for key in labels}
    # Crop modest surroundings to show the exact paint strokes in context.
    for j, (detail, record) in enumerate(result.items()):
        x = j*338
        draw.text((x+12, 77), detail.capitalize(), fill="#222222", font=font)
        for i, (img, box) in enumerate(((ref_img,record["source_box"]),(new_img,record["target_box"]))):
            x0,y0,x1,y1 = box
            enlarged = img.crop((x0-9,y0-9,x1+9,y1+9))
            patch = ImageOps.autocontrast(enlarged.convert("L"), cutoff=(0.4,0.4))
            fit = min(310/patch.width,184/patch.height)
            patch=patch.resize((round(patch.width*fit),round(patch.height*fit)),Image.Resampling.LANCZOS)
            position=(x+(338-patch.width)//2, 110+i*205)
            canvas.paste(patch,position)
    canvas.save(HERE / "matched-backdrop-details.png")


def main():
    reference = ROOT / "sources" / "zouave.jpg"
    candidate = HERE / "fourth-portrait-88917.jpg"
    im_a = cv.imread(str(reference), cv.IMREAD_GRAYSCALE)
    im_b = cv.imread(str(candidate), cv.IMREAD_GRAYSCALE)
    results = {name:match_detail(im_a,im_b,box) for name,box in PATCHES.items()}
    (HERE / "fourth-patch-comparison.json").write_text(
        json.dumps(results,indent=2)+"\n",encoding="utf-8"
    )
    (HERE / "fourth-registration.json").write_text(
        json.dumps(measure_registration(results),indent=2)+"\n",encoding="utf-8"
    )
    portrait_panel([
        ("Soldier who wrote to Cyrus", "ppmsca.32077", ROOT / "sources" / "cyrus.jpg", (165,180,730,856)),
        ("Soldier in Zouave uniform", "ppmsca.27235", reference, (171,176,703,839)),
        ("Unidentified boy", "ppmsca.36463", ROOT / "sources" / "boy.jpg", (583,64,939,496)),
        ("Fourth portrait, right-hand plate", "ppmsca.88917", candidate, (160,180,695,840)),
    ])
    with Image.open(reference) as a, Image.open(candidate) as b:
        comparison(a,b,results)
    print(json.dumps(results,indent=2))


if __name__ == "__main__":
    main()
