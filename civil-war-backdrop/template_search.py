
"""Search the painted flag and tent against other portraits at multiple scales."""
import argparse
import json
from pathlib import Path

import cv2 as cv
import numpy as np

ROOT = Path(__file__).parent
# Right-side background patches. The foreground sitter and frame are excluded.
PATCHES = {
    "zouave": [(550,187),(591,186),(620,191),(651,208),(675,229),(679,505),(666,537),
               (614,529),(554,505),(547,434),(533,368),(501,326),(506,271),(545,249)],
    "boy": [(805,96),(877,96),(903,137),(909,184),(909,328),(881,355),(855,350),
            (833,294),(820,252),(795,218),(790,165),(802,153)],
    "cyrus": [(548,206),(580,207),(611,216),(646,245),(669,279),(686,311),(708,357),
              (718,439),(718,520),(700,548),(680,528),(654,467),(635,428),(625,405),
              (602,388),(583,379),(543,359),(527,340),(519,309),(526,291),(545,283)],
}

def backdrop_texture(gray):
    img = gray.astype("float32")
    difference = img - cv.GaussianBlur(img, (0, 0), 3)
    local_std = np.sqrt(cv.GaussianBlur(difference**2, (0, 0), 8))
    return np.clip(difference / (local_std + 1.2), -3, 3)

def resize(source, size):
    return cv.resize(source, size, interpolation=cv.INTER_AREA)

def reference_templates():
    templates = []
    scales = (0.28,0.35,0.44,0.53,0.63,0.76,0.90,1.08,1.28,1.52)
    for name, points in PATCHES.items():
        gray = cv.imread(str(ROOT / "sources" / f"{name}.jpg"), cv.IMREAD_GRAYSCALE)
        mask = np.zeros(gray.shape, np.uint8)
        pts = np.array(points, np.int32)
        cv.fillPoly(mask, [pts], 255)
        x,y,w,h = cv.boundingRect(pts)
        crop = gray[y:y+h,x:x+w]
        mask = mask[y:y+h,x:x+w]
        for scale in scales:
            size = (max(1,round(w*scale)), max(1,round(h*scale)))
            scaled = backdrop_texture(resize(crop, size))
            trusted = resize(mask, size) > 245
            trusted = cv.erode(trusted.astype("uint8"), np.ones((5,5),np.uint8))
            for reverse in (False, True):
                template = cv.flip(scaled, 1) if reverse else scaled
                include = cv.flip(trusted, 1) if reverse else trusted
                # Normalize energy on the trusted region for interpretable signed NCC.
                weighted = include * template
                energy = np.sqrt(np.sum(weighted**2))
                templates.append((name, scale, reverse, weighted, include.astype("float32"), energy))
    return templates

def scan_file(path, templates):
    src = cv.imread(str(path), cv.IMREAD_GRAYSCALE)
    if src is None:
        return {}
    factor = min(1,550/max(src.shape))
    if factor < 1:
        src = resize(src, (round(src.shape[1]*factor),round(src.shape[0]*factor)))
    texture = backdrop_texture(src)
    power = texture**2
    best = {}
    for name,scale,reverse,template,mask,energy in templates:
        th,tw = mask.shape
        if th > src.shape[0] or tw > src.shape[1]:
            continue
        numerator = cv.matchTemplate(texture, template, cv.TM_CCORR)
        denominator = np.sqrt(np.maximum(cv.matchTemplate(power, mask, cv.TM_CCORR),1))*energy
        values = numerator/denominator
        _,maximum,_,where = cv.minMaxLoc(values)
        if maximum > best.get(name, {"score":-1})["score"]:
            best[name] = {
                "score": maximum, "scale": scale, "mirrored": reverse,
                "rectangle": (where[0],where[1],tw,th),"resize_factor":factor
            }
    return best

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", default="image-cache")
    parser.add_argument("--out", default="template-ranked.json")
    parser.add_argument("--max-files", type=int)
    args = parser.parse_args()
    cv.setNumThreads(2)
    paths = sorted((ROOT / args.cache).glob("*.jpg"))
    if args.max_files:
        paths = paths[:args.max_files]
    templates = reference_templates()
    all_scores = []
    for i, path in enumerate(paths, 1):
        all_scores.append({"image": str(path.relative_to(ROOT)), "scores": scan_file(path, templates)})
        if i%100==0:
            print(f"Processed {i}/{len(paths)}", flush=True)
    all_scores.sort(key=lambda row:max((s["score"] for s in row["scores"].values()),default=-1),reverse=True)
    (ROOT / args.out).write_text(json.dumps({"processed":len(paths),"ranked":all_scores}, indent=2))
    for row in all_scores[:35]:
        print(row["image"], [(name, round(s["score"],4), s["scale"]) for name,s in row["scores"].items()])

if __name__ == "__main__":
    main()

