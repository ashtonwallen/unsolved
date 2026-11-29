"""Rank small diagnostic regions and two-region geometry on Civil War portraits."""
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
import argparse
import json
from pathlib import Path
import sys

import cv2 as cv
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from template_search import backdrop_texture, resize

REGIONS = {
    "arch": (184, 478, 269, 580),
    "flag": (550, 197, 639, 261),
    "tent": (546, 329, 628, 471),
    "cannon": (561, 601, 686, 751),
}
PAIRS = (
    ("flag", "tent"),
    ("arch", "tent"),
    ("arch", "cannon"),
    ("tent", "cannon"),
)
SCALES = (0.24, 0.30, 0.37, 0.44, 0.53, 0.62, 0.73, 0.85, 0.98, 1.13, 1.30)
MAX_IMAGE_DIMENSION = 480


@dataclass
class Patch:
    name: str
    origin: tuple
    texture: np.ndarray
    mask: np.ndarray
    norm: float


def templates():
    source = cv.imread(str(ROOT / "sources" / "zouave.jpg"), cv.IMREAD_GRAYSCALE)
    all_sets = []
    for mirrored in (False, True):
        for scale in SCALES:
            patches = {}
            for name, (x0, y0, x1, y1) in REGIONS.items():
                crop = source[y0:y1, x0:x1]
                if mirrored:
                    crop = cv.flip(crop, 1)
                height, width = crop.shape
                texture = backdrop_texture(resize(crop, (round(width*scale), round(height*scale))))
                mask = np.ones(texture.shape, dtype=np.float32)
                mask[[0, -1], :] = 0
                mask[:, [0, -1]] = 0
                texture *= mask
                origin_x = source.shape[1] - x1 if mirrored else x0
                patches[name] = Patch(
                    name, (round(origin_x*scale), round(y0*scale)),
                    texture, mask, float(np.linalg.norm(texture)),
                )
            all_sets.append((mirrored, scale, patches))
    return all_sets


def score_map(texture, power, patch):
    numerator = cv.matchTemplate(texture, patch.texture, cv.TM_CCORR)
    denominator = cv.matchTemplate(power, patch.mask, cv.TM_CCORR)
    return numerator / (np.sqrt(np.maximum(denominator, 1)) * patch.norm)


def geometric_match(maps, a, b):
    """Test pairs with a shared image transform and a small placement tolerance."""
    map_a = maps[a.name]
    map_b = maps[b.name]
    dx = b.origin[0] - a.origin[0]
    dy = b.origin[1] - a.origin[1]
    if not map_a.size or not map_b.size:
        return None
    tolerance = max(2, min(12, round(np.hypot(dx, dy) * 0.045)))
    left = max(0, -dx)
    top = max(0, -dy)
    right = min(map_a.shape[1], map_b.shape[1] - dx)
    bottom = min(map_a.shape[0], map_b.shape[0] - dy)
    if right <= left or bottom <= top:
        return None
    region_a = map_a[top:bottom, left:right]
    kernel = np.ones((2*tolerance+1, 2*tolerance+1), np.uint8)
    local_b = cv.dilate(map_b, kernel)[top+dy:bottom+dy, left+dx:right+dx]
    combined = np.minimum(region_a, local_b)
    _, best, _, (x, y) = cv.minMaxLoc(combined)
    return best, (x+left, y+top)


def scan(path, sets):
    source = cv.imread(str(path), cv.IMREAD_GRAYSCALE)
    if source is None:
        return None
    height, width = source.shape
    factor = min(1, MAX_IMAGE_DIMENSION / max(width, height))
    texture = backdrop_texture(resize(source, (round(width*factor), round(height*factor))))
    power = texture**2
    scores = defaultdict(dict)
    for mirrored, scale, patches in sets:
        maps = {}
        for name, patch in patches.items():
            if any(a > b for a, b in zip(patch.texture.shape, texture.shape)):
                continue
            values = score_map(texture, power, patch)
            maps[name] = values
            _, best, _, place = cv.minMaxLoc(values)
            if best > scores[name].get("score", -1):
                scores[name] = {
                    "score":best, "xy":place, "scale":scale, "mirrored":mirrored,
                }
        for first, second in PAIRS:
            if first not in maps or second not in maps:
                continue
            found = geometric_match(maps, patches[first], patches[second])
            if found is None:
                continue
            best, place = found
            key = first + "+" + second
            if best > scores[key].get("score", -1):
                scores[key] = {
                    "score":best, "xy":place, "scale":scale, "mirrored":mirrored,
                }
    return {"image":str(path.relative_to(ROOT)), "scores":scores, "factor":factor}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("sources", nargs="+", help="Directories relative to the project root")
    parser.add_argument("--out", required=True, help="Result JSON relative to the project root")
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    paths = [
        path for name in args.sources for path in sorted((ROOT / name).glob("*.jpg"))
        if not path.stem.endswith("-note")
    ]
    cv.setNumThreads(1)
    sets = templates()
    rows = []
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        for index, result in enumerate(pool.map(lambda path:scan(path,sets), paths), start=1):
            if result:
                rows.append(result)
            if index % 100 == 0:
                print(f"Scored {index}/{len(paths)}", flush=True)
    ranks = {}
    for key in (*REGIONS, *[a+"+"+b for a,b in PAIRS]):
        top = sorted(rows, key=lambda row:row["scores"].get(key, {}).get("score",-1), reverse=True)
        ranks[key] = [{"image":item["image"], **item["scores"][key]} for item in top[:30]
                      if key in item["scores"]]
    out = ROOT / args.out
    out.write_text(json.dumps({"processed":len(rows),"rankings":ranks,"rows":rows},indent=2)+"\n",encoding="utf-8")
    print(f"Wrote {len(rows)} file results to {out}")


if __name__ == "__main__":
    main()
