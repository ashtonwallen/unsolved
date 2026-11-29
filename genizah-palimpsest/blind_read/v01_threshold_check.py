"""Check native-size channel and threshold stability of V01 geometry.

The binary screens are a sensitivity aid. Their connected components are not
claimed as letter boundaries. The camera channels are not separate exposures.
"""
from pathlib import Path
import json
import cv2
import numpy as np
from PIL import Image, ImageDraw

ROOT = Path(__file__).resolve().parent
AREAS = {
    "V01 putative bowl": (994, 1082, 1019, 1103),
    "V01 broad cap and stem": (1018, 1080, 1037, 1105),
    "V01 fold crossing": (1084, 1075, 1110, 1104),
    "Later bold ring": (1135, 429, 1172, 466),
    "Crease": (1148, 1066, 1184, 1090),
}
CENTERS = {
    "V01 putative bowl": (1006, 1094),
    "V01 fold crossing": (1099, 1090),
    "Later bold ring": (1153, 445),
}
FINE_SIGMAS = (0.8, 1.6)
PERCENTILES = (35, 40, 45, 50, 55, 60, 70, 76, 82, 88, 94)
PAD = 25

def topology(binary, center):
    # Add one pixel of background around the ROI so explicit interior counters
    # can be distinguished from open spaces at its masked border.
    background = np.pad(~binary, 1, constant_values=True)
    count_fg, _, fg_stats, _ = cv2.connectedComponentsWithStats(
        binary.astype(np.uint8), connectivity=8)
    count_bg, bg_labels, bg_stats, _ = cv2.connectedComponentsWithStats(
        background.astype(np.uint8), connectivity=4)
    outward = bg_labels[0, 0]
    holes = [int(bg_stats[k, cv2.CC_STAT_AREA]) for k in range(1, count_bg)
             if k != outward and bg_stats[k, cv2.CC_STAT_AREA] >= 12]
    regions = [int(fg_stats[k, cv2.CC_STAT_AREA]) for k in range(1, count_fg)
               if fg_stats[k, cv2.CC_STAT_AREA] >= 12]
    at_center = False
    if center is not None:
        col, row = center
        center_label = bg_labels[row + 1, col + 1]
        at_center = bool(center_label not in (0, outward) and
                         bg_stats[center_label, cv2.CC_STAT_AREA] >= 12)
    return len(regions), holes, at_center

def examine():
    image = Image.open(ROOT / "verso-full.jpg")
    factor = image.width / 1800
    canvas = Image.new("RGB", (1420, 1060), "white")
    draw = ImageDraw.Draw(canvas)
    evidence = {}
    for side, (area, bounds) in enumerate(AREAS.items()):
        y = 22 + side * 206
        draw.text((12, y), f"{area}  {bounds} in 1800-wide verso coordinates", fill="black")
        original = image.crop(tuple(round(v * factor) for v in bounds))
        thumb = original.resize((190, 152))
        canvas.paste(thumb, (12, y+36))
        draw.text((13, y+20), "RGB", fill="black")
        x0, y0, x1, y1 = bounds
        extended = (x0-PAD, y0-PAD, x1+PAD, y1+PAD)
        rgb = np.asarray(image.crop(tuple(round(v * factor) for v in extended)))
        op = -np.log(rgb.astype(np.float32)+2)
        bg = cv2.GaussianBlur(op, (0, 0), 24)
        p = round(PAD*factor)
        area_stats = []
        center = None
        if area in CENTERS:
            cx, cy = CENTERS[area]
            center = round((cx-x0)*factor), round((cy-y0)*factor)
        for channel, ch in enumerate("RGB"):
            plane = op[..., channel]
            uv = (cv2.GaussianBlur(plane, (0, 0), 1.6) -
                  bg[..., channel])[p:-p,p:-p]
            c = 222 + channel*399
            draw.text((c, y+20), f"{ch} local ink density", fill="black")
            a, b = np.quantile(uv, (0.07, 0.93))
            raster = np.uint8((1-np.clip((uv-a)/(b-a),0,1))*255)
            canvas.paste(Image.fromarray(raster).resize((122,152)),(c,y+36))
            for j, percentile in enumerate((35, 50, 76)):
                kth = uv > np.percentile(uv, percentile)
                page = Image.fromarray(np.uint8(~kth)*255)
                xx = c + 127 + j*88
                canvas.paste(page.resize((83,152),Image.Resampling.NEAREST),(xx,y+36))
                draw.text((xx+20,y+191), f"p{percentile}", fill="black")
            for sigma in FINE_SIGMAS:
                test = cv2.GaussianBlur(plane, (0, 0), sigma) - bg[...,channel]
                test = test[p:-p,p:-p]
                for percentile in PERCENTILES:
                    binary = test > np.percentile(test, percentile)
                    n, holes, center_hit = topology(binary, center)
                    area_stats.append(dict(channel=ch,sigma=sigma,percentile=percentile,
                                           components=n,loops=len(holes),hole_sizes=holes,
                                           targeted_counter=center_hit))
        evidence[area] = {
            "coordinates_1800": bounds,
            "threshold_trials": area_stats,
            "any_fully_closed_counter": sum(v["loops"]>0 for v in area_stats),
            "specified_center_closed_counter": sum(v["targeted_counter"] for v in area_stats),
        }
    canvas.save(ROOT / "v01-threshold-check.png")
    (ROOT / "v01-threshold-check.json").write_text(json.dumps(evidence, indent=2),encoding="utf-8")
    for area, counts in evidence.items():
        print(area,counts["any_fully_closed_counter"],"/",len(counts["threshold_trials"]),
              "| closed near specified center:",counts["specified_center_closed_counter"])

if __name__ == "__main__":
    examine()

