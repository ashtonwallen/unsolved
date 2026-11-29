"""Test the separately documented north-northwest crater around regional flags."""

import argparse
import csv
import gc
from collections import defaultdict
import json
import math

import cv2
import numpy as np
from PIL import Image, ImageDraw

from crater_scan import ROOT, FRAMES, METERS_PER_LAT, METERS_PER_LON, align_to, load, response
from regional_scan import bounding_overlap, clip


def local_masks(f):
    dx, dy = f.deg*METERS_PER_LON, f.deg*METERS_PER_LAT
    rx,ry = math.ceil(58/dx), math.ceil(58/dy)
    x,y = np.meshgrid(np.arange(-rx,rx+1)*dx, -np.arange(-ry,ry+1)*dy)
    dist = np.hypot(x,y)
    direction = np.degrees(np.arctan2(x,y))
    radial = (dist >= 13) & (dist <= 57)
    angles = (330,60,150,240)
    masks = [radial & (np.abs((direction-b+180)%360-180) <= 22.5) for b in angles]
    return masks, direction, dist, rx, ry


def find_context(group, first, other):
    valid_overlap = first.valid & other.valid
    bounds = bounding_overlap(valid_overlap)
    del valid_overlap
    if bounds is None:
        return []
    east, west = clip(first,bounds),clip(other,bounds)
    west = align_to(east,west)
    if west is None:
        return []
    scores = np.zeros(east.image.shape,np.float32)
    best_diameter = np.zeros(east.image.shape,np.uint8)
    for d in (12,16,22,31,42):
        a, aamp, av = response(east,d)
        b, bamp, bv = response(west,d)
        b = cv2.dilate(np.maximum(0,b)*(bamp>.004), np.ones((7,7),np.uint8))
        strength = np.sqrt(np.maximum(0,a)*b)
        strength[~(av&bv)|(aamp<.004)] = 0
        mask = strength > scores
        scores[mask],best_diameter[mask] = strength[mask],d
    masks, direction, dist, rx, ry = local_masks(east)
    indexed = []
    for item in group:
        lat,lon = float(item["latitude_n"]),float(item["longitude_e"])
        x,y = round((lon-east.lon)/east.deg),round((east.lat-lat)/east.deg)
        if x < rx or y < ry or y+ry >= scores.shape[0] or x+rx >= scores.shape[1]:
            continue
        n = np.s_[y-ry:y+ry+1,x-rx:x+rx+1]
        if (east.valid[n]&west.valid[n]).mean() < .96:
            continue
        data = scores[n]
        sector_scores = [float(data[m].max()) for m in masks]
        best = np.unravel_index(np.argmax(np.where(masks[0],data,-1)),data.shape)
        iy,ix = y-ry+best[0], x-rx+best[1]
        indexed.append({**item, "nnw_score":sector_scores[0], "control_ene":sector_scores[1],
                        "control_sse":sector_scores[2], "control_wsw":sector_scores[3],
                        "nnw_diameter_m":int(best_diameter[iy,ix]),"nnw_distance_m":float(dist[best]),
                        "nnw_bearing":float(direction[best]%360),
                        "nnw_latitude_n":east.lat-iy*east.deg,"nnw_longitude_e":east.lon+ix*east.deg})
    return indexed


def image_patch(frame,x,y,r):
    if y < r or x < r or y+r >= frame.image.shape[0] or x+r >= frame.image.shape[1]:
        return None
    crop = frame.image[y-r:y+r+1,x-r:x+r+1]
    if crop.shape != (2*r+1,2*r+1) or not np.isfinite(crop).all():
        return None
    lo,hi=np.percentile(crop,[2,98])
    normalized=np.clip((crop-lo)*255/max(1,hi-lo),0,255).astype(np.uint8)
    return Image.fromarray(normalized).resize((208,208),Image.Resampling.NEAREST).convert("RGB")


def evidence_montage(items, suffix, out):
    rows = []
    cache = {}
    for item in items:
        name = item["east_frame"], item["west_frame"]
        if name not in cache:
            source = [load(next(FRAMES.glob(f"{n}*{suffix}.npz"))) for n in name]
            bounds = bounding_overlap(source[0].valid&source[1].valid)
            a,b = (clip(f,bounds) for f in source)
            b = align_to(a,b)
            cache[name] = (a,b)
            del source
        left,right = cache[name]
        if right is None:
            continue
        lat,lon = float(item["latitude_n"]),float(item["longitude_e"])
        x,y = round((lon-left.lon)/left.deg),round((left.lat-lat)/left.deg)
        xn = round((item["nnw_longitude_e"]-left.lon)/left.deg)
        yn = round((left.lat-item["nnw_latitude_n"])/left.deg)
        if x < 95 or y < 95:
            continue
        patches = [image_patch(f,x,y,95) for f in (left,right)]
        if any(p is None for p in patches):
            continue
        rows.append((item,patches,((xn-x)*208/191,(yn-y)*208/191)))
        if len(rows) == 12:
            break
    if not rows:
        return
    sheet=Image.new("RGB",(690,236*len(rows)+52),"#191d20")
    draw=ImageDraw.Draw(sheet)
    draw.text((10,10),"Luna 13 | Terrain and nearby crater checks",fill="white")
    draw.text((10,28),"Cyan marks the site hypothesis. Amber marks its possible northwestern crater.",fill="#d0d6d9")
    for j,(item,patches,(dx,dy)) in enumerate(rows,1):
        y0=48+(j-1)*236
        lat,lon = float(item["latitude_n"]),float(item["longitude_e"])
        draw.text((10,y0+28),f"{j:02d}   {lat:.5f} N, {-lon:.5f} W\n"
            f"Terrain score {float(item['correlation']):.3f}\n"
            f"Northwestern score {item['nnw_score']:.3f}\n"
            f"Distance {item['nnw_distance_m']:.0f} m\n"
            f"Estimated diameter {item['nnw_diameter_m']} m",fill="white")
        for col,patch in enumerate(patches):
            x0=245+215*col
            sheet.paste(patch,(x0,y0+14))
            draw.text((x0,y0),item[("east_frame","west_frame")[col]],fill="#d0d6d9")
            for i,(x,y) in enumerate(((x0+104,y0+118),(x0+104+dx,y0+118+dy))):
                draw.ellipse((x-5,y-5,x+5,y+5),outline=("#7de9e6","#f2b552")[i],width=2)
    sheet.save(out)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--label",default="regional")
    parser.add_argument("--suffix",default="62.137127-18.787555")
    args=parser.parse_args()
    result_dir=ROOT/"results"
    groups=defaultdict(list)
    with (result_dir/f"{args.label}-ranked.csv").open(newline="") as f:
        for item in csv.DictReader(f):
            groups[(item["east_frame"],item["west_frame"])].append(item)
    results=[]
    for (east,west),group in groups.items():
        a,b = [load(next(FRAMES.glob(f"{n}*{args.suffix}.npz"))) for n in (east,west)]
        print("context",east,west,len(group),flush=True)
        results.extend(find_context(group,a,b))
        del a,b
        gc.collect()
    if not results:
        raise RuntimeError("No context comparisons completed")
    results.sort(key=lambda row:float(row["correlation"])*row["nnw_score"],reverse=True)
    with (result_dir/f"{args.label}-context.csv").open("w",newline="") as f:
        out=csv.DictWriter(f,fieldnames=list(results[0].keys()))
        out.writeheader()
        out.writerows(results)
    cols=("nnw_score","control_ene","control_sse","control_wsw")
    stats={"complete_neighborhoods":len(results),"sector_score_cutoff":.68,
           "above_cutoff":{c:sum(row[c]>=.68 for row in results) for c in cols}}
    (result_dir/f"{args.label}-context-summary.json").write_text(json.dumps(stats,indent=2))
    print(json.dumps(stats),flush=True)
    evidence_montage(results[:60],args.suffix,result_dir/f"{args.label}-context-montage.png")


if __name__ == "__main__":
    main()
