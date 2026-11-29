"""Run the two-illumination terrain comparison over the wider Luna 13 search box."""

import argparse
import csv
import gc
import json
from pathlib import Path

import numpy as np

from crater_scan import align_to, load, Frame
from orbital_tiles import ROOT, FRAMES, METERS_PER_LAT, METERS_PER_LON
from terrain_match import search, terrain_interpolator


def clip(frame, bounds):
    x0, y0, x1, y1 = bounds
    return Frame(frame.image[y0:y1, x0:x1].copy(), frame.valid[y0:y1, x0:x1].copy(),
                 frame.feature, frame.lon + x0*frame.deg, frame.lat - y0*frame.deg, frame.deg)


def bounding_overlap(mask, padding=135):
    ys, xs = np.nonzero(mask)
    if len(ys) < 20000:
        return None
    h, w = mask.shape
    return (max(0,int(xs.min())-padding), max(0,int(ys.min())-padding),
            min(w,int(xs.max())+padding+1), min(h,int(ys.max())+padding+1))


def run():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--suffix", default="62.137127-18.787555")
    parser.add_argument("--label", default="regional")
    args = parser.parse_args()
    suffix = args.suffix
    easts = ["M1494083888LC","M129696681RC","M114362299RC","M114362299LC"]
    wests = ["M1471857800RC","M1471857800LC"]
    surface = terrain_interpolator()
    output = ROOT/"results"
    output.mkdir(exist_ok=True)
    count, retained, diagnostics = 0, [], []
    threshold = .48
    west_frames = [load(next(FRAMES.glob(f"{item}*{suffix}.npz"))) for item in wests]
    union = np.zeros(west_frames[0].image.shape,dtype=bool)
    for name in easts:
        east = load(next(FRAMES.glob(f"{name}*{suffix}.npz")))
        for other in west_frames:
            bounds = bounding_overlap(east.valid & other.valid)
            if bounds is None:
                continue
            first, second = clip(east,bounds), clip(other,bounds)
            print("PAIR", first.name, second.name, first.image.shape, flush=True)
            second = align_to(first, second)
            if second is None:
                diagnostics.append({"pair":[first.name,other.name],"registered":False})
                continue
            x0,y0,x1,y1 = bounds
            overlap = first.valid & second.valid
            union[y0:y1,x0:x1] |= overlap
            measure = first.deg**2*METERS_PER_LAT*METERS_PER_LON/1e6
            sites = search(first,second,surface,threshold,0,True)
            candidates = [(s.score, s.scale, first.lat-first.deg*s.y, first.lon+first.deg*s.x,
                           first.name, second.name)
                          for s in sites]
            count += len(sites)
            retained.extend(candidates)
            diagnostics.append({"pair":[first.name,second.name],"paired_km2":float(overlap.sum()*measure),
                                "detections":len(sites),"max_score":sites[0].score if sites else None})
            print(diagnostics[-1], flush=True)
            del first,second,overlap,sites,candidates
            gc.collect()
    retained.sort(reverse=True)
    with (output/f"{args.label}-ranked.csv").open("w",newline="") as handle:
        out=csv.writer(handle)
        out.writerow(["rank","correlation","scale","latitude_n","longitude_e","east_frame","west_frame"])
        for rank,row in enumerate(retained,1):
            out.writerow([rank,*row])
    f=west_frames[0]
    summary={"comparison_area_km2":float(union.sum()*f.deg**2*METERS_PER_LAT*METERS_PER_LON/1e6),
             "detections_before_geographic_deduplication":count,
             "threshold":threshold,"comparisons":diagnostics}
    print(json.dumps(summary),flush=True)
    (output/f"{args.label}-summary.json").write_text(json.dumps(summary,indent=2))
    np.savez(output/f"{args.label}-coverage.npz", paired=union, lon=f.lon, lat=f.lat, deg=f.deg)


if __name__ == "__main__":
    run()
