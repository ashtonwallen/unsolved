"""Check regional geometric flags in independent grazing-illumination observations."""

import argparse
from collections import defaultdict
import csv
from functools import lru_cache
import gc
import json
import math

import numpy as np
from PIL import Image, ImageDraw

from context_check import image_patch
from crater_scan import FRAMES, ROOT, align_to, load
from regional_scan import bounding_overlap, clip
from shadow_check import capsule_shadow, contrast
from terrain_match import terrain_interpolator


def get_frame(name,suffix):
    return load(next(FRAMES.glob(f"{name}*{suffix}.npz")))


def coordinates(f,row,latitude="latitude_n",longitude="longitude_e"):
    return (round((float(row[longitude])-f.lon)/f.deg),
            round((f.lat-float(row[latitude]))/f.deg))


def pair_measurement(groups, row, models, scale):
    hits=[]
    for dx in (-1,0,1):
        for dy in (-1,0,1):
            scores={}
            for direction,images in groups.items():
                per_side=[]
                for f in images:
                    x,y=coordinates(f,row)
                    observed=contrast(f,models(f.name,scale),x+dx,y+dy)
                    if observed is not None:
                        per_side.append((observed,f.name))
                if per_side:
                    scores[direction]=max(per_side)
            if len(scores)==2:
                east,west = (scores[side] for side in ("east","west"))
                hits.append((min(east[0][0],west[0][0]),dx,dy,east,west))
    return max(hits) if hits else None


def atlas(rows,label,path):
    if not rows:
        return
    output=Image.new("RGB",(1080,178*len(rows)+60),"#191d20")
    draw=ImageDraw.Draw(output)
    draw.text((10,12),f"Luna 13 | Opposing shadow review | {label}",fill="white")
    draw.text((10,33),"Cyan marks the modeled capsule position. Each row shows separate orbital frames.",fill="#d0d6d9")
    for index,record in enumerate(rows,1):
        y0=56+(index-1)*178
        row,measure,parts=record
        lat,lon=float(row["latitude_n"]),float(row["longitude_e"])
        text=f"{index:02d}   {lat:.5f} N, {-lon:.5f} W\n"
        text+=f"Terrain rank {row['rank']}\nNorthwestern score {float(row['nnw_score']):.2f}\n"
        text+=f"Weaker shadow score {measure:.2f}"
        draw.text((10,y0+14),text,fill="white")
        for j,(name,patch) in enumerate(parts):
            if patch is None:
                continue
            x0=254+j*202
            draw.text((x0,y0),name,fill="#d0d6d9")
            patch=patch.resize((156,156),Image.Resampling.NEAREST)
            output.paste(patch,(x0,y0+16))
            draw.rectangle((x0+75,y0+91,x0+81,y0+97),outline="#7de9e6")
    output.save(path)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--label",default="regional")
    parser.add_argument("--suffix",default="62.137127-18.787555")
    args=parser.parse_args()
    out=ROOT/"results"
    sources={"east":["M1424973003LC","M1424973003RC"],
             "west":["M1262888907LC","M1352206777RC"]}
    all_names=sum(sources.values(),[])
    frame_cache={name:get_frame(name,args.suffix) for name in all_names}
    by_reference=defaultdict(list)
    with (out/f"{args.label}-context.csv").open(newline="") as handle:
        for row in csv.DictReader(handle):
            by_reference[row["east_frame"]].append(row)
    surface=terrain_interpolator()
    results,montage_items=[],[]
    alignment_audit=[]
    for name,rows in by_reference.items():
        base=get_frame(name,args.suffix)
        aligned=defaultdict(list)
        by_name={}
        for direction,keys in sources.items():
            for key in keys:
                raw=frame_cache[key]
                bounds=bounding_overlap(base.valid & raw.valid)
                if bounds is None:
                    continue
                fixed,moving=clip(base,bounds),clip(raw,bounds)
                moving=align_to(fixed,moving)
                alignment_audit.append({"reference":name,"grazing":key,"registered":moving is not None})
                if moving is not None:
                    aligned[direction].append(moving)
                    by_name[moving.name]=moving
        @lru_cache(None)
        def models(key,scale):
            return capsule_shadow(by_name[key],surface,scale)
        local=[]
        for row in rows:
            obs=pair_measurement(aligned,row,models,float(row["scale"]))
            if not obs:
                continue
            weak,dx,dy,e,w=obs
            results.append({**row, "weak_shadow_z":weak, "east_shadow_z":e[0][0],
                            "west_shadow_z":w[0][0],"east_grazing_frame":e[1],
                            "west_grazing_frame":w[1],"east_shadow_flux_ratio":e[0][1],
                            "west_shadow_flux_ratio":w[0][1]})
            if float(row["nnw_score"]) >= .68:
                local.append((weak,row,dx,dy,e[1],w[1]))
        local.sort(key=lambda item:item[0],reverse=True)
        for strength,row,dx,dy,e,w in local[:12]:
            patches=[]
            for f in (base,by_name[e],by_name[w]):
                x,y=coordinates(f,row)
                patches.append((f.name,image_patch(f,x+dx,y+dy,18)))
            montage_items.append((row,strength,patches))
        print(name, len(rows), f"{len(results)} measured so far",flush=True)
        models.cache_clear()
        del base,aligned,by_name
        gc.collect()
    if results:
        results.sort(key=lambda row:row["weak_shadow_z"],reverse=True)
        with (out/f"{args.label}-shadow.csv").open("w",newline="") as handle:
            writer=csv.DictWriter(handle,fieldnames=list(results[0].keys()))
            writer.writeheader()
            writer.writerows(results)
    if montage_items:
        montage_items.sort(key=lambda item:item[1],reverse=True)
        atlas(montage_items[:10],args.label,out/f"{args.label}-shadow-montage.png")
    stats={"paired_shadow_measurements":len(results),
           "maximum_weaker_shadow_z":max((row["weak_shadow_z"] for row in results),default=None),
           "over_2_z":sum(row["weak_shadow_z"]>=2 for row in results),
           "over_2_z_and_nnw_over_point68":sum(row["weak_shadow_z"]>=2 and float(row["nnw_score"])>=.68
                                              for row in results),
           "alignments":alignment_audit}
    print(json.dumps(stats),flush=True)
    (out/f"{args.label}-shadow-summary.json").write_text(json.dumps(stats,indent=2))


if __name__ == "__main__":
    main()
