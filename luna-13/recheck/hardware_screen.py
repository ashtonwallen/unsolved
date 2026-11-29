"""Screen LROC images for a compact bright target with a reversing narrow shadow."""

import argparse
import csv
import json
import math
from pathlib import Path
import sys

import cv2
import numpy as np
from PIL import Image, ImageDraw
from scipy.ndimage import maximum_filter

WORK = Path(__file__).resolve().parents[1]
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(WORK))

from crater_scan import align_to, display_chip, GEOD, FRAMES, load
from orbital_tiles import METERS_PER_LAT, MOON_RADIUS


TESTS = {
    "a11": {"target": (.67322,23.47315), "anchor": (.67416,23.47314),
            "reference": "M175124932RC", "widths": [.75,1.2], "heights": [.45,.7,1.0]},
    "a12": {"target": (-3.0098,-23.4249), "anchor": (-3.0128,-23.4219),
            "reference": "M175428601RC", "widths": [.75,1.2], "heights": [.45,.7,1.0]},
    "s5": {"target": (1.4551,23.1943),
           "reference": "M1422057289LC", "widths": [1.1,1.7], "heights": [1.4,2.4,3.1]},
    "luna13-core": {"target": (18.87,-62.05), "reference": "M114362299LC",
                    "widths": [.52,.75], "heights": [.45,.65,.85]},
}


def solar_angles(frame):
    y,x = np.asarray(frame.image.shape)/2
    lon,lat = frame.lon+x*frame.deg,frame.lat-y*frame.deg
    p=frame.feature["properties"]
    az,_,distance=GEOD.inv(lon,lat,p["sub_solar_longitude"],p["sub_solar_latitude"])
    return math.radians(az),math.pi/2-distance/MOON_RADIUS


def scales(frame):
    lat=frame.lat-frame.deg*frame.image.shape[0]/2
    step=frame.deg*METERS_PER_LAT
    return step*math.cos(math.radians(lat)), step


def count_support(frame,kernel):
    h,w=kernel.shape
    return cv2.erode(frame.valid.astype(np.uint8),np.ones((h,w),np.uint8)).astype(bool)


def smooth(a,sigma):
    return cv2.GaussianBlur(a,(0,0),sigma)


def normalize(frame):
    filled=np.where(frame.valid,frame.image,np.median(frame.image[frame.valid])).astype(np.float32)
    background=smooth(filled,12)
    residual=(filled-background)/np.maximum(background,1)
    local=np.maximum(.018,np.sqrt(smooth(residual*residual,10)))
    return residual/local


def kernel_for(frame,width,height=None):
    dx,dy=scales(frame)
    az,elevation=solar_angles(frame)
    native=frame.feature["properties"]["resolution"]
    if height is not None and (elevation<=0 or elevation>=math.radians(23)):
        return None
    length=0 if height is None else min(21,height/math.tan(elevation))
    extent=max(2.8,length+width+1)
    hx,hy=math.ceil(extent/dx),math.ceil(extent/dy)
    t=5
    u=(np.arange((2*hx+1)*t)/t-hx-(t-1)/(2*t))*dx
    v=-(np.arange((2*hy+1)*t)/t-hy-(t-1)/(2*t))*dy
    x,y=np.meshgrid(u,v)
    if height is None:
        r=np.hypot(x,y)
        sigma=max(.22,width/2.45)
        central=np.exp(-r*r/(2*sigma*sigma))
        surround=np.exp(-((r-1.55)/.48)**2)
    else:
        along=-x*math.sin(az)-y*math.cos(az)
        cross=x*math.cos(az)-y*math.sin(az)
        weight=np.clip((along-.25)/.50,0,1)*np.clip((length+.15-along)/.65,0,1)
        narrow=np.exp(-.5*(cross/max(.20,width/2.6))**2)
        flanks=np.exp(-.5*((np.abs(cross)-max(.9,width*1.2))/.40)**2)
        central, surround=weight*flanks,weight*narrow
    result=central/max(central.sum(),1e-8)-surround/max(surround.sum(),1e-8)
    samples=result.reshape(2*hy+1,t,2*hx+1,t).sum(axis=(1,3))
    blurred=smooth(samples.astype(np.float32),max(.30,native/(2.4*dy)))
    return blurred/max(.001,np.abs(blurred).sum()/2)


def filtered(frame,unit,kernel):
    if kernel is None:
        return None
    scores=cv2.filter2D(unit,-1,kernel)
    scores[~count_support(frame,kernel)]=np.nan
    return scores


def median_maps(items):
    if not items:
        return None
    values=np.stack(items)
    # Honor all available images; a missing swath is not low contrast.
    ordered=np.sort(values,axis=0)
    counts=np.isfinite(values).sum(axis=0)
    low=np.maximum(0,(counts-1)//2)
    high=np.maximum(0,counts//2)
    avg=(np.take_along_axis(ordered,low[None],axis=0)[0]+np.take_along_axis(ordered,high[None],axis=0)[0])/2
    avg[counts==0]=np.nan
    return avg


def score_fields(frames,width,height):
    bright, shadows = [], [[],[]]
    for frame,unit in frames:
        az,elevation=solar_angles(frame)
        if elevation>=math.radians(24):
            bright.append(filtered(frame,unit,kernel_for(frame,width)))
        if math.radians(1.3)<elevation<math.radians(23):
            s=filtered(frame,unit,kernel_for(frame,width,height))
            if s is not None:
                shadows[int(az<0)].append(s)
    point,east,west=[median_maps(a) for a in (bright,*shadows)]
    if any(a is None for a in (point,east,west)):
        raise RuntimeError("At least one required lighting class is missing")
    # A similar signature is required in both opposing lighting directions.
    # The signed minimum prevents a large response in one image from deciding the rank.
    return np.minimum(east,west),point


def rowcol(f,target):
    lat,lon=target
    return (round((f.lat-lat)/f.deg),round((lon-f.lon)/f.deg))


def pick_center(f,xy,radius):
    y,x=xy
    data=f.image[y-radius:y+radius+1,x-radius:x+radius+1]
    # A wide bright footprint anchors relative coordinates to the nearby known module.
    v=smooth(np.nan_to_num(data,nan=0),2.8)
    dy,dx=np.unravel_index(np.argmax(v),v.shape)
    return y+int(dy)-radius,x+int(dx)-radius


def hardware_score(frames,widths,heights):
    shape=frames[0][0].image.shape
    combined=np.full(shape,-np.inf,np.float32)
    bright_only=np.full(shape,-np.inf,np.float32)
    shadow_only=np.full(shape,-np.inf,np.float32)
    for width in widths:
        for height in heights:
            shadow,bright=score_fields(frames,width,height)
            joined=np.minimum(shadow,bright)
            np.fmax(joined,combined,out=combined)
            np.fmax(bright,bright_only,out=bright_only)
            np.fmax(shadow,shadow_only,out=shadow_only)
    return combined,bright_only,shadow_only


def rankings(score):
    ys,xs=np.nonzero(np.isfinite(score)&(score==maximum_filter(score,size=9)))
    order=np.argsort(score[ys,xs])[::-1]
    return [(int(ys[i]),int(xs[i]),float(score[ys[i],xs[i]])) for i in order]


def assess(name,ref,target,score,tolerance_m):
    dy,dx=scales(ref)[::-1]
    peaks=rankings(score)
    ty,tx=target
    result={"number_of_ranked_peaks":len(peaks), "within_m":tolerance_m, "nearest_top100_m":None}
    if peaks:
        distance=lambda y,x: math.hypot((y-ty)*dy,(x-tx)*dx)
        result["nearest_top100_m"]=round(min(distance(y,x) for y,x,s in peaks[:100]),3)
        for rank,(y,x,s) in enumerate(peaks,1):
            if distance(y,x)<=tolerance_m:
                result.update({"rank":rank,"score":s,"offset_m":round(distance(y,x),3),"at_pixel":[y,x]})
                break
    filename=HERE/f"{name}.csv"
    with filename.open("w",newline="") as handle:
        out=csv.writer(handle)
        out.writerow(["rank","latitude_n","longitude_e","score"])
        for rank,(y,x,s) in enumerate(peaks[:300],1):
            out.writerow([rank,ref.lat-ref.deg*y,ref.lon+ref.deg*x,s])
    return result,peaks


def montage(name,frames,rows):
    width=165
    out=Image.new("RGB",(220+width*len(frames),45+164*len(rows)),"#171b1e")
    d=ImageDraw.Draw(out)
    d.text((8,9),"Orbital hardware check",fill="white")
    for i,f in enumerate(frames):
        _,h=solar_angles(f)
        d.text((220+width*i,8),f"{f.name}\nSun {math.degrees(h):.1f}° high",fill="white")
    for j,(y,x,label) in enumerate(rows):
        top=45+j*164
        d.text((8,top+12),label,fill="white")
        for i,f in enumerate(frames):
            left=220+width*i
            out.paste(display_chip(f,x,y,radius=24),(left,top))
            d.rectangle((left+72,top+72,left+78,top+78),outline="#7be7ea")
    out.save(HERE/f"{name}-plates.png")


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("site",choices=TESTS)
    args=p.parse_args()
    name=args.site
    settings=TESTS[name]
    if name=="luna13-core":
        candidates=list(FRAMES.glob("*-62.081366-18.840320.npz"))
    else:
        candidates=[FRAMES/q for q in json.loads((HERE/f"{name}-cutouts.json").read_text())]
    frames=[load(path) for path in candidates]
    ref=next(f for f in frames if f.name==settings["reference"])
    aligned=[align_to(ref,f) for f in frames if f is not ref]
    used=[ref,*[f for f in aligned if f is not None]]
    fields=hardware_score([(f,normalize(f)) for f in used],settings["widths"],settings["heights"])
    truth=rowcol(ref,settings["target"])
    prior_truth=truth
    if "anchor" in settings:
        known=rowcol(ref,settings["anchor"])
        measured=pick_center(ref,known,58)
        truth=tuple(truth[i]+measured[i]-known[i] for i in (0,1))
    config={"site":name,"reference":ref.name,"frames":[f.name for f in used],
            "published_pixel":prior_truth,"registered_truth_pixel":truth}
    truth_labels = {
        "a11": "Apollo 11 PSEP\n(registered position)",
        "a12": "Apollo 12 ALSEP\n(registered position)",
        "s5": "Surveyor 5\n(published position)",
        "luna13-core": "NASA nominal\nsearch center",
    }
    rows=[(*truth,truth_labels[name])]
    for label,score in zip(("joint","bright","shadow"),fields):
        test,peaks=assess(f"{name}-{label}",ref,truth,score,12 if name=="s5" else 4.5)
        if name!="luna13-core":
            config[label]=test
        if label=="joint":
            rows.extend((y,x,f"Joint rank {i+1}\nScore {s:.2f}") for i,(y,x,s) in enumerate(peaks[:8]))
            if name!="luna13-core" and "at_pixel" in test:
                rows.insert(1,(*test["at_pixel"],f"Best near control\nJoint rank {test['rank']}"))
    (HERE/f"{name}-scores.json").write_text(json.dumps(config,indent=2))
    print(json.dumps(config,indent=2),flush=True)
    montage(name,used,rows)


if __name__=="__main__":
    main()
