"""Compare the independent IKI Luna 13 terrain reconstruction to registered LROC imagery."""

import argparse
import csv
from dataclasses import dataclass
import json
import math

import cv2
import numpy as np
from scipy.interpolate import LinearNDInterpolator
from scipy.ndimage import maximum_filter
from PIL import Image, ImageDraw

from crater_scan import (
    ROOT, FRAMES, METERS_PER_LAT, METERS_PER_LON, align_to, display_chip, load, sun_azimuth,
)


@dataclass
class Site:
    x: int
    y: int
    scale: float
    score: float


def terrain_interpolator():
    archive = ROOT / "archives"
    scene = json.loads((archive / "iki-main.json").read_text(encoding="utf8"))
    binary = (archive / "iki-main.bin").read_bytes()
    start = scene["binaries"][0]["float"]
    end = scene["binaries"][0]["short"]
    values = np.frombuffer(binary[start:end], dtype="<f4")
    terrain = next(obj for obj in scene["objects"] if obj["name"] == "Moon")
    lander = next(obj for obj in scene["objects"] if obj["name"] == "Luna-13")
    mesh = next(mesh for mesh in scene["meshes"] if mesh["uuid"] == terrain["data"]["uuid"])
    offset, count = mesh["submeshes"][0]["position"]
    points = values[offset:offset+count].reshape(-1, 3).astype(np.float64)
    points = (points + np.array(terrain["location"]) - np.array(lander["location"])) / 10
    return LinearNDInterpolator(points[:, :2], points[:, 2], fill_value=np.nan)


def projection(frame, surface, scale, angle, samples=4):
    east_res = frame.deg * METERS_PER_LON
    north_res = frame.deg * METERS_PER_LAT
    extent = 6.3
    radius_x = math.ceil(extent * scale / east_res)
    radius_y = math.ceil(extent * scale / north_res)
    e = np.arange(-radius_x*samples, (radius_x+1)*samples) * east_res/samples
    n = -np.arange(-radius_y*samples, (radius_y+1)*samples) * north_res/samples
    e -= (samples-1)*east_res/(2*samples)
    n += (samples-1)*north_res/(2*samples)
    x, y = np.meshgrid(e/scale, n/scale)
    r = np.hypot(x,y)
    z = surface(np.cos(angle)*x + np.sin(angle)*y, -np.sin(angle)*x + np.cos(angle)*y)
    if not np.isfinite(z).all():
        cap = np.nanmedian(z[r > 5.8])
        z = np.where(np.isfinite(z), z, cap)
    grad_rows, grad_cols = np.gradient(z*scale, north_res/samples, east_res/samples)
    azi = sun_azimuth(frame)
    lighting = -grad_cols*np.sin(azi) + grad_rows*np.cos(azi)
    weight = np.clip((extent + .1 - r) / 1.25, 0, 1)
    luminance = (lighting - np.average(lighting, weights=weight)) * weight
    out = luminance.reshape(2*radius_y+1, samples, 2*radius_x+1, samples).mean(axis=(1,3))
    # Native NAC pixel footprints blur the modeled relief before QuickMap samples it.
    native = frame.feature["properties"]["resolution"]
    return cv2.GaussianBlur(out.astype(np.float32), (0,0),
                            max(.35, native / north_res / 2.1))


def score_map(frame, kernel, shallow=False):
    filled = np.where(frame.valid, frame.image, np.median(frame.image[frame.valid]))
    background = cv2.GaussianBlur(filled, (0,0), 13)
    residual = filled - background
    h, w = kernel.shape
    valid = cv2.erode(frame.valid.astype(np.uint8), np.ones((h,w),np.uint8)).astype(bool)
    raw = cv2.matchTemplate(residual, kernel, cv2.TM_CCOEFF_NORMED)
    score = np.pad(raw, ((h//2,h//2),(w//2,w//2)))
    score[~valid] = 0
    if shallow:
        incidence = math.radians(frame.feature["properties"]["incidence_angle"])
        response_per_slope = math.tan(incidence) / (1 + math.cos(incidence))
        gain = cv2.filter2D(residual, -1, kernel) / (
            np.maximum(background, 1) * np.sum(kernel**2) * response_per_slope
        )
        # Keep a wide allowance for different albedo, model relief, and camera response.
        score *= np.clip((gain - .25) / .45, 0, 1) * np.clip((3.1 - gain) / 1.45, 0, 1)
    return score


def search(ref, repeat, surface, threshold, angle, shallow=False):
    best = np.zeros(ref.image.shape, np.float32)
    winner = np.zeros(ref.image.shape, np.uint8)
    scales = [.82,.90,1,1.11,1.22]
    tolerance = np.ones((5,5), np.uint8)
    for index, scale in enumerate(scales):
        k1, k2 = (projection(frame, surface, scale, angle) for frame in (ref, repeat))
        a, b = score_map(ref, k1, shallow), score_map(repeat, k2, shallow)
        score = np.sqrt(np.maximum(0,a) * cv2.dilate(np.maximum(0,b),tolerance))
        improved = score > best
        best[improved], winner[improved] = score[improved], index
    peaks = (best >= threshold) & (best == maximum_filter(best, size=19))
    ys,xs = np.where(peaks)
    order = np.argsort(best[ys,xs])[::-1]
    return [Site(int(xs[i]),int(ys[i]),scales[winner[ys[i],xs[i]]],float(best[ys[i],xs[i]]))
            for i in order]


def illustrated_sites(path, label, frames, surface, sites):
    step_x, step_y, label_width = 146, 163, 214
    ncols = len(frames) + 2
    panel = Image.new("RGB",(label_width + step_x*ncols, 62 + len(sites)*step_y),"#191d20")
    draw = ImageDraw.Draw(panel)
    draw.text((8,7),label,fill="white")
    for index, frame in enumerate(frames):
        pp = frame.feature["properties"]
        elevation = 90 - pp["incidence_angle"]
        azimuth = math.degrees(sun_azimuth(frame)) % 360
        left = label_width + step_x*index
        draw.text((left,7),f"{frame.name}\nSun {elevation:.1f}° high\nAzimuth {azimuth:.0f}°",fill="white")
    draw.text((label_width+step_x*len(frames),7),"Terrain model\nfirst light",fill="white")
    draw.text((label_width+step_x*(len(frames)+1),7),"Terrain model\nsecond light",fill="white")
    for i,site in enumerate(sites):
        a,x,y = frames[0],site.x,site.y
        lat,lon = a.lat-a.deg*y, a.lon+a.deg*x
        top = 60 + i*step_y
        draw.text((8,top+12),f"{i+1:02d}.   {lat:.6f} N\n        {-lon:.6f} W\n\nMatch score {site.score:.3f}\nModel scale {site.scale:.2f}×",fill="white")
        for index,frame in enumerate(frames):
            left = label_width + step_x*index
            chip=display_chip(frame,x,y, radius=11).resize((136,136),Image.Resampling.NEAREST)
            panel.paste(chip,(left,top))
            draw.rectangle((left+65,top+65,left+70,top+70),outline="#6ed9e3")
        for index, frame in enumerate(frames[:2]):
            values = projection(frame,surface,site.scale,0)
            k = np.zeros((23,23),dtype=np.float32)
            cy,cx=np.array(k.shape)//2
            h,w=np.array(values.shape)//2
            if values.shape[0]<=k.shape[0] and values.shape[1]<=k.shape[1]:
                k[cy-h:cy+h+1,cx-w:cx+w+1] = values
            scaled = np.clip(128 + 118*k/max(np.abs(k).max(),1e-8),0,255).astype(np.uint8)
            left = label_width+step_x*(len(frames)+index)
            panel.paste(Image.fromarray(scaled).resize((136,136),Image.Resampling.NEAREST),(left,top))
            draw.rectangle((left+65,top+65,left+70,top+70),outline="#6ed9e3")
    panel.save(path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("reference")
    parser.add_argument("repeat")
    parser.add_argument("other", nargs="*")
    parser.add_argument("--suffix", default="62.081366-18.840320")
    parser.add_argument("--label", default="model-core")
    parser.add_argument("--threshold", type=float, default=.47)
    parser.add_argument("--controls", action="store_true")
    parser.add_argument("--shallow-filter", action="store_true")
    args = parser.parse_args()
    frames = [load(next(FRAMES.glob(f"{name}*{args.suffix}.npz")))
              for name in (args.reference,args.repeat,*args.other)]
    ref = frames[0]
    aligned = [align_to(ref,item) for item in frames[1:]]
    if aligned[0] is None:
        raise RuntimeError("Failed to register second frame")
    surface = terrain_interpolator()
    work = ROOT / "results"
    work.mkdir(exist_ok=True)
    result = search(ref,aligned[0],surface,args.threshold,0,args.shallow_filter)
    stats = {"threshold":args.threshold,"flags":len(result),
             "top_scores":[s.score for s in result[:10]]}
    if args.controls:
        stats["rotated_controls"] = {}
        for degree in (90,180,270):
            control = search(ref,aligned[0],surface,args.threshold,math.radians(degree),args.shallow_filter)
            stats["rotated_controls"][degree] = {
                "count":len(control), "top_scores":[s.score for s in control[:10]],
            }
    print(json.dumps(stats),flush=True)
    (work/f"{args.label}-summary.json").write_text(json.dumps(stats, indent=2))
    with (work/f"{args.label}-ranked.csv").open("w",newline="") as handle:
        out=csv.writer(handle)
        out.writerow(["rank","latitude_n","longitude_e","correlation","scale"])
        for i,s in enumerate(result,1):
            out.writerow([i,ref.lat-ref.deg*s.y,ref.lon+ref.deg*s.x,s.score,s.scale])
    illustrated_sites(work/f"{args.label}-montage.png", "Luna 13 terrain match",
                      [ref,*[f for f in aligned if f is not None]], surface, result[:24])


if __name__ == "__main__":
    main()
