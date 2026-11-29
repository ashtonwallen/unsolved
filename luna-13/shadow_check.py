"""Screen the strongest geometric matches for an opposing low-Sun shadow."""

from dataclasses import dataclass
from functools import lru_cache
import csv
import math

import cv2
import numpy as np

from crater_scan import FRAMES, ROOT, GEOD, MOON_RADIUS, METERS_PER_LAT, METERS_PER_LON, align_to, load
from terrain_match import terrain_interpolator


@dataclass
class ShadowTemplate:
    shadow: np.ndarray
    surroundings: np.ndarray
    half_y: int
    half_x: int


def cell_average(a, h, w, n):
    return a.reshape(h, n, w, n).mean(axis=(1, 3))


def capsule_shadow(frame, model, scale, rotation=0.0):
    p = frame.feature["properties"]
    h0, w0 = frame.image.shape
    center_lon, center_lat = frame.lon + frame.deg*w0/2, frame.lat - frame.deg*h0/2
    azimuth, _, distance = GEOD.inv(center_lon,center_lat,p["sub_solar_longitude"],p["sub_solar_latitude"])
    elevation = math.pi/2 - distance/MOON_RADIUS
    if elevation <= 0:
        return None
    azi = math.radians(azimuth)
    dx, dy = frame.deg*METERS_PER_LON, frame.deg*METERS_PER_LAT
    radius, n = 11.0, 8
    hx, hy = math.ceil(radius/dx), math.ceil(radius/dy)
    w, h = 2*hx+1, 2*hy+1
    e = (np.arange(w*n) / n - hx - (n-1)/(2*n))*dx
    north = -(np.arange(h*n) / n - hy - (n-1)/(2*n))*dy
    x, y = np.meshgrid(e, north)
    direction = np.array([math.sin(azi),math.cos(azi)])
    center_floor = float(model(0,0))*scale

    def surface(east, north):
        cs, sn = math.cos(rotation),math.sin(rotation)
        height = model((east*cs + north*sn)/scale, (-east*sn + north*cs)/scale)
        # The sphere's shadow extends beyond the measured terrain at grazing incidence.
        return np.where(np.isfinite(height), height*scale, float(model(5.3,0))*scale)

    ground = surface(x, y)
    body_radius = .29
    body_center = center_floor + .33
    ray_east, ray_north = direction*math.cos(elevation)
    ray_z = math.sin(elevation)
    start_z = ground-body_center
    b = x*ray_east + y*ray_north + start_z*ray_z
    c = x*x+y*y+start_z*start_z-body_radius*body_radius
    intersects = (b < 0) & (b*b >= c)
    footprint = np.hypot(x,y) < .42
    test = np.where(intersects & ~footprint)
    terrain_visible = np.ones(len(test[0]),dtype=bool)
    # Only count pixels that the terrain model predicts would otherwise be sunlit.
    for t in np.arange(.25, min(15, .9/math.tan(elevation)), .24):
        re = x[test]+t*direction[0]
        rn = y[test]+t*direction[1]
        slope_ray = ground[test]+t*math.tan(elevation)
        terrain_visible &= surface(re,rn) < slope_ray + .025
    structure = np.zeros_like(x)
    structure[test] = terrain_visible
    shadow = cell_average(structure, h,w,n)
    if shadow.sum() < .2:
        return None
    shadow = cv2.GaussianBlur(shadow, (0,0), max(.35, p["resolution"]/dy/2))
    if shadow.sum() < .2:
        return None
    distance = np.hypot(x,y)
    annulus = cell_average((distance > 2.3) & (distance < 9),h,w,n) >= .5
    annulus &= shadow < shadow.max()*.04
    return ShadowTemplate(shadow/shadow.sum(),annulus,hy,hx)


def contrast(frame, template, x, y):
    if template is None:
        return None
    hy,hx = template.half_y,template.half_x
    if y < hy or x < hx or y+hy >= frame.image.shape[0] or x+hx >= frame.image.shape[1]:
        return None
    crop = frame.image[y-hy:y+hy+1,x-hx:x+hx+1]
    if crop.shape != template.shadow.shape or not np.isfinite(crop).all():
        return None
    ground = crop[template.surroundings]
    level = np.median(ground)
    noise = np.median(np.abs(ground-level))*1.4826
    am = np.sum(crop*template.shadow)
    return float((level-am)/max(noise,level*.025)),float(am/level)


def main():
    names = ["M114362299LC","M1424973003LC","M1262888907LC"]
    frames = [load(next(FRAMES.glob(f"{n}*62.081366-18.840320.npz"))) for n in names]
    first = frames[0]
    frames = [align_to(first,frame) for frame in frames[1:]]
    surface = terrain_interpolator()

    @lru_cache(None)
    def templates(scale, angle):
        return [capsule_shadow(f,surface,scale,angle) for f in frames]

    def register(x,y,scale,angle):
        options = []
        for dx in (-1,0,1):
            for dy in (-1,0,1):
                values = [contrast(f,k,x+dx,y+dy) for f,k in zip(frames,templates(scale,angle))]
                if all(v is not None for v in values):
                    options.append((min(v[0] for v in values), dx,dy,values))
        return max(options) if options else None

    path = ROOT/"results"/"model-shallow-ranked.csv"
    results = []
    with path.open(newline="") as handle:
        sites = list(csv.DictReader(handle))
    for row in sites:
        lat,lon,scale = (float(row[k]) for k in ("latitude_n","longitude_e","scale"))
        x,y = round((lon-first.lon)/first.deg),round((first.lat-lat)/first.deg)
        hit = register(x,y,scale,0)
        control = register(x,y,scale,math.pi)
        if hit is not None:
            z,dx,dy,obs = hit
            results.append((z,lat,lon,int(row["rank"]),dx,dy,obs,control[0] if control else None))
    results.sort(reverse=True)
    with (ROOT/"results"/"shadow-screened.csv").open("w",newline="") as handle:
        out=csv.writer(handle)
        out.writerow(["latitude_n","longitude_e","terrain_rank","weaker_shadow_z",
                      "east_sun_z","west_sun_z","east_shadow_flux_ratio","west_shadow_flux_ratio",
                      "xy_adjustment_px","rotated_terrain_shadow_z"])
        for z,lat,lon,r,dx,dy,obs,control in results:
            out.writerow([lat,lon,r,z,obs[0][0],obs[1][0],obs[0][1],obs[1][1],f"{dx}/{dy}",control])
    print(f"Paired shadow measurements at {len(results)}/{len(sites)} shallow terrain flags",flush=True)
    for r in results[:12]:
        print(r,flush=True)


if __name__ == "__main__":
    main()
