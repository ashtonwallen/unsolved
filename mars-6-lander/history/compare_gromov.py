"""Register repeated HiRISE cutouts of the published Mars 6 lead."""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import json
import math

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont
import rasterio
from rasterio.enums import Resampling
from rasterio.windows import Window

history = Path(__file__).resolve().parent
registration = json.loads((history / "gromov_registration.json").read_text())
source_pixel = np.array(registration["qlook_pixel_xy"])
source_template = np.array(registration["matrix_template_from_iki"])
template_offset = np.array(registration["qlook_template_origin_xy"])
source_features = np.array(((361., 253.), (423., 266.), (463., 289.)))
feature_pixels = source_features @ source_template[:, :2].T + source_template[:, 2] + template_offset
latitude = -(source_pixel[1] + 5607307.5) / 236934.25865572
longitude = 180 + (source_pixel[0] + 35723943.5) / (236934.25865572 * math.cos(math.radians(20)))
mars_radius_m = 3396190
half_window = 520
size = half_window * 2
projected_center = np.radians((longitude - 360, latitude)) * mars_radius_m
anchors = [(220,220),(520,220),(820,220),(220,520),(820,520),(220,820),(520,820),(820,820),(365,365),(675,365),(365,675),(675,675)]
observations = ["PSP_003894_1560", "ESP_037703_1560", "ESP_053329_1560", "ESP_056982_1560"]
calendar = ["26 May 2007", "12 Aug 2014", "11 Dec 2017", "22 Sep 2018"]
color_observations = observations[1:]
east_sample_scale = math.cos(math.radians(20.0))

def asset_url(observation, kind):
    product = f"{observation}_{kind}"
    return f"https://astrogeo-ard.s3-us-west-2.amazonaws.com/mars/mro/hirise/uncontrolled/{product}/{product}.tif"

def read_cutout(observation, kind):
    url = asset_url(observation, kind)
    with rasterio.open(url) as raster:
        col, row = (~raster.transform) * tuple(projected_center)
        native = raster.res[0]
        radius = half_window * .25 / native
        window = Window(col - radius, row - radius, 2 * radius, 2 * radius)
        data = raster.read(window=window, out_shape=(raster.count, size, size), resampling=Resampling.bilinear)
    return data, native, url, [float(col), float(row)]

def highpass(data):
    a = data.astype(np.float32)
    return a - cv2.GaussianBlur(a, (0, 0), 5)

def image_stretch(data, p=2.0):
    lo, hi = np.percentile(data, [p, 100-p])
    span = max(hi-lo,1)
    return np.clip(255*(data.astype(np.float32)-lo)/span, 0, 255).astype(np.uint8)

def fit_transform(reference, other):
    ref = highpass(reference)
    mov = highpass(other)
    sources, destinations, scores = [], [], []
    coarse_size = size // 4
    small_a = cv2.resize(reference.astype(np.float32),(coarse_size,coarse_size),interpolation=cv2.INTER_AREA)
    small_b = cv2.resize(other.astype(np.float32),(coarse_size,coarse_size),interpolation=cv2.INTER_AREA)
    center = coarse_size // 2
    radius = 49
    small_patch = highpass(small_a)[center-radius:center+radius,center-radius:center+radius]
    _, rough_score, _, pt = cv2.minMaxLoc(cv2.matchTemplate(highpass(small_b),small_patch,cv2.TM_CCOEFF_NORMED))
    dx, dy = 4*(np.array(pt) + radius - center)
    h = 64
    r = 130
    for x,y in anchors:
        xx,yy = x+dx,y+dy
        if not (r <= xx <= size-r and r <= yy <= size-r):
            continue
        a = ref[y-h:y+h, x-h:x+h]
        b = mov[yy-r:yy+r, xx-r:xx+r]
        response = cv2.matchTemplate(b, a, cv2.TM_CCOEFF_NORMED)
        _, ncc, _, (px,py) = cv2.minMaxLoc(response)
        scores.append(float(ncc))
        if ncc >= .27:
            sources.append((x, y))
            destinations.append((xx-r+px+h, yy-r+py+h))
    if len(sources) < 3:
        return None, {"score_each": scores, "rough_score": float(rough_score), "rough_shift": [int(dx),int(dy)]}
    a, b = np.float32(sources), np.float32(destinations)
    matrix, mask = cv2.estimateAffinePartial2D(a, b, ransacReprojThreshold=2.5)
    inliers = mask.ravel().astype(bool)
    if inliers.sum() < 3:
        return None, {"score_each": scores, "rough_score": float(rough_score), "rough_shift": [int(dx),int(dy)]}
    residuals = np.linalg.norm(a @ matrix[:,:2].T + matrix[:,2] - b, axis=1)
    stats = {
      "n_inliers": int(inliers.sum()), "n_above_threshold": len(a),
      "score_each": scores, "rough_score": float(rough_score), "rough_shift": [int(dx),int(dy)],
      "inlier_rms_pixels": float(np.sqrt(np.mean(residuals[inliers]**2))),
      "source_to_repeat_matrix": matrix.tolist(),
      "central_shift_pixels": (matrix[:,:2] @ np.array([half_window,half_window]) + matrix[:,2] - half_window).tolist(),
    }
    return matrix, stats

def align(data, matrix):
    if matrix is None:
        return data
    return np.stack([cv2.warpAffine(band, matrix, (size,size), flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP) for band in data])

def make_panel(path, panels, labels, features):
    extent = 88
    zoom = 2
    kern = slice(half_window-extent,half_window+extent)
    scaled = extent*2*zoom
    pad = 10
    height = scaled + 66
    font = ImageFont.truetype("C:/Windows/Fonts/arial.ttf", 19)
    small = ImageFont.truetype("C:/Windows/Fonts/arial.ttf", 12)
    canvas = Image.new("RGB", (scaled*len(panels)+pad*(len(panels)+1),height), "white")
    draw = ImageDraw.Draw(canvas)
    offsets = (features - (half_window-extent))*zoom
    for i,(p, label) in enumerate(zip(panels,labels)):
        x0 = pad+i*(scaled+pad)
        if p.shape[0]==1:
            b = image_stretch(p[0,kern,kern])
            im = Image.fromarray(b, mode="L").convert("RGB")
        else:
            band_image = [image_stretch(b[kern,kern]) for b in p]
            im = Image.fromarray(np.stack(band_image, axis=-1),mode="RGB")
        canvas.paste(im.resize((scaled,scaled),Image.Resampling.NEAREST),(x0,36))
        draw.text((x0,10),label,font=font,fill="black")
        for j,(x,y) in enumerate(offsets):
            x,y = x0+x,36+y
            draw.ellipse((x-11,y-11,x+11,y+11),outline="#ffda35",width=2)
            draw.text((x+13,y+10),str(j+1),font=small,fill="#ffda35",stroke_width=1,stroke_fill="#212121")
    draw.text((pad,scaled+45),"North up. Red display independently stretched. False color is IR–RED–BG. NASA/JPL-Caltech/UArizona, USGS ARD.",font=small,fill="black")
    canvas.save(path)

def main():
    cv2.setNumThreads(2)
    products = [(obs,"RED") for obs in observations] + [(obs,"COLOR") for obs in color_observations]
    args = [(obs,kind) for obs,kind in products]
    with ThreadPoolExecutor(max_workers=4) as pool:
        results = dict(zip(args, pool.map(lambda pair:read_cutout(*pair),args)))
    ref = results[(observations[0],"RED")][0][0]
    # COG registration adopts the PDS geolocation as its initial center, with
    # the same 2007 observation visible in both products. Cross-check the
    # original registration in this reprojected image with a small template.
    qlook_path = history.parent / "inputs" / "PSP_003894_1560_RED.QLOOK.JP2"
    qm = np.rint(source_pixel).astype(int)
    rad = 100
    with rasterio.open(qlook_path) as ds:
        qlook = ds.read(1, window=Window(qm[0]-rad,qm[1]-rad,2*rad,2*rad))
    w = round(qlook.shape[1] / east_sample_scale)
    qlook = cv2.resize(qlook,(w,qlook.shape[0]),interpolation=cv2.INTER_LINEAR)
    ref0 = ref[half_window-190:half_window+190,half_window-190:half_window+190]
    _, ncc, _, (x,y) = cv2.minMaxLoc(cv2.matchTemplate(highpass(ref0),highpass(qlook),cv2.TM_CCOEFF_NORMED))
    ref_center = np.array((half_window-190+x+w/2,half_window-190+y+rad)) + (source_pixel-qm)*np.array((1/east_sample_scale,1.0))
    features = ref_center + (feature_pixels-source_pixel)*np.array((1/east_sample_scale,1.0))
    print("CROSSCHECK", ncc, ref_center, features, flush=True)

    red_panels = []
    red_labels = []
    color_panels = []
    color_labels = []
    output = {"PDS_source_features_pixel_xy":feature_pixels.tolist(),"planetocentric_lat":latitude,"east_lon":longitude,
              "COG_crosscheck_ncc":float(ncc),"COG_comparison_feature_xy":features.tolist(), "red":{}, "color":{}}
    for obs in observations:
        chip, native, url, initial = results[(obs,"RED")]
        if obs == observations[0]:
            matrix = np.array(((1.,0.,0.),(0.,1.,0.)))
            stats = {"source_to_repeat_matrix":matrix.tolist(),"central_shift_pixels":[0,0],"n_inliers":0}
        else:
            matrix, stats = fit_transform(ref,chip[0])
        if matrix is None:
            print(f"Unable to register {obs}: {stats}",flush=True)
            output["red"][obs] = dict(stats, status="unregistered", url=url)
            continue
        aligned = align(chip, matrix)
        red_panels.append(aligned)
        red_labels.append(calendar[observations.index(obs)])
        moving_points = features @ matrix[:,:2].T + matrix[:,2]
        points_native = np.array(initial) + (moving_points-half_window)*.25/native
        output["red"][obs] = dict(stats,native_pixel_scale=native,initial_COG_pixel_xy=initial,feature_COG_pixel_xy=points_native.tolist(),url=url)
        inner = slice(half_window-95,half_window+95)
        a=highpass(ref[inner,inner])
        b=highpass(aligned[0,inner,inner])
        output["red"][obs]["candidate_context_NCC"] = float(np.corrcoef(a.ravel(),b.ravel())[0,1])
        print("RED",obs,output["red"][obs],flush=True)
        if obs in color_observations:
            color, color_native, color_url, color_initial = results[(obs,"COLOR")]
            points_rgb = features @ matrix[:,:2].T + matrix[:,2]
            xx,yy = np.rint(points_rgb[0]).astype(int)
            valid = bool((color[:,yy-6:yy+6,xx-6:xx+6]>0).all())
            output["color"][obs] = {"valid_all_bands":valid,"url":color_url,"native_pixel_scale":color_native, "initial_COG_pixel_xy":color_initial}
            if valid:
                # Color and red products share the same Mars simple-cylindrical
                # grid convention but may have small inter-product shifts.
                rgb_matrix, rgb_stats = fit_transform(ref,color[1])
                output["color"][obs].update(rgb_stats)
                if rgb_matrix is not None:
                    aligned_color = align(color,rgb_matrix)
                    color_panels.append(aligned_color)
                    color_labels.append(obs)
                    cx,cy=np.rint(features[2]).astype(int)
                    if (aligned_color[:,cy-2:cy+3,cx-2:cx+3]>0).all():
                        spectrum=aligned_color[:,cy-2:cy+3,cx-2:cx+3].mean(axis=(1,2))
                        output["color"][obs]["feature3_mean_I_R_B_DN"] = [round(float(v),4) for v in spectrum]
            print("COLOR",obs,output["color"][obs],flush=True)
    (history/"gromov_repeat_alignment.json").write_text(json.dumps(output,indent=2)+"\n")
    make_panel(history/"gromov-registered-red.png",red_panels,red_labels,features)
    if color_panels:
        make_panel(history/"gromov-registered-color.png",color_panels,color_labels,features)

if __name__ == "__main__":
    main()
