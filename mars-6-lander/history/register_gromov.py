"""Locate the published Gromov crop in its identified 2007 HiRISE observation."""
from pathlib import Path
import json
import math

import cv2
import numpy as np
import rasterio
from rasterio.enums import Resampling
from rasterio.windows import Window

history = Path(__file__).resolve().parent
source = history.parent / "inputs" / "PSP_003894_1560_RED.QLOOK.JP2"
image = cv2.imread(str(history / "iki-gromov-original.jpg"), cv2.IMREAD_GRAYSCALE)
center_xy = np.array((image.shape[1] / 2, image.shape[0] / 2))
target_xy = np.array((361.0, 253.0))
# Figure 11's 30 m span is 343 pixels. Its fitted mapping to the IKI crop
# has scale 0.636585. This gives about 0.550 pixels in the 25 cm RDR per
# pixel of the IKI crop before correcting for the original orientation.
nominal_scale = 30 / 343 / 0.636585 / 0.25

def highpass(data, sigma):
    a = data.astype(np.float32)
    return a - cv2.GaussianBlur(a, (0, 0), sigma)

def template(scale, angle, safe):
    matrix = cv2.getRotationMatrix2D(tuple(center_xy), angle, scale)
    w, h = np.maximum((np.array((image.shape[1], image.shape[0])) * scale * safe).astype(int), 9)
    matrix[:, 2] += np.array((w / 2, h / 2)) - center_xy
    patch = cv2.warpAffine(image, matrix, (w, h), flags=cv2.INTER_AREA, borderMode=cv2.BORDER_REFLECT101)
    return patch, matrix

def search(data, factor, scales, angles, safe):
    data_filtered = highpass(data, max(1.8, 28 / factor))
    valid = cv2.integral((data > 3).astype(np.uint8), sdepth=cv2.CV_32S)
    ranked = []
    for angle in angles:
        for native_scale in scales:
            patch, matrix = template(native_scale / factor, angle, safe)
            response = cv2.matchTemplate(data_filtered, highpass(patch, max(1.8, 28 / factor)), cv2.TM_CCOEFF_NORMED)
            h, w = patch.shape
            count = valid[h:, w:] + valid[:-h, :-w] - valid[h:, :-w] - valid[:-h, w:]
            response[count < .95 * h * w] = -1
            response[~np.isfinite(response)] = -1
            _, best, _, location = cv2.minMaxLoc(response)
            ranked.append((best, location, native_scale, angle, matrix))
    return sorted(ranked, key=lambda row: row[0], reverse=True)

def rounded(results):
    return [(round(v,5), tuple(xy), round(s,5), theta) for v,xy,s,theta,_ in results]

def main():
    cv2.setNumThreads(2)
    with rasterio.open(source) as ds:
        factor = 8
        coarse = ds.read(1, out_shape=(math.ceil(ds.height / factor), math.ceil(ds.width / factor)), resampling=Resampling.average)
        print("Coarse", coarse.shape, "nominal scale", nominal_scale, flush=True)
        scales=np.linspace(nominal_scale * .85, nominal_scale * 1.15, 7)
        x_off, y_off = 13000//factor, 19000//factor
        angles = (0, -7, 7, -14, 14, 180, 173, 187, 90, 270)
        ranked = search(coarse[y_off:, x_off:], factor, scales, angles, .78)
        ranked = [(score, (x+x_off, y+y_off), scale, theta, matrix) for score,(x,y),scale,theta,matrix in ranked]
        print("Repeat overlap", rounded(ranked[:8]), flush=True)
        if ranked[0][0] < 0.54:
            alternate = search(coarse, factor, scales[::2], angles, .78)
            ranked = sorted(ranked + alternate, key=lambda x:x[0], reverse=True)
            print("Full coarse", rounded(ranked[:8]), flush=True)
        if ranked[0][0] < 0.54:
            alternate = search(coarse, factor, scales[::2], tuple(range(15, 360, 15)), .60)
            ranked = sorted(ranked + alternate, key=lambda x:x[0], reverse=True)
            print("All coarse", rounded(ranked[:8]), flush=True)
        candidates = []
        for score, pt, scale, theta, mat in ranked:
            location = np.asarray(pt) * factor
            if any(np.linalg.norm(location - entry[0]) < 400 for entry in candidates):
                continue
            candidates.append((location, scale, theta))
            if len(candidates) >= 5: break
        fine = []
        for location, scale, theta in candidates:
            x0, y0 = np.maximum(location - 400, 0).astype(int)
            patch=ds.read(1, window=Window(x0, y0, min(1300, ds.width-x0), min(1300, ds.height-y0)))
            local = search(patch, 1, np.linspace(scale*.94, scale*1.06, 9), np.arange(theta-8, theta+8.1, 2), .76)
            score, pt, scale, theta, mat = local[0]
            global_origin = np.array((x0, y0)) + pt
            target = global_origin + mat[:,:2] @ target_xy + mat[:,2]
            fine.append((score, global_origin, scale, theta, mat, target))
            print("Fine", round(score,5), target.tolist(), round(scale,6), theta, flush=True)
        best = max(fine, key=lambda r:r[0])
        score, origin, scale, angle, matrix, target = best
        print("Best", score, origin, scale, angle, matrix, target.tolist(), flush=True)
        if score < .6: return
        labels = {"match_ncc":float(score), "qlook_pixel_xy":target.tolist(), "source_pixel_xy":target_xy.tolist(), "matrix_template_from_iki":matrix.tolist(), "qlook_template_origin_xy":origin.tolist(), "qlook_scale_from_iki":float(scale), "qlook_rotation_degrees_from_iki":float(angle)}
        (history / "gromov_registration.json").write_text(json.dumps(labels, indent=2)+"\n")
        x, y = np.rint(target).astype(int)
        region=ds.read(1,window=Window(x-200,y-200,400,400))
        cv2.imwrite(str(history/"gromov-2007-context.png"),region)

if __name__ == "__main__":
    main()
