"""Compare erased-looking features with the writing on the opposite side."""
from pathlib import Path
import argparse

import cv2
import numpy as np
from PIL import Image, ImageDraw
from scipy.interpolate import RBFInterpolator

from inspect_views import enhance

ROOT = Path(__file__).resolve().parent

# Matched tears and holes, in the coordinate system of the 1800-pixel previews.
# Recto x coordinates are measured after reflection.
RECTO = np.array([[576, 594], [466, 955], [1144, 1766], [982, 2180], [1510, 2140], [776, 2305],
                  [1456, 1104], [880, 433], [351, 817], [1282, 423]], dtype=np.float64)
VERSO = np.array([[531, 565], [414, 926], [1079, 1742], [910, 2153], [1437, 2124], [699, 2279],
                  [1408, 1080], [833, 410], [304, 791], [1223, 401]], dtype=np.float64)

def transform(recto, verso, points):
    warp = RBFInterpolator(verso, recto, kernel="thin_plate_spline", smoothing=10)
    return warp(points)

def panels(xy, width):
    x0, y0, x1, y1 = xy
    height = round((y1 - y0) * width / (x1 - x0))
    gx, gy = np.meshgrid(np.linspace(x0, x1, width, endpoint=False), np.linspace(y0, y1, height, endpoint=False))
    rx, ry = transform(RECTO, VERSO, np.stack((gx, gy), axis=-1).reshape(-1, 2)).T
    sides = {}
    for side in ("recto", "verso"):
        rgb = np.asarray(Image.open(ROOT / f"{side}-full.jpg"))
        if side == "recto":
            rgb = np.flip(rgb, axis=1)
            sx, sy = rx.reshape(height, width), ry.reshape(height, width)
        else:
            sx, sy = gx, gy
        scale = rgb.shape[1] / 1800
        warped = cv2.remap(rgb, (sx*scale).astype("f"), (sy*scale).astype("f"), cv2.INTER_LINEAR)
        sides[side] = warped
    return sides

def compare(xy, width):
    sides = panels(xy, width)
    greeks = enhance(sides["verso"], "green")
    hebrew = enhance(sides["recto"], "green")
    height = greeks.shape[0]
    canvas = Image.new("RGB", (width+48, 3*(height+25)), "white")
    a = np.clip((230-greeks.astype(float))/190, 0, 1) * 255
    b = np.clip((180-hebrew.astype(float))/160, 0, 1) * 255
    colored = np.stack((255-a, 255-np.maximum(a,b), 255-b), axis=-1).astype("B")
    inputs = [("verso green", greeks), ("mirrored recto green", hebrew), ("overlay (blue verso / orange recto)", colored)]
    captions = ImageDraw.Draw(canvas)
    for i, (title, pixels) in enumerate(inputs):
        offset = i*(height+25)
        canvas.paste(Image.fromarray(pixels), (48, offset+25))
        captions.text((5, offset+4), f"{title}; {tuple(xy)}", fill="black")
        for y in range((xy[1]+24)//25*25, xy[3], 25):
            gy = offset+25+round((y-xy[1])*height/(xy[3]-xy[1]))
            captions.line((37, gy, 47, gy), fill="black")
            captions.text((4, gy-5), str(y), fill="black")
        for x in range((xy[0]+49)//50*50, xy[2], 50):
            gx = 48+round((x-xy[0])*width/(xy[2]-xy[0]))
            captions.line((gx, offset+19, gx, offset+24), fill="black")
            captions.text((gx-11, offset+8), str(x), fill="black")
    name = "_".join(map(str, xy))
    canvas.save(ROOT / f"face-comparison_{name}.png")

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("xy", nargs=4, type=int)
    parser.add_argument("--width", type=int, default=950)
    args = parser.parse_args()
    compare(args.xy, args.width)
