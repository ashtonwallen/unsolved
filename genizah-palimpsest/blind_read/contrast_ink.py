"""Approximate ink contrast from the RGB source, with no synthesized strokes."""
from pathlib import Path
import numpy as np
import cv2
from PIL import Image, ImageDraw

from row_strips import ROWS

ROOT = Path(__file__).resolve().parent

def residual_images(image, scale):
    optical = np.log(np.asarray(image).astype(np.float32)+2)
    blurred = cv2.GaussianBlur(optical, (0, 0), 9*scale)
    red, green, blue = np.moveaxis(blurred - optical, -1, 0)
    # Erased-looking brown strokes show stronger blue absorption than bold Hebrew.
    brown = blue - 1.17*green
    keep = 1 - np.clip((green-0.35)/0.4, 0, 1)
    faint = brown*keep
    # RGB bandpass from the source only, at close to the estimated stroke width.
    go = cv2.GaussianBlur(faint, (0, 0), 0.5*scale)
    return np.clip(go, -0.16, 0.22), green, red

def to_gray(z, bounds):
    return Image.fromarray(np.uint8((1-np.clip((z - bounds[0]) / (bounds[1]-bounds[0]), 0, 1))*255))

def render():
    image = Image.open(ROOT/"verso-full.jpg")
    scale = image.width/1800
    canvas = Image.new("RGB", (1600, 1150), "white")
    draw = ImageDraw.Draw(canvas)
    y = 35
    for label, crop in ROWS:
        x0,y0,x1,y1 = crop
        pad = 30
        larger = (x0-pad, y0-pad, x1+pad, y1+pad)
        raw = image.crop(tuple(round(v*scale) for v in larger))
        diff, g, _ = residual_images(raw, scale)
        p = round(pad*scale)
        views = [raw, to_gray(g, (-0.05, 0.36)), to_gray(diff, (-0.035, 0.11))]
        draw.text((8,y-20),f"{label} {crop} preview pixel bounds; RGB | green texture | brown residual",fill="black")
        for i,v in enumerate(views):
            v = v.crop((p,p,v.width-p,v.height-p))
            new_w = 525
            v = v.resize((new_w,round(v.height*new_w/v.width)),Image.Resampling.LANCZOS)
            canvas.paste(v,(8+529*i,y))
        y += v.height+33
    canvas.crop((0,0,1600,y)).save(ROOT/"ink-contrast.png")

if __name__ == "__main__":
    render()
