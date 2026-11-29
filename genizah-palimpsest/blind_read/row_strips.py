"""Create labeled undertext rows with two global-contrast settings."""
from pathlib import Path
import argparse
import cv2
import numpy as np
from PIL import Image, ImageDraw

HOME = Path(__file__).resolve().parent
ROWS = [
    ("V01", (950, 1077, 1125, 1113)),
    ("V02", (765, 1310, 1270, 1352)),
    ("V03", (1020, 1513, 1360, 1558)),
    ("V04", (1015, 1565, 1275, 1601)),
    ("V05", (1088, 1821, 1270, 1862)),
    ("V06", (885, 1868, 1235, 1906)),
]

def render(orientation):
    full = Image.open(HOME / "verso-full.jpg")
    factor = full.width / 1800
    canvas = Image.new("RGB", (1560, 1240), "white")
    draw = ImageDraw.Draw(canvas)
    y = 40
    for label, crop in ROWS:
        raw = np.asarray(full.crop(tuple(round(v * factor) for v in crop)))
        if orientation == 180:
            raw = np.flip(raw, axis=(0, 1))
        optical = np.log(raw.astype(np.float32)+2)[..., 1]
        bg = cv2.GaussianBlur(optical, (0, 0), 13)
        fine = cv2.GaussianBlur(optical, (0, 0), 1.4) - bg
        coarse = cv2.GaussianBlur(optical, (0, 0), 3.5) - bg
        draw.text((10, y-23), f"{label} {crop}, as captured coordinates, {orientation} degrees", fill="black")
        for i, (image, width) in enumerate(((raw, 510), (fine, 510), (coarse, 510))):
            if i > 0:
                a, b = np.quantile(image, (0.07, 0.93))
                image = np.uint8(np.clip((image-a)/(b-a), 0, 1)*255)
            panel = Image.fromarray(image)
            panel = panel.resize((width, round(width*panel.height/panel.width)), Image.Resampling.LANCZOS)
            canvas.paste(panel, (10+i*517,y))
            if i==0:
                for px in range((crop[0]+19)//20*20, crop[2], 20):
                    tx = (px-crop[0])/(crop[2]-crop[0])
                    if orientation==180: tx=1-tx
                    xx = 10+round(tx*width)
                    for lx in range(3):
                        draw.text((xx+lx*517, y-13), str(px), fill="black")
        y += panel.height+37
    canvas.crop((0,0,1560,y)).save(HOME/f"row-strips-{orientation}.png")

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("orientation", type=int, choices=(0,180))
    render(parser.parse_args().orientation)
