from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "analysis"
PREVIEW_WIDTH = 1164
PREVIEW_HEIGHT = 1550

# Regions selected on the upright contact views, then mapped to source pixels.
REGIONS = {
    "recto": {
        "middle": (225, 620, 985, 822),
        "bottom": (200, 1280, 890, 1490),
    },
    "verso": {
        "upper": (220, 320, 850, 530),
        "middle": (275, 585, 900, 832),
        "lower": (415, 866, 917, 1250),
        "bottom": (312, 1210, 912, 1490),
    },
}


def as_gray(image):
    return Image.fromarray(np.uint8(np.clip(image, 0, 1) * 255))


def reveals(rgb):
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    background = cv2.GaussianBlur(gray, (0, 0), 25)
    deficit = background - gray

    # Show faint and strong markings separately in the intensity views.
    faint = as_gray(0.93 - np.maximum(deficit, 0) * 5.5)
    limited = np.maximum(deficit, 0) * np.clip((0.34 - deficit) / 0.17, 0, 1)
    limited = as_gray(0.96 - limited * 6)
    local = cv2.createCLAHE(clipLimit=2.2, tileGridSize=(9, 9))
    clahe = Image.fromarray(local.apply(np.uint8(np.clip(gray, 0, 1) * 255)))

    lab = cv2.cvtColor(rgb, cv2.COLOR_RGB2Lab)
    chroma = lab[:, :, 2]
    chroma_deficit = cv2.GaussianBlur(chroma, (0, 0), 25) - chroma
    chroma = as_gray(0.55 - 0.08 * chroma_deficit)
    return (
        ("RGB", Image.fromarray(np.uint8(rgb * 255))),
        ("Local luminance contrast", clahe),
        ("Background-subtracted luminance", faint),
        ("Background-subtracted, strongest ink suppressed", limited),
        ("Local blue-yellow contrast", chroma),
    )


def main():
    OUT.mkdir(exist_ok=True)
    for side, regions in REGIONS.items():
        path = ROOT / "source" / f"{side}.jpg"
        with Image.open(path) as page:
            for name, region in regions.items():
                box = tuple(
                    round(position * size / preview)
                    for position, size, preview in zip(
                        region, (page.width, page.height) * 2,
                        (PREVIEW_WIDTH, PREVIEW_HEIGHT) * 2,
                    )
                )
                detail = page.crop(box).convert("RGB")
                detail.thumbnail((1550, 1080), Image.Resampling.LANCZOS)
                rgb = np.asarray(detail, dtype=np.float32) / 255
                panels = reveals(rgb)
                for index, (label, panel) in enumerate(panels):
                    panel.save(OUT / f"{side}-{name}-{index}.jpg", quality=93)
                panel_width = min(detail.width, 1040)
                panel_height = round(detail.height * panel_width / detail.width)
                canvas = Image.new("RGB", (panel_width, (panel_height + 20) * len(panels)), "white")
                draw = ImageDraw.Draw(canvas)
                for index, (label, panel) in enumerate(panels):
                    offset = index * (panel_height + 20)
                    draw.text((7, offset + 3), f"{label}  |  source pixels {box}", fill="black")
                    canvas.paste(panel.resize((panel_width, panel_height)), (0, offset + 20))
                canvas.save(OUT / f"{side}-{name}-comparison.jpg", quality=90)


if __name__ == "__main__":
    main()
