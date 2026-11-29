from pathlib import Path
import json

import cv2
import numpy as np
from PIL import Image, ImageDraw

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "analysis"
SOURCE = ROOT / "source"
HEIGHT = 1550
SCALE = 2

# Coordinates in the upright 1164 x 1550 reference views.
# Holes are refined by graph-paper colour. The fifth hole is held out.
HOLES = [
    ((792, 383), (340, 368)),
    ((867, 617), (263, 599)),
    ((425, 1150), (698, 1135)),
    ((528, 1409), (587, 1394)),
    ((187, 1382), (916, 1377)),
]


def reference_image(name):
    with Image.open(SOURCE / f"{name}.jpg") as image:
        width = round(image.width * HEIGHT / image.height)
        image = image.resize((width * SCALE, HEIGHT * SCALE), Image.Resampling.LANCZOS)
        return np.asarray(image.convert("RGB"))


def center_of_hole(image, point):
    x, y = np.array(point) * SCALE
    size = 21 * SCALE
    patch = image[y - size:y + size, x - size:x + size].astype(np.int16)
    paper = (patch[:, :, 2] - patch[:, :, 0] > 1) & (
        patch[:, :, 1] - patch[:, :, 0] > 3
    ) & (patch[:, :, 2] > 125)
    count, _, stats, centers = cv2.connectedComponentsWithStats(paper.astype(np.uint8))
    if count < 2:
        return x, y
    biggest = 1 + np.argmax(stats[1:, cv2.CC_STAT_AREA])
    return tuple(centers[biggest] + (x - size, y - size))


def local_ink(rgb):
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY).astype(np.float32) / 255
    return np.maximum(cv2.GaussianBlur(gray, (0, 0), 13) - gray, 0)


def main():
    recto = reference_image("recto")
    verso = reference_image("verso")
    origins = np.array([center_of_hole(recto, left) for left, _ in HOLES])
    destinations = np.array([center_of_hole(verso, right) for _, right in HOLES])
    # This affine map uses paper landmarks only. Text is not an input.
    fit, _, _, _ = np.linalg.lstsq(
        np.column_stack([origins[:4], np.ones(4)]), destinations[:4], rcond=None
    )
    predictions = np.column_stack([origins, np.ones(len(HOLES))]) @ fit
    errors = np.linalg.norm(predictions - destinations, axis=1) / SCALE
    flipped = cv2.warpAffine(recto, fit.T, (verso.shape[1], verso.shape[0]), borderValue=(255,255,255))
    forward_ink = local_ink(verso)
    opposite_ink = local_ink(flipped)
    gray = 0.94 - np.clip(forward_ink * 3.9, 0, 0.94)
    reference = np.clip(opposite_ink * 2.8, 0, 1)
    combined = np.stack(
        [gray * (1 - 0.8 * reference), gray, gray * (1 - 0.32 * reference)],
        axis=-1,
    )
    views = {
        "recto-mapped-to-verso": flipped,
        "verso-diagram": np.uint8(combined * 255),
    }
    box = tuple(int(x * SCALE) for x in (440, 600, 918, 1400))
    for name, view in views.items():
        image = Image.fromarray(view)
        image.crop(box).save(OUT / f"{name}-detail.jpg", quality=94)
    (OUT / "registration.json").write_text(
        json.dumps(
            {
                "reference_view_height": HEIGHT,
                "refined_recto_holes": (origins / SCALE).tolist(),
                "refined_verso_holes": (destinations / SCALE).tolist(),
                "fit_recto_to_verso_at_reference": [
                    [float(fit[0,i]), float(fit[1,i]), float(fit[2,i]/SCALE)]
                    for i in range(2)
                ],
                "errors_preview_pixels": errors.tolist(),
                "fifth_hole_was_not_in_fit": True,
            },
            indent=2,
        ) + "\n",
        encoding="utf-8",
    )


if __name__ == "__main__":
    main()
