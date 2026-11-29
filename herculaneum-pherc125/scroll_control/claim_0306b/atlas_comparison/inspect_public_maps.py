"""Inspect the two public seed43 responses alongside the raw Atlas renders."""

import json
from pathlib import Path
import sys

import cv2
import numpy as np
from PIL import Image, ImageDraw
from scipy.ndimage import binary_erosion
import tifffile

from unpack_render import HERE, PINS


sys.path.insert(0, str(HERE.parent / "upstream_reference"))
from stroke_feats import shape_horiz


def normalized(response, valid):
    region = response[valid]
    z = (response - region.mean()) / max(region.std(), 1e-6)
    return np.where(valid, z, 0)


def photo(response, valid, bounds, mode):
    y0, y1, x0, x1 = bounds
    part = response[y0:y1, x0:x1].astype(np.float32)
    used = valid[y0:y1, x0:x1]
    low, high = np.percentile(part[used], (3, 98))
    view = np.clip((part - low) / max(high - low, 1.0e-6), 0, 1)
    view[~used] = 0
    tile = Image.fromarray((view * 255).astype(np.uint8))
    return tile.resize((320, 320), Image.Resampling.LANCZOS).convert(mode)


def crop_coordinates(valid, response, width):
    # Hot-area density only proposes a crop for inspection.
    local = cv2.boxFilter((response > 2).astype(np.float32), -1, (width, width), borderType=cv2.BORDER_CONSTANT)
    valid_weight = cv2.boxFilter(valid.astype(np.float32), -1, (width, width), borderType=cv2.BORDER_CONSTANT)
    local[valid_weight < 0.64] = 0
    pad = width // 2
    local[:pad] = local[-pad:] = local[:, :pad] = local[:, -pad:] = 0
    y, x = np.unravel_index(np.argmax(local), local.shape)
    return tuple(map(int, (y - pad, y + pad, x - pad, x + pad)))


def inspect(stem):
    valid_ct = np.load(HERE / f"{stem}_valid.npy", allow_pickle=False)
    ct = np.load(HERE / f"{stem}_ct.npy", mmap_mode="r", allow_pickle=False)
    fwd = tifffile.imread(HERE / f"{stem}.tif").astype(np.float32)
    rev = tifffile.imread(HERE / f"{stem}_reverse.tif").astype(np.float32)
    valid = binary_erosion(valid_ct & (fwd > 0) & (rev > 0), iterations=24)
    views = [normalized(img, valid) for img in (fwd, rev)]
    hot_f, hot_r = (img > 2 for img in views)
    joint = (hot_f & hot_r)
    facts = {"scroll_mesh": stem, "shape_yx": list(valid.shape),
             "hot_map_IoU": float(joint.sum() / (hot_f | hot_r).sum()), "faces": {}}
    page = Image.new("RGB", (960, 750), "white")
    painter = ImageDraw.Draw(page)
    painter.text((8, 9), f"{stem} public seed43 responses, strongest hot-area crops", fill="black")
    for i, (name, img) in enumerate(zip(("stored", "reverse"), views, strict=True)):
        bounds = crop_coordinates(valid, img, 768)
        y0, y1, x0, x1 = bounds
        sel = np.s_[y0:y1, x0:x1]
        shape, horiz, count, long_count = shape_horiz(img[sel], valid[sel], 9.362)
        facts["faces"][name] = {"top_crop_y0_y1_x0_x1": list(bounds), "share_hot_in_strokes": shape,
                                 "share_long_horizontal": horiz, "components": count,
                                 "long_components": long_count,
                                 "hot_area_fraction": float((img[sel][valid[sel]] > 2).mean())}
        outputs = (ct[15], fwd, rev)
        y = 40 + i * 350
        for j, label in enumerate(("Raw CT surface", "Stored depth order", "Reversed depth order")):
            painter.text((320 * j + 8, y), f"{name} crop   {label}", fill="black")
            page.paste(photo(outputs[j], valid, bounds, "RGB"), (320 * j, y + 18))
    page.save(HERE / f"{stem}_atlas_review.png")
    return facts


if __name__ == "__main__":
    result = [inspect(stem) for stem in PINS]
    (HERE / "review.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result, indent=2))
