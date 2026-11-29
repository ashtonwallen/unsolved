"""Compare the native surface and 4× binned views on a single high-resolution scan."""

import json

import numpy as np
from PIL import Image, ImageDraw
from scipy.ndimage import gaussian_filter

from preview import HERE


PATCH = HERE / "native_patch"
VOXEL_UM = 2.403


def render_view(data, bounds, panel_size, native=True):
    x, y, r = bounds
    region = data[y:y + r, x:x + r]
    if not native:
        r4 = r // 4 * 4
        region = region[:r4, :r4].reshape(r4 // 4, 4, r4 // 4, 4).mean(axis=(1, 3))
    valid = region[region > 0]
    lo, hi = np.percentile(valid, [4, 96])
    out = np.uint8(255 * np.clip((region - lo) / max(hi - lo, 1), 0, 1))
    return Image.fromarray(out).resize((panel_size, panel_size), Image.Resampling.BILINEAR)


def texture_measure(data, mask):
    working = data.astype(np.float32)
    noise = working - gaussian_filter(working, 1.2)
    broad = gaussian_filter(working, 1.2) - gaussian_filter(working, 7.5)
    dz, dx = np.gradient(gaussian_filter(working, 1.2))
    a, b, c = (gaussian_filter(term, 9) for term in (dz ** 2, dz * dx, dx ** 2))
    anisotropy = np.sqrt((a - c) ** 2 + 4 * b ** 2) / np.maximum(a + c, 1e-3)
    return {"broad_rms": float(np.sqrt(np.mean(broad[mask] ** 2))), "fine_rms": float(np.sqrt(np.mean(noise[mask] ** 2))),
            "gradient_coherence_median": float(np.median(anisotropy[mask]))}


def main():
    ct = np.load(PATCH / "ct.npy", mmap_mode="r", allow_pickle=False)
    mask = np.load(PATCH / "valid.npy", allow_pickle=False)
    mid = ct.shape[0] // 2
    fig = Image.new("RGB", (1180, 820), "white")
    pen = ImageDraw.Draw(fig)
    pen.text((14, 12), "PHerc. 846A · 2.403 µm feasibility patch", fill="black")
    pen.text((14, 29), "Approximate recto from m7 and the original 77 keV CT, without an ink detector.", fill="black")
    display_size = 360
    eval_crops = [(x, y, 384) for x in range(80, 470, 32) for y in range(80, 470, 32)]
    x, y, r = max(eval_crops, key=lambda box: mask[box[1]:box[1] + box[2], box[0]:box[0] + box[2]].mean())
    box = x, y, r
    row = 67
    for i, offset in enumerate((-12, 0, 12)):
        left = 14 + i * 386
        offset_idx = mid + offset
        slice_image = render_view(ct[offset_idx], box, display_size)
        fig.paste(slice_image.convert("RGB"), (left, row))
        pen.text((left, row - 15), f"Native · surface offset {offset:+d} voxels", fill="black")
    near = np.mean(ct[mid - 2:mid + 3], axis=0, dtype=np.float32)
    row = 453
    full_patch = render_view(ct[mid], (0, 0, ct.shape[1]), 326)
    fig.paste(full_patch.convert("RGB"), (14, row))
    factor = 326 / ct.shape[1]
    pen.rectangle((14 + x * factor, row + y * factor, 14 + (x + r) * factor, row + (y + r) * factor),
                  outline="#3e9cdc", width=2)
    pen.text((14, row - 15), "Full 2.16 mm tile and crop", fill="black")
    for i, native in enumerate((True, False), 1):
        left = 14 + i * 386
        fig.paste(render_view(near, box, 326, native=native).convert("RGB"), (left, row))
        pen.text((left, row - 15), "Native · same five-plane mean" if native else "Same scan · 4× spatial binning",
                 fill="black")
    pen.text((14, 793), "Panels independently contrast-stretched. Spatial binning isolates pixel size and preserves the scan energy.", fill="black")
    summary = {
        "comparison_crop_xywh": [x, y, r, r], "physical_projected_size_mm": ct.shape[1] * VOXEL_UM / 1000,
        "well_supported_fraction_in_comparison": float(mask[y:y+r, x:x+r].mean()),
        "median_ct_at_normal_offsets": np.median(ct[:, mask], axis=1).tolist(),
        "native_texture": texture_measure(near[y:y+r, x:x+r], mask[y:y+r, x:x+r]),
    }
    fig.save(PATCH / "pherc0846a_native_vs_binned.png")
    (PATCH / "texture_review.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary))


if __name__ == "__main__":
    main()
