"""Place the published October 23 human tracing in the native control crop."""

import json
from pathlib import Path

import numpy as np
from PIL import Image
from scipy.ndimage import distance_transform_edt

from prepare_crop import HERE, ROWS, COLS


MAIN = "PHerc0306B_20250521133212_w074own_touchup_V5Rc"
TRACE = "papyrologist_tracing_2026-10-23.png"
TRACE_OFFSET_XY = (1713, 1062)


def main():
    sidecar = json.loads((HERE / f"{MAIN}.json").read_text(encoding="utf-8"))
    placement = sidecar["image_px"]
    spacing = sidecar["voxel_size_um"] / 1000
    u0 = sidecar["context_mm"]["u0"]
    v0 = sidecar["context_mm"]["v0"]
    # The author maps raster pixel centers, then reverses the rendered image's row order.
    original_x_to_main = placement["map_left"] - (u0 + 36.0) / spacing
    original_y_to_main = placement["map_top"] + placement["map_h"] - 1 + (v0 + 21.0) / spacing
    main_x = np.rint(np.arange(COLS.start, COLS.stop) + original_x_to_main).astype(int)
    main_y = np.rint(original_y_to_main - np.arange(ROWS.start, ROWS.stop)).astype(int)
    trace_x, trace_y = main_x - TRACE_OFFSET_XY[0], main_y - TRACE_OFFSET_XY[1]
    with Image.open(HERE / TRACE) as source:
        expert = np.asarray(source)[np.ix_(trace_y, trace_x)] > 127
    np.save(HERE / "expert_trace.npy", expert)
    ct_valid = np.load(HERE / "ct_valid.npy", allow_pickle=False)
    letters = json.loads((HERE / "letter_dimensions.json").read_text(encoding="utf-8"))["letters"]
    measured = [letter for letter in letters if letter["line"] == 1 and letter["certainty"] == "read"
                and letter["position_in_line"] in (1, 3)]
    if [letter["letter"] for letter in measured] != ["τ", "δ"]:
        raise ValueError("Unexpected expert letter identities")
    certain_letter_boxes = np.zeros(expert.shape, dtype=bool)
    for letter in measured:
        x, y, w, h = (letter[f"{field}_px"] for field in "xywh")
        # Restrict supervision to the vicinity of two expert-read upper-line glyphs.
        near_x = (main_x >= x - 18) & (main_x < x + w + 18)
        near_y = (main_y >= y - 55) & (main_y < y + h + 55)
        certain_letter_boxes |= near_y[:, None] & near_x
    core = (distance_transform_edt(expert) >= 12) & certain_letter_boxes
    distant = (distance_transform_edt(~expert) >= 35) & certain_letter_boxes
    reviewed = ct_valid & (core | distant)
    np.save(HERE / "ink.npy", core)
    np.save(HERE / "valid.npy", reviewed)

    with Image.open(HERE / f"{MAIN}.png") as claim:
        # Compare the human trace to the same published image shown to the reader.
        rectangle = (int(main_x.min()), int(main_y.min()), int(main_x.max()) + 1, int(main_y.max()) + 1)
        published = np.asarray(claim.crop(rectangle).convert("L"))[::-1]
    np.save(HERE / "published_ink_display.npy", 255 - published)
    overlay = np.stack([published] * 3, axis=-1)
    overlay[expert] = overlay[expert] * 0.45 + np.array([24, 140, 197]) * 0.55
    figure = np.concatenate([np.stack([published] * 3, axis=-1), overlay], axis=1)
    Image.fromarray(figure[::-1]).save(HERE / "trace_registration.png")

    path = HERE / "provenance.json"
    facts = json.loads(path.read_text(encoding="utf-8"))
    facts["expert_trace"] = {
        "source": f"{facts['submission']}/supporting/reading/{TRACE}",
        "author": "Nicola Bodill", "date": "2026-10-23",
        "trace_to_main_image_offset_xy": TRACE_OFFSET_XY,
        "ct_pixel_to_main_image_xy": [f"x + ({original_x_to_main})", f"-y + ({original_y_to_main})"],
        "registration": "The published transform, rounded to the nearest raster pixel. No fit to new predictions.",
        "traced_pixels": int(expert.sum()), "reviewed_pixels": int(reviewed.sum()),
        "core_positive_pixels": int(core.sum()), "assumed_background_pixels": int(distant.sum()),
        "comparison_core_mean_grey": float(published[core].mean()),
        "comparison_background_mean_grey": float(published[distant].mean()),
        "scoring_scope": "Trace agreement near expert-read tau and delta. Positives lie at least 12 pixels inside "
                         "the human trace; likely background lies at least 35 pixels away. The human traced a "
                         "published model image and background may contain untraced ink. This is a reading control, "
                         "rather than an exhaustive pixel-level ink annotation.",
    }
    path.write_text(json.dumps(facts, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(facts["expert_trace"], ensure_ascii=True, indent=2))


if __name__ == "__main__":
    main()
