"""Screen CT renders for dense groups of minima tied to the mesh lattice."""

import argparse
from collections import defaultdict
import json
from pathlib import Path

import numpy as np

from quantify_mesh_grid import DEPTH_OFFSETS, HERE, WORK, reliable_minima


HEIGHT, WIDTH = 224, 160
ROW_STRIDE, COL_STRIDE = 56, 40
MIN_COUNT = 12
VERTEX_MARGIN = 3
MIN_LOCK_FRACTION = 0.65
MIN_PHASE_CONCENTRATION = 0.7


def tile_starts(length, width, step):
    return sorted(set([*range(0, length - width + 1, step), length - width]))


def scan_plane(image, valid, spacing, expected):
    minima = np.argwhere(reliable_minima(image) & valid)
    h, w = image.shape
    for y in tile_starts(h, HEIGHT, ROW_STRIDE):
        row = minima[(minima[:, 0] >= y) & (minima[:, 0] < y + HEIGHT)]
        if len(row) < MIN_COUNT:
            continue
        for x in tile_starts(w, WIDTH, COL_STRIDE):
            group = row[(row[:, 1] >= x) & (row[:, 1] < x + WIDTH)]
            if len(group) < MIN_COUNT or valid[y:y+HEIGHT, x:x+WIDTH].mean() < 0.75:
                continue
            phases = np.mean(np.exp(2j * np.pi * group / spacing), axis=0)
            distances = np.abs((group - expected + spacing / 2) % spacing - spacing / 2)
            lock = (np.max(distances, axis=1) <= VERTEX_MARGIN).mean()
            if lock < MIN_LOCK_FRACTION or np.abs(phases).min() < MIN_PHASE_CONCENTRATION:
                continue
            yield {"top_left_yx": [y, x], "minima_yx": group.tolist(), "count": len(group),
                   "fraction_within_three_pixels_of_vertex": float(lock),
                   "phase_concentration_yx": np.abs(phases).tolist()}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=WORK / "scroll_target/search_windows")
    parser.add_argument("--stack-name", default="surface.npy")
    parser.add_argument("--output", type=Path, default=HERE / "wide_mesh_lattice_flags.json")
    args = parser.parse_args()
    detected = defaultdict(dict)
    checked = []
    for window in sorted(args.root.glob("*/provenance.json")):
        meta = json.loads(window.read_text())
        area = window.parent
        source = WORK.parent / meta["mesh"]
        mesh = json.loads((source / "meta.json").read_text(encoding="utf-8-sig"))
        valid = np.load(area / "valid.npy", allow_pickle=False).astype(bool)
        raw = np.load(area / args.stack_name, mmap_mode="r", allow_pickle=False)
        spacing = 1 / np.array(mesh["scale"][::-1])
        if not np.allclose(spacing, [20, 20]):
            raise ValueError(f"Unexpected mesh pitch in {area}")
        spacing = np.rint(spacing).astype(int)
        center = np.asarray(meta["mesh_center_yx"])
        expected = (np.asarray(raw.shape[1:]) // 2 - center * spacing) % spacing
        for off in DEPTH_OFFSETS:
            layer = raw[meta["depth_offsets_voxels"].index(off)]
            hits = list(scan_plane(layer, valid, spacing, expected))
            if hits:
                detected[area.name][off] = sorted(
                    hits, key=lambda item: (item["fraction_within_three_pixels_of_vertex"], item["count"]), reverse=True
                )
        checked.append(area.name)
        print(f"{area.name}: {sum(len(h) for h in detected.get(area.name, {}).values())} qualifying tiles", flush=True)
    report = {"window_shape_yx": [HEIGHT, WIDTH], "stride_yx": [ROW_STRIDE, COL_STRIDE],
              "depth_offsets_voxels": list(DEPTH_OFFSETS), "minimum_minima": MIN_COUNT,
              "minimum_vertex_lock_fraction": MIN_LOCK_FRACTION, "max_vertex_deviation_pixels": VERTEX_MARGIN,
              "minimum_phase_concentration": MIN_PHASE_CONCENTRATION, "checked": checked, "flagged": detected}
    args.output.write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()
