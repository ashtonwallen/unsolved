"""Compare the published Atlas render against independent native CT samples."""

import argparse
import json
from pathlib import Path

import numpy as np

from render_target import Volume, dense_geometry, load_mesh, render


def compare(target, prediction, valid):
    actual = target[:, valid].astype(np.float32)
    sampled = prediction[:, valid].astype(np.float32)
    return {
        "samples": int(actual.size),
        "mae_gray_levels": float(np.mean(np.abs(actual - sampled))),
        "correlation": float(np.corrcoef(actual.ravel(), sampled.ravel())[0, 1]),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stack", type=Path)
    parser.add_argument("mesh", type=Path)
    parser.add_argument("volume")
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    stack = np.load(args.stack, mmap_mode="r", allow_pickle=False)
    vertices, meta = load_mesh(args.mesh)
    voxels = Volume(args.volume, args.output.parent / "native_chunks", workers=8)
    scale_x, scale_y = meta["scale"]
    half = 16
    shifts = np.array([-6, 0, 6], dtype=np.float32)
    depth = stack.shape[0] // 2 + shifts.astype(int)
    locations = []
    rng = np.random.default_rng(358)
    for _ in range(200):
        y, x = rng.integers(half + 65, np.array(stack.shape[1:]) - half - 65)
        dense_region = stack[depth][:, y-half:y+half, x-half:x+half]
        if np.count_nonzero(dense_region) == dense_region.size:
            locations.append((int(y), int(x), dense_region))
        if len(locations) == 8:
            break
    if not locations:
        raise ValueError("No fully sampled patches found.")
    output = {}
    for sign in (1, -1):
        for shift in (0, -0.5, 0.5, -1, 1):
            data, rendered, masks = [], [], []
            for y, x, dense_region in locations:
                center = ((y + shift) * scale_y, (x + shift) * scale_x)
                points, normals, valid = dense_geometry(vertices, center, 2 * half, 2 * half, [scale_x, scale_y])
                if not valid.any():
                    continue
                data.append(dense_region)
                masks.append(valid)
                rendered.append(render(voxels, points, normals, valid, shifts * sign))
            output[f"sign={sign}, offset={shift}"] = compare(np.hstack(data), np.hstack(rendered), np.vstack(masks))
    ranking = sorted(output.items(), key=lambda item: item[1]["mae_gray_levels"])
    facts = {"shape": stack.shape, "native_ct": args.volume, "mesh": str(args.mesh),
             "pixel_positions_yx": [(y, x) for y, x, _ in locations], "ranking": ranking}
    args.output.write_text(json.dumps(facts, indent=2), encoding="utf-8")
    print(json.dumps(ranking[:3], indent=2))


if __name__ == "__main__":
    main()
