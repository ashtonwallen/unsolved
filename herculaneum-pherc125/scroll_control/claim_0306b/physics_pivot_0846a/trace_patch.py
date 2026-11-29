"""Trace a compact high-resolution PHerc.846A recto using its native-scan m7 guide."""

from itertools import product
import json
import sys

import numpy as np
from scipy.ndimage import gaussian_filter, map_coordinates

from preview import HERE, HI, M7


sys.path.insert(0, str(HERE.parents[2] / "scroll_target"))
from render_target import Volume, render


ORIGIN = np.array([1370, 3100, 3370])
SEARCH_SHAPE = np.array([300, 260, 360])
SEED = np.array([1520, 3245, 3550]) - ORIGIN
COARSE_RADIUS = 130
NATIVE_SIZE = 900
NATIVE_OFFSETS = np.arange(-20, 21, dtype=np.float32)
STEPS = np.arange(-2, 3, dtype=np.int32)


def half_path(scores, seed, expected=None):
    width, levels = scores.shape
    ys = np.arange(levels)
    if expected is not None:
        scores = scores - 0.065 * np.square(ys[None] - expected[:, None])
    cost = scores[0] - 0.30 * (ys - seed) ** 2 if seed is not None else scores[0]
    index = ys[:, None] + STEPS[None]
    clipped = index.clip(0, levels - 1)
    illegal = index != clipped
    before = np.zeros((width, levels), dtype=np.int16)
    for x in range(1, width):
        candidate = cost[clipped] - 0.12 * STEPS[None] ** 2 - illegal * 1000
        fit = candidate.argmax(axis=-1)
        chosen = clipped[np.arange(levels), fit]
        cost = scores[x] + candidate[np.arange(levels), fit]
        before[x] = chosen
    result = np.empty(width, dtype=np.float32)
    chosen = int(cost.argmax())
    for x in range(width - 1, -1, -1):
        result[x] = chosen
        chosen = before[x, chosen]
    return result


def trace(guide, seed=SEED, radius=COARSE_RADIUS):
    region = np.moveaxis(guide, 1, 2)
    smooth = gaussian_filter(region.astype(np.float32) / 255, (1.4, 1.6, 1.4))
    z, y, x = map(int, seed)
    start = x - radius
    finish = x + radius + 1
    levels = slice(y - 54, y + 55)
    field = smooth[:, start:finish, levels]
    center_left = half_path(field[z, :radius + 1][::-1], 54)[::-1]
    center_right = half_path(field[z, radius:], 54)
    path = np.zeros(field.shape[:2], dtype=np.float32)
    path[z] = np.concatenate((center_left[:-1], center_right))
    for direction in (1, -1):
        stop = len(path) if direction == 1 else -1
        for row in range(z + direction, stop, direction):
            path[row] = half_path(field[row], None, path[row - direction])
    return gaussian_filter(path + levels.start, 1.6), start


def needed_chunks(points, normals, valid, pitch, tile=128, max_offset=20):
    found = set()
    for row in range(0, len(valid), tile):
        for col in range(0, valid.shape[1], tile):
            sl = np.s_[row:row + tile, col:col + tile]
            good = valid[sl]
            if not good.any():
                continue
            base = points[sl][good]
            offset = normals[sl][good] * max_offset
            values = np.stack((base - offset, base + offset))
            lo = np.floor(values.min(axis=(0, 1))).astype(int) // pitch
            hi = (np.floor(values.max(axis=(0, 1))).astype(int) + 1) // pitch
            found.update(product(*(range(first, last + 1) for first, last in zip(lo, hi, strict=True))))
    return sorted(found)


def get_search_box(name, source):
    destination = HERE / f"{name}_search.npy"
    if destination.is_file():
        return np.load(destination, allow_pickle=False)
    volume = Volume(source, HERE / f"{name}_chunks", workers=12)
    box = volume.read(ORIGIN, ORIGIN + SEARCH_SHAPE)
    np.save(destination, box)
    return box


def main():
    guide = get_search_box("m7_l2", M7)
    source_ct = get_search_box("ct_l2", HI + "/2")
    heights, x0 = trace(guide)
    z_here, _, x_here = SEED
    rez = np.arange(NATIVE_SIZE) / 4 + z_here - NATIVE_SIZE / 8
    rex = np.arange(NATIVE_SIZE) / 4 + x_here - NATIVE_SIZE / 8
    rz, rx = np.meshgrid(rez, rex, indexing="ij")
    ry = map_coordinates(heights, [rz, rx - x0], order=1)
    coarse = np.stack((rz, ry, rx), axis=-1)
    points = ((coarse + ORIGIN) * 4 + 1.5).astype(np.float32)
    dy_dz, dy_dx = np.gradient(points[..., 1])
    normals = np.stack((-dy_dz, np.ones_like(dy_dz), -dy_dx), axis=-1)
    normals /= np.linalg.norm(normals, axis=-1, keepdims=True)
    support = np.maximum.reduce([
        map_coordinates(guide, [rz, ry + offset, rx], order=0) for offset in (-2, -1, 0, 1, 2)
    ]) >= 128
    support &= map_coordinates(source_ct, [rz, ry, rx], order=1) >= 28
    valid = support & (np.abs(dy_dz) < 0.9) & (np.abs(dy_dx) < 0.9)
    chunks = needed_chunks(points, normals, valid, 128)
    payload = len(chunks) * 128**3
    facts = {
        "scroll": "PHerc. 0846A", "purpose": "high-resolution physics feasibility check",
        "scan": "20260319102732", "voxel_um": 2.403, "axes": "ZYX",
        "geometry_prediction": M7, "ct": HI + "/0",
        "geometry_volume_origin_zyx": ORIGIN.tolist(),
        "geometry_search_box_shape_zyx": SEARCH_SHAPE.tolist(),
        "seed_geometry_zyx": (SEED + ORIGIN).tolist(),
        "coordinate_conversion": "Native centers = 4 * geometry indices + 1.5, per block averaging assumption",
        "native_center_zyx": points[NATIVE_SIZE // 2, NATIVE_SIZE // 2].tolist(),
        "shape_zyx": [len(NATIVE_OFFSETS), NATIVE_SIZE, NATIVE_SIZE],
        "normal_offsets": list(map(float, NATIVE_OFFSETS)),
        "supported_fraction": float(support.mean()), "valid_fraction": float(valid.mean()),
        "native_ct_chunk_keys": ["/".join(map(str, entry)) for entry in chunks],
        "estimated_native_ct_payload_bytes": payload,
    }
    print(json.dumps({k: v for k, v in facts.items() if k != "native_ct_chunk_keys"}), flush=True)
    if payload > 330 * 1024**2 or valid.mean() < 0.68:
        raise ValueError("Render exceeds compact feasibility bounds")
    volume = Volume(HI + "/0", HERE / "native_chunks", workers=12)
    stack = render(volume, points, normals, valid, NATIVE_OFFSETS)
    save = HERE / "native_patch"
    save.mkdir(exist_ok=True)
    np.save(save / "ct.npy", stack)
    np.save(save / "valid.npy", valid)
    np.savez_compressed(save / "surface_geometry.npz", points_zyx=points, normals_zyx=normals)
    facts["native_ct_chunks_fetched"] = len(list((HERE / "native_chunks").iterdir()))
    (save / "provenance.json").write_text(json.dumps(facts, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
