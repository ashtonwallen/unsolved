"""Attempt a wider PHerc.846A high-res context strip around the feasibility seed."""

import json

import numpy as np
from scipy.ndimage import gaussian_filter, map_coordinates

from preview import HERE, HI, M7
from trace_patch import ORIGIN as ORIGINAL_ORIGIN
from trace_patch import Volume, get_search_box, half_path, render, needed_chunks, trace


ORIGIN = np.array([1370, 3100, 3300])
BOX_SIZE = np.array([300, 260, 505])
SEED = np.array([1520, 3245, 3550])
MAX_YX_SLOPE = 0.65
OFFSETS = np.arange(-32, 33, dtype=np.float32)
WIDTH, HEIGHT = 1728, 768


def block(name, source):
    path = HERE / f"{name}_wide.npy"
    if path.exists():
        return np.load(path, allow_pickle=False)
    reader = Volume(source, HERE / f"{name}_chunks", workers=12)
    output = reader.read(ORIGIN, ORIGIN + BOX_SIZE)
    np.save(path, output)
    return output


def widen_trace(guide, center_row, guide_height):
    """Extend the original fixed sheet outwards in X, using a prior along Z."""
    earlier, old_start = trace(get_search_box("m7_l2", M7))
    start = int(old_start + ORIGINAL_ORIGIN[2] - ORIGIN[2])
    end = start + earlier.shape[1]
    min_depth = guide_height - 54
    band = np.moveaxis(guide, 1, 2)[:, :, min_depth:guide_height + 55]
    likelihood = gaussian_filter(band.astype(np.float32) / 255, (1.4, 1.6, 1.4))
    left = np.empty((len(earlier), start), dtype=np.float32)
    right = np.empty((len(earlier), guide.shape[2] - end), dtype=np.float32)
    for disp, farthest in ((1, len(earlier)), (-1, -1)):
        for iz in range(center_row, farthest, disp):
            old = iz - disp
            left_prior = None if iz == center_row else np.r_[earlier[iz, 0] - min_depth, left[old, ::-1]]
            right_prior = None if iz == center_row else np.r_[earlier[iz, -1] - min_depth, right[old]]
            left[iz] = half_path(likelihood[iz, start::-1], earlier[iz, 0] - min_depth, left_prior)[1:][::-1]
            right[iz] = half_path(likelihood[iz, end - 1:], earlier[iz, -1] - min_depth, right_prior)[1:]
    combined = np.concatenate((left + min_depth, earlier, right + min_depth), axis=1)
    smoothed = gaussian_filter(combined, 1.6)
    smoothed[:, start:end] = earlier
    return smoothed


def main():
    guide = block("m7_l2", M7)
    ct = block("ct_l2", HI + "/2")
    z0, y0, x0 = SEED - ORIGIN
    height_field = widen_trace(guide, z0, y0)
    z, x = np.meshgrid(z0 + (np.arange(HEIGHT) - HEIGHT // 2) / 4.0,
                       x0 + (np.arange(WIDTH) - WIDTH // 2) / 4.0, indexing="ij")
    y = map_coordinates(height_field, [z, x], order=1)
    coarse = np.stack((z, y, x), axis=-1)
    points = ((coarse + ORIGIN) * 4 + 1.5).astype(np.float32)
    dy_dz, dy_dx = np.gradient(points[..., 1])
    normals = np.stack((-dy_dz, np.ones_like(dy_dz), -dy_dx), axis=-1)
    normals /= np.linalg.norm(normals, axis=-1, keepdims=True)
    support = np.maximum.reduce([map_coordinates(guide, [z, y + off, x], order=0)
                                 for off in (-2, -1, 0, 1, 2)]) >= 128
    support &= map_coordinates(ct, [z, y, x], order=1) >= 28
    valid = support & (np.abs(dy_dz) < MAX_YX_SLOPE) & (np.abs(dy_dx) < MAX_YX_SLOPE)
    prev = HERE / "native_patch"
    with np.load(prev / "surface_geometry.npz", allow_pickle=False) as archive:
        previous = archive["points_zyx"]
        h0, w0 = previous.shape[:2]
        old_rows = slice(h0 // 2 - HEIGHT // 2, h0 // 2 + HEIGHT // 2)
        old_cols = slice(WIDTH // 2 - w0 // 2, WIDTH // 2 + w0 // 2)
        height_change = np.abs(points[:, old_cols, 1] - previous[old_rows, :, 1])
    keys = needed_chunks(points, normals, valid, 128, max_offset=32)
    cache = HERE / "native_chunks"
    chunk_keys = ["/".join(map(str, key)) for key in keys]
    new_keys = [key for key in chunk_keys if not (cache / key.replace("/", "_")).is_file()]
    facts = {
        "scroll": "PHerc. 0846A", "purpose": "separate exploratory 2.403 µm context",
        "voxel_um": 2.403, "shape_zyx": [len(OFFSETS), HEIGHT, WIDTH],
        "projected_size_mm": [HEIGHT * 0.002403, WIDTH * 0.002403],
        "ct": f"{HI}/0", "m7_geometry": M7, "geometry_search_origin_zyx": ORIGIN.tolist(),
        "geometry_search_shape_zyx": BOX_SIZE.tolist(), "geometry_seed_zyx": SEED.tolist(),
        "normal_offsets": OFFSETS.tolist(),
        "center_native_zyx": points[HEIGHT // 2, WIDTH // 2].tolist(),
        "valid_fraction": float(valid.mean()),
        "overlap_absolute_height_change_native_voxels": np.percentile(height_change, [10, 50, 90]).tolist(),
        "native_ct_chunk_keys": chunk_keys,
        "added_ct_payload_bytes": len(new_keys) * 128**3,
    }
    output = HERE / "native_wide"
    output.mkdir(exist_ok=True)
    print(json.dumps({key: value for key, value in facts.items() if key != "native_ct_chunk_keys"}), flush=True)
    (output / "geometry_check.json").write_text(json.dumps(facts, indent=2) + "\n", encoding="utf-8")
    if valid.mean() < 0.65 or np.median(height_change) > 8 or len(new_keys) * 128 ** 3 > 250 * (1024 ** 2):
        raise ValueError("Wide strip did not pass the geometry or download guard")
    native = Volume(f"{HI}/0", cache, workers=12)
    stack = render(native, points, normals, valid, OFFSETS)
    np.save(output / "ct.npy", stack)
    np.save(output / "valid.npy", valid)
    np.savez_compressed(output / "surface_geometry.npz", points_zyx=points, normals_zyx=normals)
    (output / "provenance.json").write_text(json.dumps(facts, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote {stack.shape}", flush=True)


if __name__ == "__main__":
    main()
