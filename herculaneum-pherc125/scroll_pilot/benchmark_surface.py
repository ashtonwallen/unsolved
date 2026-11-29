"""Measure recovery from known depth errors introduced into a real CT render."""

import argparse
import json
from pathlib import Path

import numpy as np

from refine_surface import best_reference, block_profiles, estimate_offsets, resample_depth


def planned_error(shape, pattern):
    y, x = np.ogrid[:shape[0], :shape[1]]
    u, v = (x + 0.5) / shape[1], (y + 0.5) / shape[0]
    transition = np.clip((u - 0.22) / 0.20, 0, 1)
    transition = transition**2 * (3 - 2 * transition)
    if pattern == "waves":
        field = 1.65 * np.sin(2 * np.pi * v) + 0.45 * np.cos(2 * np.pi * u)
    else:
        field = 1.8 * np.sin(2 * np.pi * (0.67 * u + 0.75 * v))
    return np.clip(field * transition, -2, 2).astype(np.float32)


def crop_metrics(value, valid):
    selected = value[valid]
    return {"mean_abs": float(np.abs(selected).mean()),
            "rms": float(np.sqrt((selected**2).mean())),
            "within_half_voxel": float((np.abs(selected) <= 0.5).mean())}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--pattern", choices=["waves", "diagonal"], default="waves")
    parser.add_argument("--valid", type=Path, help="Optional binary 2D mask with usable surfaces")
    parser.add_argument("--keep-stacks", action="store_true")
    args = parser.parse_args()
    raw = np.load(args.source, mmap_mode="r", allow_pickle=False)
    args.output.mkdir(parents=True, exist_ok=True)
    block = 24
    profiles = block_profiles(raw, block)
    trusted = np.zeros(profiles.shape[1:], dtype=bool)
    trusted[:, :max(1, raw.shape[2] // (5 * block))] = True
    reference = best_reference(profiles, len(raw) // 2, 5, trusted)
    injected = planned_error(raw.shape[1:], args.pattern)
    shifted = resample_depth(raw, injected)
    local_offset, global_offset, _ = estimate_offsets(shifted, reference, block=block)
    valid = np.broadcast_to(np.arange(raw.shape[2]) >= raw.shape[2] * 0.26, injected.shape).copy()
    center = len(raw) // 2
    valid &= np.ptp(raw[center-3:center+4], axis=0) > 0
    if args.valid:
        valid &= np.load(args.valid, allow_pickle=False).astype(bool)
    residuals = {"no correction": injected, "global correction": injected + global_offset,
                 "local correction": injected + local_offset}
    metrics = {key: crop_metrics(residual, valid) for key, residual in residuals.items()}
    metrics["global_offset"] = global_offset
    metrics["evaluated_pixels"] = int(valid.sum())
    metrics["source"] = str(args.source)
    metrics["pattern"] = args.pattern
    (args.output / "metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    np.savez_compressed(args.output / "offsets.npz", injected=injected, local_offset=local_offset,
                        global_offset=global_offset, valid=valid)
    if args.keep_stacks:
        np.save(args.output / "shifted.npy", shifted)
        np.save(args.output / "global.npy", resample_depth(shifted, global_offset))
        np.save(args.output / "local.npy", resample_depth(shifted, local_offset))
    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()
