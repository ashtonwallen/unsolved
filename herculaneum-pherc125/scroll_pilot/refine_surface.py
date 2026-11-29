"""Refine small depth errors in a rendered papyrus surface stack (depth, y, x)."""

import argparse
from pathlib import Path

import numpy as np
from scipy.ndimage import map_coordinates


def block_profiles(stack, block):
    _, height, width = stack.shape
    pad_y, pad_x = -height % block, -width % block
    planes = []
    for plane in stack:
        padded = np.pad(plane, ((0, pad_y), (0, pad_x)), mode="edge")
        means = padded.reshape((height + pad_y) // block, block,
                               (width + pad_x) // block, block).mean(axis=(1, 3))
        planes.append(means)
    return np.stack(planes).astype(np.float32)


def normalized_profiles(profiles):
    centered = profiles - profiles.mean(axis=0, keepdims=True)
    contrast = np.linalg.norm(centered, axis=0, keepdims=True)
    return centered / np.maximum(contrast, 1e-6), contrast[0]


def best_reference(profiles, center, half_window, trusted=None):
    core = profiles[center-half_window:center+half_window+1]
    normalized, contrast = normalized_profiles(core)
    valid = contrast > np.percentile(contrast, 25)
    if trusted is not None:
        valid &= trusted
    if not valid.any():
        raise ValueError("The reference region has no usable depth contrast.")
    median = np.median(normalized[:, valid], axis=1)
    reference, contrast = normalized_profiles(median)
    if contrast < 0.10:
        raise ValueError("The reference region does not share a consistent depth profile.")
    return reference


def geometry_cost(profiles, reference, center, radius, half_window):
    offsets = np.arange(-radius, radius + 0.25, 0.5, dtype=np.float32)
    depths = np.arange(center - half_window, center + half_window + 1)
    costs = []
    for offset in offsets:
        at = depths + offset
        lower = np.floor(at).astype(int)
        frac = (at - lower)[:, None, None]
        upper = np.minimum(lower + 1, profiles.shape[0] - 1)
        shifted = (1 - frac) * profiles[lower] + frac * profiles[upper]
        normalized, contrast = normalized_profiles(shifted)
        mismatch = 1 - np.einsum("dij,d->ij", normalized, reference)
        # Low-contrast patches have weaker evidence for moving the surface.
        weights = np.clip(contrast / max(np.median(contrast), 1e-6), 0, 1)
        costs.append(weights * mismatch + 0.025 * np.abs(offset))
    return offsets, np.stack(costs)


def smooth_offsets(offsets, costs, smoothness):
    selected = offsets[costs.argmin(axis=0)]
    iy, ix = np.indices(selected.shape)
    for _ in range(8):
        previous = selected.copy()
        for parity in (0, 1):
            padded = np.pad(selected, 1, mode="edge")
            neighbours = (padded[:-2, 1:-1], padded[2:, 1:-1],
                          padded[1:-1, :-2], padded[1:-1, 2:])
            votes = costs.copy()
            for neighbour in neighbours:
                votes += smoothness * np.abs(offsets[:, None, None] - neighbour)
            region = (ix + iy) % 2 == parity
            selected[region] = offsets[votes.argmin(axis=0)][region]
        if np.array_equal(selected, previous):
            break
    return selected


def upsample_offsets(selected, shape, block):
    rows, cols = np.ogrid[:shape[0], :shape[1]]
    coordinates = np.broadcast_arrays((rows + 0.5) / block - 0.5,
                                      (cols + 0.5) / block - 0.5)
    return map_coordinates(selected, np.asarray(coordinates), order=1, mode="nearest")


def estimate_offsets(stack, reference=None, *, block=24, radius=2, half_window=5, smoothness=0.05):
    if stack.ndim != 3 or min(stack.shape) == 0:
        raise ValueError("Expected a nonempty (depth, y, x) rendered CT stack.")
    if block < 1 or radius < 1 or half_window < 1:
        raise ValueError("Block size, correction radius and profile width must be positive.")
    center = stack.shape[0] // 2
    if center - half_window - radius < 0 or center + half_window + radius >= stack.shape[0]:
        raise ValueError("The rendered stack has too few depth slices for these settings.")
    profiles = block_profiles(stack, block)
    if reference is None:
        reference = best_reference(profiles, center, half_window)
    offsets, costs = geometry_cost(profiles, reference, center, radius, half_window)
    selected = smooth_offsets(offsets, costs, smoothness)
    global_offset = float(offsets[np.argmin(costs.mean(axis=(1, 2)))])
    return upsample_offsets(selected, stack.shape[1:], block), global_offset, reference


def resample_depth(stack, offsets):
    """Apply bounded normal displacements while preserving shape and dtype."""
    limited = np.broadcast_to(offsets, stack.shape[1:])
    y, x = np.ogrid[:stack.shape[1], :stack.shape[2]]
    output = np.empty_like(stack)
    for index in range(len(stack)):
        at = np.clip(index + limited, 0, len(stack) - 1)
        lo = np.floor(at).astype(np.intp)
        hi = np.minimum(lo + 1, len(stack) - 1)
        frac = at - lo
        values = (1 - frac) * stack[lo, y, x] + frac * stack[hi, y, x]
        output[index] = np.rint(values) if np.issubdtype(output.dtype, np.integer) else values
    return output


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stack", type=Path, help="Rendered depth×height×width .npy file")
    parser.add_argument("output", type=Path, help="Corrected .npy file")
    parser.add_argument("--offset-map", type=Path, help="Optional depth-offset map in voxels")
    parser.add_argument("--reference", type=Path, help="Optional normalized depth profile .npy file")
    parser.add_argument("--radius", type=int, default=2, help="Maximum correction in voxels")
    parser.add_argument("--block", type=int, default=24, help="Profile averaging window in rendered pixels")
    args = parser.parse_args()
    stack = np.load(args.stack, mmap_mode="r", allow_pickle=False)
    reference = np.load(args.reference, allow_pickle=False) if args.reference else None
    offsets, global_offset, _ = estimate_offsets(stack, reference, block=args.block, radius=args.radius)
    np.save(args.output, resample_depth(stack, offsets))
    if args.offset_map:
        np.save(args.offset_map, offsets)
    print(f"Global depth correction {global_offset:+.2f} voxels. "
          f"Local range {offsets.min():+.2f} to {offsets.max():+.2f} voxels.")


if __name__ == "__main__":
    main()
