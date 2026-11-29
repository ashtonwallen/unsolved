"""Run the frozen PHerc.125 correction on independently scanned PHerc.841 tiles."""
import argparse
import json
from pathlib import Path
import sys

import numpy as np

from volume_sampling import Surface


HERE = Path(__file__).resolve().parent
WORK = HERE.parents[1]
sys.path.insert(0, str(WORK / "scroll_target"))
from render_target import Volume, render
from render_released_meshes import correct_surface


M7 = (
    "https://vesuvius-challenge-open-data.s3.us-east-1.amazonaws.com/PHerc0841/"
    "representations/predictions/surfaces/"
    "20250821151531-surface-20260413222639-surface-m7-L0-th0.2.zarr/0"
)


class LocalVolume:
    def __init__(self, upstream, points, valid, halo):
        self.shape = upstream.shape
        self.dtype = upstream.dtype
        coordinates = points[valid]
        self.low = np.maximum(0, np.floor(coordinates.min(0)).astype(int) - halo)
        self.high = np.minimum(self.shape, np.ceil(coordinates.max(0)).astype(int) + halo + 2)
        self.data = upstream.read(self.low, self.high)

    def read(self, low, high):
        if np.any(low < self.low) or np.any(high > self.high):
            raise ValueError("Local CT subvolume bound is insufficient")
        return self.data[tuple(slice(a, b) for a, b in zip(low - self.low, high - self.low, strict=True))]


def errors(values):
    return {
        "rms_voxels": float(np.sqrt(np.mean(values**2))),
        "median_signed_voxels": float(np.median(values)),
        "fraction_within_voxel": float(np.mean(np.abs(values) <= 1)),
    }


def shifts(shape, phase):
    y, x = np.ogrid[:shape[0], :shape[1]]
    u, v = (x + 0.5) / shape[1], (y + 0.5) / shape[0]
    wave = (0.75 * np.sin(2 * np.pi * v + phase) + 0.25 * np.cos(2 * np.pi * u - phase)).astype(np.float32)
    pairs = [(f"wave_{amount:g}", amount * wave) for amount in (1.2, 1.8, 2.5)]
    for value in (-2.5, -1.2, 1.2, 2.5):
        pairs.append((f"const_{value:+g}", np.full(shape, value, dtype=np.float32)))
    return pairs


def median_clip(offsets, valid):
    """Keep local deviation from the window median, capped to two voxels."""
    return np.clip(offsets - np.median(offsets[valid]), -2, 2)


def evaluate(index, surface, guide, volume, runtime_reverse):
    directory = HERE.parent / f"native_tile_{index:02d}"
    info = json.loads((directory / "metadata.json").read_text())
    row, col = info["segment_pixel_origin_yx"]
    recipe = info["source_recipe"]
    original = np.load(directory / "ct.npy")
    height, width = original.shape[1:]
    points, normals, valid = surface.points(
        np.arange(row, row + height), np.arange(col, col + width), recipe["xy_pitch_um"],
    )
    points, normals = points[..., ::-1].copy(), normals[..., ::-1].copy()
    if runtime_reverse:
        normals *= -1
    valid &= np.any(original != 0, axis=0)
    known = valid & np.load(directory / "valid.npy").astype(bool)
    known[:32] = known[-32:] = known[:, :32] = known[:, -32:] = False
    # Verify the donor sampling geometry against independent native CT values
    # before asking the m7 predictor to correct simulated errors.
    slab = LocalVolume(volume, points, valid, halo=12)
    physical_offsets = np.asarray(recipe["offsets_um"], dtype=np.float32) / recipe["z_pitch_um"]
    if runtime_reverse:
        physical_offsets = -physical_offsets[::-1]
    reproduced = render(slab, points, normals, valid, physical_offsets)
    difference = np.abs(reproduced[:, known].astype(np.float32) - original[:, known])
    check = {
        "mean_absolute_gray_difference": float(difference.mean()),
        "exact_fraction": float((difference == 0).mean()),
    }
    if check["mean_absolute_gray_difference"] > 1:
        raise ValueError(f"Tile {index} does not reproduce donor CT: {check}")
    inferred = LocalVolume(guide, points, valid, halo=12)
    null, null_facts = correct_surface(inferred, points, normals, valid)
    conservative_null = median_clip(null, valid)
    report = {"tile": index, "verified_pixels": int(known.sum()), "ct_agreement": check,
              "null_displacement": errors(null[known]), "null_m7_support": null_facts,
              "null_median_clipped": errors(conservative_null[known]), "cases": {}}
    for label, injected in shifts(valid.shape, index * 0.8):
        modified = points + normals * injected[..., None]
        correction, _ = correct_surface(inferred, modified, normals, valid)
        residual = injected + correction
        conservative_residual = injected + median_clip(correction, valid)
        report["cases"][label] = {
            "initial": errors(injected[known]),
            "corrected": errors(residual[known]),
            "corrected_relative_to_unshifted_m7": errors((residual - null)[known]),
            "median_clipped": errors(conservative_residual[known]),
            "median_clipped_relative_to_its_own_null": errors((conservative_residual - conservative_null)[known]),
        }
    print(f"Tile {index}: verified {known.sum():,} known pixels. "
          f"Null RMS {report['null_displacement']['rms_voxels']:.2f}; "
          f"median-clipped RMS {report['null_median_clipped']['rms_voxels']:.2f}", flush=True)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tiles", nargs="+", type=int, default=(0, 1, 3, 4))
    parser.add_argument("--output", type=Path, default=HERE / "m7_donor_control.json")
    args = parser.parse_args()
    info = json.loads((HERE.parent / "841_native" / "selection.json").read_text())
    base = info["geometry"]["baseline"]
    recipe = info["geometry"]["recipe"]
    source = base["source_meta"]
    donor = Surface(
        HERE / "donor_mesh", source["geometry_um"], recipe["z_pitch_um"],
        recipe["matrix"], recipe["normal_sign"], source["geometry_shape"],
    )
    volume = Volume(recipe["url"], HERE / "ct_native_chunks", workers=10)
    guide = Volume(M7, HERE / "m7_native_chunks", workers=10)
    assert np.array_equal(volume.shape, guide.shape)
    reports = []
    for index in args.tiles:
        reports.append(evaluate(index, donor, guide, volume, base["runtime_reverse"]))
        args.output.write_text(json.dumps(
            {"m7_source": M7, "results": reports}, indent=2
        ) + "\n")


if __name__ == "__main__":
    main()
