"""Run the pinned Vesuvius detector on the released PHerc. 125 winding windows."""

import argparse
from dataclasses import replace
import logging
import os
from pathlib import Path
import sys
import tempfile

import numpy as np
import torch
import zarr


HERE = Path(__file__).resolve().parent
WORK = HERE.parent
VENDOR = HERE / "vendor/villa-6847063/vesuvius/src"
sys.path.insert(0, os.environ.get("SCROLL_VILLA_SRC", str(VENDOR)))
from vesuvius.ink_detection.inference import infer


def ready(destination):
    return destination.exists() and destination.with_stem(destination.stem + "_reverse").exists()


def predict(args, configured, device, volumes):
    for source, destination, offsets in volumes:
        jobs = [(offset, destination.with_stem(f"{destination.stem}_{offset:+d}")) for offset in offsets]
        jobs = [(offset, path) for offset, path in jobs if not ready(path)]
        if not jobs:
            continue
        stack = np.load(source, mmap_mode="r", allow_pickle=False)
        destination.parent.mkdir(exist_ok=True, parents=True)
        with tempfile.TemporaryDirectory(prefix="scroll-release-") as directory:
            input_path = Path(directory) / "input.zarr"
            array = zarr.open_array(input_path, mode="w", shape=stack.shape, dtype=stack.dtype,
                                    chunks=(stack.shape[0], 128, 128), zarr_format=2)
            array[:] = stack
            for offset, output_path in jobs:
                center = stack.shape[0] // 2 + offset
                args.layer_start, args.layer_end = center - 8, center + 9
                for direction in ("forward", "reverse"):
                    output = infer.resolve_single_output_path(output_path, direction=direction,
                                                              requested_direction="both")
                    if not output.exists():
                        infer.infer_single_zarr(args=args, input_zarr=input_path, configured_model=configured,
                                               device=device, output_tiff=output, layer_direction=direction)
                print(f"Completed {source.parent.name}/{output_path.name}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", choices=["seed42", "reader-v3"], required=True)
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--treatment", nargs="+",
                        choices=["original", "corrected", "cubic_positions", "smooth", "gaussian"],
                        default=["corrected"])
    parser.add_argument("--offsets", nargs="+", type=int, default=[0])
    parser.add_argument("--windows", type=Path, default=WORK / "scroll_target/release_windows")
    parser.add_argument("--out", type=Path, default=WORK / "scroll_pilot/release_predictions")
    parser.add_argument("--pattern", action="append", help="Match a window folder. Repeat to select several.")
    parser.add_argument("--stack-name", default=None, help="Override original.npy / corrected.npy file names")
    args = parser.parse_args()
    volumes = []
    manifests = {manifest for pattern in (args.pattern or ["*"])
                 for manifest in args.windows.glob(f"{pattern}/provenance.json")}
    for manifest in sorted(manifests):
        folder = manifest.parent
        for variant in args.treatment:
            source = folder / (args.stack_name or f"{variant}.npy")
            output = args.out / folder.name / f"{args.model}_{variant}.tif"
            if source.exists():
                volumes.append((source, output, args.offsets))
    if not volumes:
        raise SystemExit("No finished renders match these options.")
    if all(ready(path.with_stem(f"{path.stem}_{offset:+d}"))
           for _, path, offsets in volumes for offset in offsets):
        return

    logging.basicConfig(level=logging.INFO, format="[%(asctime)s] %(levelname)s %(message)s")
    torch.set_float32_matmul_precision("high")
    checkpoint = Path(os.environ.get("SCROLL_MODEL_CACHE", HERE)) / f"{args.model}.pth"
    options = infer.parse_args([
        str(volumes[0][0]), str(checkpoint), str(volumes[0][1]), "--no-compile", "--num-workers", "0",
        "--overlap", "0.5", "--blend-mode", "hann", "--batch-size", str(args.batch_size), "--direction", "both",
    ])
    configured = infer.configure_model(options)
    model, device = infer.prepare_model_for_inference(configured.model, gpu_ids=options.gpu_ids,
                                                      compile_model=False, compile_mode=options.compile_mode)
    predict(options, replace(configured, model=model), device, volumes)


if __name__ == "__main__":
    main()
