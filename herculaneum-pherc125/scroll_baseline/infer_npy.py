"""Run the original Vesuvius flat ink detector on a local [depth, y, x] stack."""

import argparse
import os
from pathlib import Path
import subprocess
import sys
import tempfile

import numpy as np
import zarr


HERE = Path(__file__).resolve().parent


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stack", type=Path)
    parser.add_argument("output", type=Path, help="8-bit probability TIFF")
    parser.add_argument("--checkpoint", type=Path, default=HERE / "seed42.pth")
    parser.add_argument("--direction", choices=["forward", "reverse", "both"], default="both")
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--layer-start", type=int)
    parser.add_argument("--layer-end", type=int)
    args = parser.parse_args()
    stack = np.load(args.stack, mmap_mode="r", allow_pickle=False)
    if stack.ndim != 3 or stack.shape[0] < 16:
        raise ValueError(f"Expected at least 16 depth slices in a [depth,y,x] array, got {stack.shape}")
    if stack.dtype != np.uint8 and stack.dtype != np.float32:
        raise TypeError("Pass native uint8 values or float32 values on the same intensity scale.")
    if stack.dtype == np.float32 and not np.isfinite(stack).all():
        raise ValueError("Non-finite CT intensities are not supported.")
    override = os.environ.get("SCROLL_VILLA_SRC")
    upstream = [Path(override)] if override else list((HERE / "vendor").glob("villa-6847063*/vesuvius/src"))
    if len(upstream) != 1:
        raise RuntimeError(f"Expected exactly one pinned Villa source copy in {HERE / 'vendor'}")
    env = os.environ.copy()
    env["PYTHONPATH"] = os.pathsep.join(filter(None, (str(upstream[0]), env.get("PYTHONPATH"))))
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    output = args.output.resolve()
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="scroll-ink-") as temp:
        input_path = Path(temp) / "input.zarr"
        input_array = zarr.open_array(
            input_path,
            mode="w",
            shape=stack.shape,
            chunks=(stack.shape[0], 128, 128),
            zarr_format=2,
            dtype=stack.dtype,
        )
        input_array[:] = stack
        command = [
            sys.executable, "-m", "vesuvius.ink_detection.inference.infer",
            str(input_path), str(args.checkpoint.resolve()), str(output),
            "--batch-size", str(args.batch_size),
            "--num-workers", "0",
            "--no-compile",
            "--overlap", "0.5",
            "--blend-mode", "hann",
            "--direction", args.direction,
        ]
        for option, value in (("--layer-start", args.layer_start), ("--layer-end", args.layer_end)):
            if value is not None:
                command += [option, str(value)]
        subprocess.run(command, check=True, env=env)


if __name__ == "__main__":
    main()
