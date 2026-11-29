"""Cross-check shortlisted scroll patches with the PHerc. 211 Studio model."""

import argparse
from pathlib import Path
import sys

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE / "studio"))
from inference import load_model, predict  # noqa: E402


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("samples", nargs="+", metavar="NAME=PATH")
    parser.add_argument("--offset", type=int, default=0)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    model = load_model(HERE / "studio/studio-ema.safetensors", "cuda")
    for sample in args.samples:
        name, path = sample.split("=", 1)
        raw = np.load(path, mmap_mode="r", allow_pickle=False)
        center = raw.shape[0] // 2 + args.offset
        if center - 8 < 0 or center + 8 > raw.shape[0]:
            raise ValueError(f"{path} has too few slices for this offset")
        selected = raw[center-8:center+8]
        for direction in ("forward", "reverse"):
            output = args.output / f"{name}_{args.offset:+d}_{direction}.npy"
            if output.exists():
                continue
            temporary = output.with_suffix(".part.npy")
            print(f"Studio cross-check {name} {direction}", flush=True)
            view = selected if direction == "forward" else selected[::-1]
            image = predict(model, view, temporary, stride=64, blend="hann")
            if not np.isfinite(image).all() or float(image.max()) == float(image.min()):
                raise ValueError(f"Invalid output for {name}")
            del image
            temporary.replace(output)
            print(f"Wrote {output.name}", flush=True)


if __name__ == "__main__":
    main()
