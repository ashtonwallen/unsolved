"""Run the official 2 µm ResNet-152 on a separate high-resolution research render."""

import argparse
from contextlib import nullcontext
import logging
from pathlib import Path
import sys

import numpy as np
import torch
import torch.nn.functional as F


VENDOR = Path(__file__).resolve().parent / "canonical2um"
sys.path.insert(0, str(VENDOR))
from model_resnet3d_3d_decoder import load_model


TILE = 256
DEPTH = 62


def starts(length, stride):
    return sorted(set([*range(0, length - TILE + 1, stride), length - TILE]))


@torch.inference_mode()
def predict(model, stack, device, stride, blend):
    _, height, width = stack.shape
    coordinates = np.arange(TILE, dtype=np.float32) - (TILE - 1) / 2
    weights_1d = (np.exp(-0.5 * (coordinates / (TILE / 2.5))**2)
                  if blend == "gaussian" else np.cos(np.pi * coordinates / TILE)**2)
    kernel = weights_1d[:, None] * weights_1d[None, :]
    total = np.zeros((height, width), np.float32)
    weights = np.zeros_like(total)
    for row in starts(height, stride):
        for col in starts(width, stride):
            region = np.s_[row:row + TILE, col:col + TILE]
            chunk = np.asarray(stack[(slice(None), *region)])
            valid = np.any(chunk != 0, axis=0)
            if not valid.any():
                continue
            normalized = np.clip(chunk, 0, 200).astype(np.float32) / 255
            inputs = torch.from_numpy(normalized[None, None]).to(device)
            amp = torch.autocast("cuda") if device.type == "cuda" else nullcontext()
            with amp:
                probability = model.forward(inputs).sigmoid()
            probability = F.interpolate(probability.float(), size=(TILE, TILE),
                                        mode="bilinear", align_corners=False)[0, 0].cpu().numpy()
            weights[region] += kernel * valid
            total[region] += probability * kernel * valid
        print(f"Rendered row {row + TILE}/{height}", flush=True)
    return np.divide(total, weights, out=np.zeros_like(total), where=weights > 0)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stack", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--stride", type=int, default=128)
    parser.add_argument("--blend", choices=["gaussian", "hann"], default="gaussian")
    parser.add_argument("--device", choices=["cuda", "cpu"], default="cuda")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO)
    source = np.load(args.stack, mmap_mode="r", allow_pickle=False)
    if source.ndim != 3 or source.shape[0] < DEPTH or min(source.shape[1:]) < TILE or source.dtype != np.uint8:
        raise ValueError("Expected a uint8 depth×row×column stack of at least 62×256×256.")
    if not 1 <= args.stride <= TILE:
        raise ValueError("Stride must be between 1 and 256.")
    center = (source.shape[0] - DEPTH) // 2
    stack = source[center:center+DEPTH]
    args.output.mkdir(exist_ok=True, parents=True)
    device = torch.device(args.device)
    model = load_model(str(VENDOR / "r152_3ddec_v2_l5_epoch13.ckpt"), device, num_frames=DEPTH)
    for direction in ("forward", "reverse"):
        output = args.output / f"canonical2um_{direction}.npy"
        if output.is_file():
            continue
        print(f"Running {direction} on source planes {center}–{center + DEPTH - 1}", flush=True)
        image = predict(model, stack if direction == "forward" else stack[::-1], device, args.stride, args.blend)
        if not np.isfinite(image).all() or float(np.ptp(image)) == 0:
            raise ValueError(f"Invalid inference in {direction} direction.")
        temporary = output.with_suffix(".part.npy")
        np.save(temporary, image)
        temporary.replace(output)


if __name__ == "__main__":
    main()
