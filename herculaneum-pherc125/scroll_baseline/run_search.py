"""Run the local ink-detector controls and resume completed PHerc. 125 windows."""

import argparse
import json
from pathlib import Path
import subprocess
import sys


BASE = Path(__file__).resolve().parent
WORK = BASE.parent
PILOT = WORK / "scroll_pilot"


def predict(stack, destination, checkpoint, batch_size, center_offset=0, direction="both"):
    if destination.is_file() and (direction != "both" or destination.with_stem(destination.stem + "_reverse").is_file()):
        return True
    destination.parent.mkdir(exist_ok=True, parents=True)
    print(f"Running {stack.parent.name}/{stack.name} with {checkpoint.stem}, offset {center_offset:+}", flush=True)
    command = [sys.executable, str(BASE / "infer_npy.py"), str(stack), str(destination),
               "--checkpoint", str(checkpoint), "--batch-size", str(batch_size), "--direction", direction]
    if center_offset:
        from numpy import load
        center = load(stack, mmap_mode="r", allow_pickle=False).shape[0] // 2 + center_offset
        command.extend(["--layer-start", str(center - 8), "--layer-end", str(center + 9)])
    with destination.with_suffix(".log").open("w", encoding="utf-8") as log:
        result = subprocess.run(command, stdout=log, stderr=subprocess.STDOUT, check=False)
    status = result.returncode == 0 and destination.is_file()
    print(f"{'Done' if status else 'Failed'} {destination.name}", flush=True)
    return status


def collect(mode):
    if mode == "controls":
        if (BASE / "w035_ink_rich.npy").exists():
            yield BASE / "w035_ink_rich.npy", PILOT / "known_w035", "original"
        yield WORK / "scroll_control/official_w00_holdout/ct.npy", PILOT / "known_official", "native"
        for index in (0, 1, 3, 4):
            crop = WORK / f"scroll_control/native_tile_{index:02d}/ct.npy"
            here = PILOT / f"control_{index:02d}"
            for flavor, path in [("original", crop), ("shifted", here / "shifted.npy"), ("local", here / "local.npy")]:
                if path.exists():
                    yield path, here, flavor
    elif mode == "pilots":
        for name in ("s0", "s7"):
            here = PILOT / f"target_{name}"
            raw = WORK / f"scroll_target/render_v3_{name}/surface28.npy"
            yield raw, here, "original"
            alt = here / "corrected28.npy"
            if alt.exists():
                yield alt, here, "recto_corrected"
    else:
        for manifest in sorted((WORK / "scroll_target/search_windows").glob("*/provenance.json")):
            source = manifest.parent
            yield source / "surface.npy", PILOT / "search_predictions" / source.name, "original"


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("mode", choices=["controls", "pilots", "wide"])
    ap.add_argument("--model", choices=["seed42", "reader-v3"], default="seed42")
    ap.add_argument("--batch-size", type=int, default=2)
    ap.add_argument("--offsets", type=int, nargs="+", default=[0])
    args = ap.parse_args()
    if args.mode == "wide":
        batch = [
            sys.executable, str(BASE / "run_release_search.py"),
            "--model", args.model, "--batch-size", str(args.batch_size),
            "--treatment", "original", "--stack-name", "surface.npy",
            "--windows", str(WORK / "scroll_target/search_windows"),
            "--out", str(PILOT / "search_predictions"),
            "--offsets", *map(str, args.offsets),
        ]
        if subprocess.run(batch, check=False).returncode == 0:
            return 0
        print("Retrying unfinished maps one at a time.", flush=True)
    states = {}
    for stack, folder, flavor in collect(args.mode):
        for offset in (args.offsets if flavor == "original" and args.mode != "controls" else [0]):
            name = f"{args.model}_{flavor}_{offset:+d}"
            destination = folder / f"{name}.tif"
            states[f"{folder.name}/{name}"] = predict(stack, destination, BASE / f"{args.model}.pth",
                                                        args.batch_size, offset)
    print(json.dumps(states), flush=True)
    return 0 if states and all(states.values()) else 1


if __name__ == "__main__":
    raise SystemExit(main())
