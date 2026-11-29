"""Independently score the saved held-out and published-reading controls."""
from hashlib import file_digest
import json
from pathlib import Path

import numpy as np
from sklearn.metrics import average_precision_score, roc_auc_score
import tifffile


HERE = Path(__file__).resolve().parent
WORK = HERE.parents[1]
PILOT = WORK / "scroll_pilot"
CLAIM = HERE.parent / "claim_0306b"
ISOTROPIC = HERE / "w00_isotropic"


def sha(path):
    with path.open("rb") as file:
        return file_digest(file, "sha256").hexdigest()


def read_data(folder):
    label = np.load(folder / "ink.npy", allow_pickle=False).astype(bool)
    valid = np.load(folder / "valid.npy", allow_pickle=False).astype(bool)
    assert np.count_nonzero(label & ~valid) == 0
    return label, valid


def score(label, valid, path):
    values = (np.load(path, allow_pickle=False) if path.suffix == ".npy" else tifffile.imread(path))
    assert values.shape == label.shape == valid.shape
    truth, response = label[valid], values[valid]
    return {
        "path": str(path.relative_to(WORK.parent)),
        "sha256": sha(path),
        "n_pixels": int(valid.sum()),
        "positive_fraction": float(truth.mean()),
        "average_precision": float(average_precision_score(truth, response)),
        "roc_auc": float(roc_auc_score(truth, response)),
    }


def letter_areas():
    info = json.loads((CLAIM / "provenance.json").read_text(encoding="utf-8"))
    y0, x0, y1, x1 = info["source_crop_yxyx"]
    sidecar = json.loads((CLAIM / "PHerc0306B_20250521133212_w074own_touchup_V5Rc.json").read_text())
    placement = sidecar["image_px"]
    mm = sidecar["voxel_size_um"] / 1000
    x = np.rint(np.arange(x0, x1) + placement["map_left"] - (sidecar["context_mm"]["u0"] + 36) / mm)
    y = np.rint(-np.arange(y0, y1) + placement["map_top"] + placement["map_h"] - 1
                + (sidecar["context_mm"]["v0"] + 21) / mm)
    letters = json.loads((CLAIM / "letter_dimensions.json").read_text(encoding="utf-8"))["letters"]
    for item in letters:
        if item["line"] != 1 or item["position_in_line"] not in [1, 3]:
            continue
        kx, ky, dx, dy = (item[f"{f}_px"] for f in "xywh")
        yield f"line1_position{item['position_in_line']}", (((y >= ky-55) & (y < ky+dy+55))[:, None]
                                                           & ((x >= kx-18) & (x < kx+dx+18))[None, :])


def main():
    label, valid = read_data(ISOTROPIC)
    p = PILOT / "known_official"
    w00 = {name: score(label, valid, p / f"seed42_{name}.tif")
           for name in ("isotropic_+0", "isotropic_+0_reverse", "native_+0", "native_+0_reverse")}
    label, valid = read_data(CLAIM)
    areas = list(letter_areas())
    assert not (areas[0][1] & areas[1][1]).any()
    assert not (valid & ~(areas[0][1] | areas[1][1])).any()
    p = PILOT / "positive_predictions/claim_0306b"
    maps = {
        "ReaderV3": p / "reader-v3_original_+0.tif",
        "seed42": p / "seed42_original_+0.tif",
        "Studio": PILOT / "studio_pass/claim0306b_+0_forward.npy",
    }
    claim = {
        key: {
            "joint": score(label, valid, path),
            **{name: score(label, valid & area, path) for name, area in areas},
        } for key, path in maps.items()
    }
    hashes = {
        str(path.relative_to(WORK.parent)): sha(path)
        for root in (ISOTROPIC, CLAIM)
        for path in [root / name for name in ("ct.npy", "ink.npy", "valid.npy")]
    }
    doc = json.loads((CLAIM / "provenance.json").read_text(encoding="utf-8"))
    assert hashes[str((CLAIM / "ct.npy").relative_to(WORK.parent))] == doc["ct_sha256"]
    (HERE / "control_verification.json").write_text(json.dumps({
        "source_artifact_sha256": hashes, "w00": w00, "claim_0306b": claim,
    }, indent=2) + "\n")
    for key, val in w00.items():
        print(key, round(val["average_precision"], 5))
    for method, values in claim.items():
        print(method, {part: (data["n_pixels"], round(data["average_precision"], 5)) for part, data in values.items()})


if __name__ == "__main__":
    main()
