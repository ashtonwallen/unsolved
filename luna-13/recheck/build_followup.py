"""Build and validate the follow-up reproducibility archive."""

import json
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile


HERE = Path(__file__).resolve().parent
WORK = HERE.parent
OUTPUT = WORK.parent / "outputs" / "luna13-follow-up.zip"


def main():
    files = {
        "README.md": HERE / "README.md",
        "orbital_tiles.py": WORK / "orbital_tiles.py",
        "crater_scan.py": WORK / "crater_scan.py",
        "qm-survey.json": WORK / "qm-survey.json",
        "sources/quickmap-resolution-audit.json": WORK / "ohrc/quickmap-resolution-audit.json",
        "sources/quickmap-footprints.geojson": WORK / "ohrc/qm-check50.geojson",
        "sources/horizons-solar.txt": WORK / "landmarks/horizons-solar.txt",
    }
    for script in ("audit_footprints", "fetch_controls", "hardware_screen", "heldout_flag"):
        files[f"recheck/{script}.py"] = HERE / f"{script}.py"
    for name in ("a11", "a12", "s5"):
        for kind in ("footprints", "cutouts"):
            source = HERE / f"{name}-{kind}.json"
            files[f"recheck/{source.name}"] = source
    for name in ("a11", "a12", "s5", "luna13-core"):
        for suffix in ("joint.csv", "bright.csv", "shadow.csv", "scores.json", "plates.png"):
            source = HERE / f"{name}-{suffix}"
            files[f"recheck/{source.name}"] = source
    for filename in ("heldout-flag.json", "heldout-flag-independent-plates.png", "heldout-flag-training-plates.png"):
        files[f"recheck/{filename}"] = HERE / filename
    missing = [str(path) for path in files.values() if not path.is_file()]
    if missing:
        raise FileNotFoundError("\n".join(missing))

    OUTPUT.parent.mkdir(exist_ok=True)
    with ZipFile(OUTPUT, "w", compression=ZIP_DEFLATED) as package:
        for archive_path, path in files.items():
            package.write(path, archive_path)
    with ZipFile(OUTPUT) as package:
        if package.testzip() is not None or set(package.namelist()) != set(files):
            raise RuntimeError("Archive verification failed")
        actual_ranks = [
            json.loads(package.read(f"recheck/{name}-scores.json"))["joint"]["rank"]
            for name in ("a11", "a12", "s5")
        ]
        assert actual_ranks == [12417, 3649, 4951]
        holdout = json.loads(package.read("recheck/heldout-flag.json"))
        assert len(holdout["independent_registered"]) == 5
        print(f"{OUTPUT} | {len(files)} files | {OUTPUT.stat().st_size:,} bytes")


if __name__ == "__main__":
    main()
