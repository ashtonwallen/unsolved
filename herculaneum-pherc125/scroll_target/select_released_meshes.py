"""Select geometrically promising PHerc. 125 windings across axial positions."""

import argparse
import csv
import json
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import requests

from render_released_meshes import RELEASE


BASE = f"https://raw.githubusercontent.com/pscamillo/vesuvius-eligible-meshes/{RELEASE}"


def download(url, destination):
    if destination.is_file():
        return
    response = requests.get(url, timeout=35)
    response.raise_for_status()
    temporary = destination.with_suffix(destination.suffix + ".download")
    temporary.write_bytes(response.content)
    temporary.replace(destination)


def selection(index, exclusions, count):
    with index.open(newline="", encoding="utf-8") as handle:
        rows = [row for row in csv.DictReader(handle) if row["scroll"] == "PHerc0125"
                and row["on_sheet_raw"] and float(row["on_sheet_2snaps"]) >= 0.70]
    rows.sort(key=lambda row: (0.6 * float(row["on_sheet_raw"])
                              + 0.4 * float(row["on_sheet_2snaps"])), reverse=True)
    groups = defaultdict(list)
    blocked = set(exclusions)
    explored_z = {name.split("_", maxsplit=1)[0][1:] for name in exclusions}
    for row in rows:
        if Path(row["path"]).name not in blocked:
            groups[row["window_z"]].append(row)
    fresh = [group[0] for z, group in groups.items() if z not in explored_z]
    chosen = {row["path"] for row in fresh}
    remaining = [row for group in groups.values() for row in group if row["path"] not in chosen]
    remaining.sort(key=lambda row: (0.6 * float(row["on_sheet_raw"])
                                   + 0.4 * float(row["on_sheet_2snaps"])), reverse=True)
    return (fresh + remaining)[:count]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("assets", type=Path)
    parser.add_argument("manifest", type=Path)
    parser.add_argument("--exclude-existing", action="store_true")
    parser.add_argument("--count", type=int, default=18)
    args = parser.parse_args()
    args.assets.mkdir(parents=True, exist_ok=True)
    index = args.assets / "index.csv"
    download(f"{BASE}/data/index.csv", index)
    if args.manifest.is_file():
        rows = json.loads(args.manifest.read_text(encoding="utf-8"))["rows"]
    else:
        exclusions = [folder.name for folder in args.assets.glob("z*") if folder.is_dir()] if args.exclude_existing else []
        rows = selection(index, exclusions, args.count)
        manifest = {"release_commit": RELEASE, "source_index": f"{BASE}/data/index.csv", "rows": rows}
        args.manifest.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    with ThreadPoolExecutor(max_workers=8) as pool:
        for row in rows:
            folder = args.assets / Path(row["path"]).name
            folder.mkdir(exist_ok=True)
            files = [pool.submit(download, f"{BASE}/{row['path']}/{name}", folder / name)
                     for name in ("meta.json", "x.tif", "y.tif", "z.tif")]
            for future in files:
                future.result()
            print(folder.name, flush=True)


if __name__ == "__main__":
    main()
