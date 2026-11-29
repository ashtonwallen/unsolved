"""Retrieve the archived SPOC light curve and target pixel file for one target."""

import argparse
import re
from pathlib import Path
from xml.etree import ElementTree

import requests


HERE = Path(__file__).resolve().parent
ARCHIVE = "https://stpubdata.s3.amazonaws.com/"


def product_keys(tic, sector):
    digits = f"{int(tic):016d}"
    group = "/".join(digits[i:i + 4] for i in range(0, 16, 4))
    prefix = f"tess/public/tid/s{sector:04d}/{group}/"
    reply = requests.get(ARCHIVE, params={"list-type": 2, "prefix": prefix}, timeout=25)
    reply.raise_for_status()
    entries = ElementTree.fromstring(reply.content).findall("{*}Contents")
    products = {}
    for entry in entries:
        key = entry.findtext("{*}Key")
        match = re.search(r"-(?:(s)_|(a_fast)-)(lc|tp)[.](fits|fits[.]gz)$", key)
        if match:
            short, fast, kind, _ = match.groups()
            cadence = short or fast
            products[cadence, kind] = key, int(entry.findtext("{*}Size"))
    return products


def download(key, size, folder):
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / key.rsplit("/", 1)[1]
    if path.exists() and path.stat().st_size == size:
        return path
    temporary = path.with_name(path.name + ".partial")
    with requests.get(ARCHIVE + key, stream=True, timeout=(10, 40)) as response:
        response.raise_for_status()
        with temporary.open("wb") as handle:
            for chunk in response.iter_content(chunk_size=1 << 20):
                handle.write(chunk)
    if temporary.stat().st_size != size:
        raise IOError(f"Wrong file size for {key}")
    temporary.replace(path)
    return path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("tic", type=int)
    parser.add_argument("sector", type=int)
    parser.add_argument("--cadence", choices=("s", "a_fast"), default="s")
    args = parser.parse_args()
    keys = product_keys(args.tic, args.sector)
    if not keys:
        raise RuntimeError(f"No SPOC target products for TIC {args.tic}, sector {args.sector}")
    for kind in ("lc", "tp"):
        product = keys.get((args.cadence, kind))
        if product is not None:
            path = download(*product, HERE / "fits")
            print(path, flush=True)


if __name__ == "__main__":
    main()
