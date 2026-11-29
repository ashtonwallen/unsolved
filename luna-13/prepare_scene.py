"""Extract the serialized terrain scene from a saved IKI Luna 13 reconstruction page."""

import argparse
import base64
import json
from pathlib import Path
import re


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source",type=Path,help="Local HTML saved from https://engine9.ru/luna13.html")
    args=parser.parse_args()
    html=args.source.read_text(encoding="utf8")
    binary=re.search(r'"main\.bin"\s*:\s*"([a-zA-Z0-9/+=]+)"',html)
    scene=re.search(r'"main\.json"\s*:\s*("(?:\\.|[^"\\])*")',html)
    if not binary or not scene:
        raise SystemExit("The saved HTML lacks the embedded Luna 13 model data.")
    dest=Path(__file__).resolve().parent/"archives"
    dest.mkdir(exist_ok=True)
    value=json.loads(scene.group(1))
    parsed=json.loads(value)
    if not any(o.get("name") == "Luna-13" for o in parsed.get("objects",[])):
        raise SystemExit("The scene does not contain Luna 13.")
    (dest/"iki-main.json").write_text(value,encoding="utf8")
    (dest/"iki-main.bin").write_bytes(base64.b64decode(binary.group(1),validate=True))
    print(f"Scene data extracted to {dest}")


if __name__ == "__main__":
    main()
