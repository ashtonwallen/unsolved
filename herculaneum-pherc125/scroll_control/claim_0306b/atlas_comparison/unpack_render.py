"""Convert the public Atlas CT renders into native uint8 arrays."""

import hashlib
import json
from pathlib import Path
import tarfile

import numpy as np
from numcodecs import get_codec


HERE = Path(__file__).resolve().parent
SOURCE = ("https://huggingface.co/datasets/rodriguescarson/eligible-scroll-atlas-renders/resolve/"
          "33b4fc81f13a32332b179bf8c34f42ec3cfe7589")
PINS = {
    "PHerc0358_z11280_w020": "fc1cad3aa955979a98b0bb0bc50eb721d50c861efe17b79cd973017eb9bc81fc",
    "PHerc0813_z12496_w060": "21f86fa0b44baf14442726ab4da36e21f826c47e2e4c9cbec3939d2f77632aa4",
}


def unpack(stem, checksum):
    file = HERE / f"{stem}.tar"
    with file.open("rb") as handle:
        if hashlib.file_digest(handle, "sha256").hexdigest() != checksum:
            raise ValueError(f"Atlas download does not match released checksum: {stem}")
    with tarfile.open(file) as archive:
        names = archive.getnames()
        meta_path, = [name for name in names if name.endswith("/0/.zarray")]
        array_path = meta_path.removesuffix(".zarray")
        metadata = json.load(archive.extractfile(meta_path))
        shape, chunks = tuple(metadata["shape"]), tuple(metadata["chunks"])
        depth, dy, dx = chunks
        assert depth == shape[0] == 31 and metadata["dtype"] == "|u1"
        codec = get_codec(metadata["compressor"])
        output = np.zeros(shape, dtype=np.uint8)
        for name in names:
            relative = name.removeprefix(array_path)
            components = relative.split("/")
            if len(components) != 3 or not all(s.isdecimal() for s in components):
                continue
            iz, iy, ix = map(int, components)
            assert iz == 0
            y, x = iy * dy, ix * dx
            sy, sx = min(dy, shape[1] - y), min(dx, shape[2] - x)
            part = np.frombuffer(codec.decode(archive.extractfile(name).read()), dtype=np.uint8).reshape(chunks)
            output[:, y:y + sy, x:x + sx] = part[:, :sy, :sx]
    valid = np.count_nonzero(output, axis=0) >= depth // 2
    np.save(HERE / f"{stem}_ct.npy", output)
    np.save(HERE / f"{stem}_valid.npy", valid)
    folder = stem.replace("_", "/", 1)
    facts = {"source": f"{SOURCE}/{folder}/surface-volumes.tar", "array": array_path,
             "archive_sha256": checksum, "shape_zyx": shape, "center_layer": 15,
             "voxel_um": 9.362, "valid_fraction": float(valid.mean())}
    (HERE / f"{stem}_provenance.json").write_text(json.dumps(facts, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(facts))


if __name__ == "__main__":
    for sample, digest in PINS.items():
        unpack(sample, digest)
