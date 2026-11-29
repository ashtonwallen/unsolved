import argparse
from concurrent.futures import ThreadPoolExecutor
from itertools import product
import json
from pathlib import Path
import threading

import numpy as np
from numcodecs import get_codec
import requests
from scipy.ndimage import binary_erosion, map_coordinates, uniform_filter
import tifffile


VOLUME = ('https://vesuvius-challenge-open-data.s3.us-east-1.amazonaws.com/'
          'PHerc0125/volumes/20250821151825-9.362um-1.2m-113keV-masked.zarr/0')


def load_mesh(path):
    xyz = np.stack([tifffile.imread(path / f'{axis}.tif') for axis in 'xyz'], axis=-1)
    metadata = json.loads((path / 'meta.json').read_text(encoding='utf-8-sig'))
    if xyz.ndim != 3 or xyz.shape[-1] != 3:
        raise ValueError(f'Invalid mesh shape: {xyz.shape}')
    # tifxyz writes x,y,z. The official CT array is indexed z,y,x.
    return xyz[..., ::-1].copy(), metadata


def choose_center(vertices, coarse_window):
    valid = np.isfinite(vertices.sum(axis=-1)) & (vertices > 0).all(axis=-1)
    good = binary_erosion(valid)
    dv, du = np.gradient(vertices, axis=(0, 1))
    norms = np.linalg.norm(np.stack((du, dv), axis=-1), axis=-2)
    area = np.linalg.norm(np.cross(du, dv), axis=-1)
    sine = area / np.maximum(1e-6, norms[..., 0] * norms[..., 1])
    median_step = np.median(norms[good], axis=0)
    stretch = np.max(np.abs(norms / median_step - 1), axis=-1)
    desirability = good * np.nan_to_num(sine / (1 + 5 * stretch))
    score = uniform_filter(desirability, size=coarse_window, mode='constant')
    half = coarse_window // 2 + 1
    score[:half] = -1
    score[-half:] = -1
    score[:, :half] = -1
    score[:, -half:] = -1
    return np.unravel_index(np.argmax(score), score.shape)


def dense_geometry(vertices, center, height, width, scale):
    mask = np.isfinite(vertices.sum(axis=-1)) & (vertices > 0).all(axis=-1)
    dv, du = np.gradient(vertices, axis=(0, 1))
    # Reversed coordinate storage (zyx) reverses the cross-product sign.
    normals = np.cross(dv, du)
    normals /= np.maximum(np.linalg.norm(normals, axis=-1, keepdims=True), 1e-7)
    y = (np.arange(height, dtype=np.float32) - height // 2) * scale[1] + center[0]
    x = (np.arange(width, dtype=np.float32) - width // 2) * scale[0] + center[1]
    position = np.asarray(np.meshgrid(y, x, indexing='ij'))
    fine_mask = map_coordinates(binary_erosion(mask).astype(np.float32), position, order=1) > 0.999
    fine_points = np.stack([map_coordinates(vertices[..., a], position, order=1) for a in range(3)], axis=-1)
    fine_normals = np.stack([map_coordinates(normals[..., a], position, order=1) for a in range(3)], axis=-1)
    fine_normals /= np.maximum(np.linalg.norm(fine_normals, axis=-1, keepdims=True), 1e-7)
    fine_mask &= np.linalg.norm(fine_normals, axis=-1) > 0.99
    return fine_points, fine_normals, fine_mask


class Volume:
    def __init__(self, url, cache, workers):
        self.url = url.rstrip('/')
        self.cache = cache
        self.cache.mkdir(exist_ok=True, parents=True)
        settings = requests.get(f'{self.url}/.zarray', timeout=40)
        settings.raise_for_status()
        self.meta = settings.json()
        self.chunk_shape = np.array(self.meta['chunks'])
        self.shape = np.array(self.meta['shape'])
        self.dtype = np.dtype(self.meta['dtype'])
        self.codec = get_codec(self.meta['compressor']) if self.meta['compressor'] else None
        self.sessions = threading.local()
        self.pool = ThreadPoolExecutor(max_workers=workers)

    def get(self, index):
        key = '/'.join(map(str, index))
        file = self.cache / key.replace('/', '_')
        if not file.exists():
            if not hasattr(self.sessions, 'http'):
                self.sessions.http = requests.Session()
                adapter = requests.adapters.HTTPAdapter(max_retries=3)
                self.sessions.http.mount('https://', adapter)
            response = self.sessions.http.get(f'{self.url}/{key}', timeout=50)
            if response.status_code == 404:
                file.touch()
            else:
                response.raise_for_status()
                file.write_bytes(response.content)
        data = file.read_bytes()
        if not data:
            return np.full(self.chunk_shape, self.meta['fill_value'], self.dtype)
        if self.codec:
            data = self.codec.decode(data)
        return np.frombuffer(data, dtype=self.dtype).reshape(self.chunk_shape)

    def read(self, lo, hi):
        start = lo // self.chunk_shape
        stop = (hi + self.chunk_shape - 1) // self.chunk_shape
        indexes = list(product(*(range(a, b) for a, b in zip(start, stop))))
        origin = start * self.chunk_shape
        local = np.empty((stop - start) * self.chunk_shape, self.dtype)
        for index, chunk in zip(indexes, self.pool.map(self.get, indexes), strict=True):
            lo_chunk = np.array(index) * self.chunk_shape - origin
            region = tuple(slice(a, a + n) for a, n in zip(lo_chunk, self.chunk_shape))
            local[region] = chunk
        region = tuple(slice(a, b) for a, b in zip(lo - origin, hi - origin))
        return local[region]


def render(volume, points, normals, valid, offsets, tile=128):
    depth, height, width = len(offsets), *valid.shape
    stack = np.zeros((depth, height, width), dtype=volume.dtype)
    for y in range(0, height, tile):
        for x in range(0, width, tile):
            region = np.s_[y:y + tile, x:x + tile]
            mask = valid[region]
            if not np.any(mask):
                continue
            coords = points[region][mask][None] + offsets[:, None, None] * normals[region][mask][None]
            lo = np.maximum(0, np.floor(coords.min(axis=(0, 1))).astype(int))
            hi = np.minimum(volume.shape, np.floor(coords.max(axis=(0, 1))).astype(int) + 2)
            if np.prod(hi - lo) > 192_000_000:
                raise ValueError(f'Warped mesh leads to oversized tile at {y}, {x}')
            crop = volume.read(lo, hi)
            samples = map_coordinates(crop, (coords - lo).transpose(2, 0, 1), order=1)
            stack[(slice(None), *region)][:, mask] = samples
        print(f'Rendered {min(y + tile, height)}/{height} rows', flush=True)
    return stack


def main():
    cli = argparse.ArgumentParser(description='Render a PHerc.125 tifxyz window from the native CT volume.')
    cli.add_argument('segment', type=Path)
    cli.add_argument('output', type=Path)
    cli.add_argument('--size', type=int, default=1024)
    cli.add_argument('--depth', type=int, default=48)
    cli.add_argument('--center', type=float, nargs=2, metavar=('ROW', 'COL'))
    cli.add_argument('--workers', type=int, default=12)
    args = cli.parse_args()
    vertices, metadata = load_mesh(args.segment)
    scale = metadata['scale']
    center = (choose_center(vertices, int(args.size * max(scale)) + 4)
              if args.center is None else args.center)
    size = args.size
    points, normals, mask = dense_geometry(vertices, center, size, size, scale)
    args.output.mkdir(exist_ok=True, parents=True)
    offsets = np.arange(args.depth, dtype=np.float32) - args.depth // 2
    volume = Volume(VOLUME, args.output.parent / 'ct_chunks', args.workers)
    print(f'Sampling {size}×{size} at mesh center {center}, {mask.mean():.1%} valid', flush=True)
    stack = render(volume, points, normals, mask, offsets)
    np.save(args.output / 'surface_full.npy', stack)
    middle = args.depth // 2
    if middle >= 14 and args.depth - middle >= 14:
        np.save(args.output / 'surface28.npy', stack[middle - 14:middle + 14])
    np.save(args.output / 'valid.npy', mask)
    np.savez_compressed(args.output / 'geometry.npz', points_zyx=points, normals_zyx=normals)
    details = {'source_volume': VOLUME, 'source_mesh': str(args.segment), 'mesh_center_yx': list(map(float, center)),
               'scale_um': 9.362, 'depth_offsets_voxels': offsets.tolist(), 'valid_fraction': float(mask.mean()),
               'nonzero_at_midpoint': float((stack[middle] > 0).mean()),
               'center_point_xyz': points[size // 2, size // 2, ::-1].tolist()}
    (args.output / 'provenance.json').write_text(json.dumps(details, indent=2), encoding='utf-8')
    print(json.dumps(details))


if __name__ == '__main__':
    main()
