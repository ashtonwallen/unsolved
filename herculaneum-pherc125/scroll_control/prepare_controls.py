"""Prepare documented pixel-aligned PHerc0841 benchmarks from public data."""

import argparse
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
from urllib.request import urlopen

import numpy as np
import tifffile


ROOT = Path(__file__).resolve().parent
BUCKET = 'https://huggingface.co/buckets/scrollprize/datasets/resolve/ink/841/w00'


def save_control(directory, ct, ink, valid, metadata):
    directory.mkdir(parents=True, exist_ok=True)
    assert ct.ndim == 3 and ct.shape[1:] == ink.shape == valid.shape
    assert ct.dtype in (np.uint8, np.uint16)
    assert np.all(ink <= valid)
    np.save(directory / 'ct.npy', ct)
    np.save(directory / 'ink.npy', ink.astype(np.uint8))
    np.save(directory / 'valid.npy', valid.astype(np.uint8))
    metadata.update({
        'array_order': 'depth,row,column',
        'ct_shape': list(ct.shape),
        'ct_dtype': str(ct.dtype),
        'ct_nonzero_pixels': int(np.count_nonzero(ct)),
        'ink_pixels': int(ink.sum()),
        'valid_pixels': int(valid.sum()),
        'blank_pixels': int(valid.sum() - ink.sum()),
    })
    (directory / 'metadata.json').write_text(json.dumps(metadata, indent=2) + '\n', encoding='utf-8')
    print(f"{directory.name}: {ct.shape}, {ink.sum()} ink, {valid.sum() - ink.sum()} verified background", flush=True)


def native_controls():
    """Produce a 9.366 μm benchmark from Donor Studio's native CT renders."""
    source = ROOT / '841_native'
    volume = np.load(source / 'ct-tiles.npy', mmap_mode='r')
    labels = np.load(source / 'labels.npy', mmap_mode='r')
    locations = np.load(source / 'tiles.npy')
    details = json.loads((source / 'render.json').read_text())
    selection = json.loads((source / 'selection.json').read_text())
    tile_width = volume.shape[1]
    for tile_index, (y, x) in enumerate(locations):
        window = labels[y:y + tile_width, x:x + tile_width]
        window = np.pad(window, ((0, tile_width - window.shape[0]), (0, tile_width - window.shape[1])))
        ct = np.moveaxis(volume[tile_index], -1, 0)
        save_control(
            ROOT / f'native_tile_{tile_index:02}', ct, window == 2, window > 0,
            {
                'scroll': 'PHerc0841',
                'segment': selection['id'],
                'tile_index': tile_index,
                'segment_pixel_origin_yx': [int(y), int(x)],
                'label_origin': selection['label_provenance'],
                'raw_label_classes': {'0': 'unknown', '1': 'background', '2': 'ink'},
                'source_repository': 'https://huggingface.co/datasets/paranke/vesuvius-814-841-9b-studio-training-data',
                'source_recipe': details['recipe'],
                'holdout_limit': 'PHerc0841 excluded from ScrollPrize ink_9um training. This tile was used in training donor Studio models.',
            },
        )


def best_windows(labels, supervision, validation, side):
    step = 256
    choices = []
    for y in range(0, labels.shape[0] - side + 1, step):
        for x in range(0, labels.shape[1] - side + 1, step):
            window = np.s_[y:y + side, x:x + side]
            known = (supervision[window] != 0) & (validation[window] != 0)
            n_ink = np.count_nonzero(known & (labels[window] != 0))
            n_blank = np.count_nonzero(known) - n_ink
            choices.append((min(n_ink, n_blank // 2), n_ink, n_blank, y, x))
    return sorted(choices, reverse=True)


def load_chunk(iy, ix):
    path = f'w00.zarr/2/0.{iy}.{ix}'
    with urlopen(f'{BUCKET}/{path}', timeout=45) as response:
        raw = response.read()
    if len(raw) != 17 * 128 * 128:
        raise ValueError(f'Unexpected chunk size for {path}: {len(raw)}')
    return iy, ix, np.frombuffer(raw, dtype=np.uint8).reshape(17, 128, 128)


def downsample_w00():
    """Use a 4× physical approximation from the same official 2.403 μm render axes."""
    source = ROOT / '841_w00'
    labels = tifffile.imread(source / 'w00_inklabels_v2.tif')
    supervision = tifffile.imread(source / 'w00_supervision_mask_v2.tif')
    validation = tifffile.imread(source / 'w00_validation_mask_v2.tif')
    high_side = 2048
    ranked = best_windows(labels, supervision, validation, high_side)
    _, n_ink, n_blank, y0, x0 = ranked[0]
    print(f'w00 high-resolution crop at y={y0}, x={x0}: {n_ink} ink and {n_blank} background', flush=True)
    side = high_side // 4
    y, x = y0 // 4, x0 // 4
    region = np.s_[y0:y0 + high_side, x0:x0 + high_side]
    known = (supervision[region] != 0) & (validation[region] != 0)
    ink = (labels[region] != 0) & known
    ink_coverage = ink.reshape(side, 4, side, 4).sum((1, 3))
    blank_coverage = (known & ~ink).reshape(side, 4, side, 4).sum((1, 3))
    positive = (ink_coverage >= 12) & (blank_coverage == 0)
    negative = (blank_coverage >= 12) & (ink_coverage == 0)
    assert positive.any() and negative.any()

    start_y, end_y = y // 128, (y + side - 1) // 128 + 1
    start_x, end_x = x // 128, (x + side - 1) // 128 + 1
    combined = np.zeros((17, (end_y - start_y) * 128, (end_x - start_x) * 128), dtype=np.uint8)
    coordinates = [(iy, ix) for iy in range(start_y, end_y) for ix in range(start_x, end_x)]
    with ThreadPoolExecutor(max_workers=6) as executor:
        for iy, ix, chunk in executor.map(lambda pair: load_chunk(*pair), coordinates):
            row, col = (iy - start_y) * 128, (ix - start_x) * 128
            combined[:, row:row + 128, col:col + 128] = chunk
    oy, ox = y - start_y * 128, x - start_x * 128
    ct = combined[:, oy:oy + side, ox:ox + side].copy()
    save_control(
        ROOT / 'official_w00_holdout', ct, positive, positive | negative,
        {
            'scroll': 'PHerc0841',
            'segment': 'w00',
            'bucket_directory': BUCKET,
            'official_data_browser': 'https://scrollprize.org/data_browser/PHerc0841',
            'ct_source': 'Official w00 Zarr pyramid level 2 derived from the 2.403 µm scan (not the independent 9.366 µm scan)',
            'high_resolution_crop_yxhw': [y0, x0, high_side, high_side],
            'nominal_spacing_um': 9.612,
            'label_rule': 'Published v2 validation AND supervision. Ink/blank if 12/16 unanimous supervised source pixels; other pixels omitted.',
            'holdout_limit': '841 excluded from ScrollPrize ink_9um training; this crop is not guaranteed held out by unrelated models.',
            'calibration_limit': 'Official Zarr level 2 spatial/depth downsampling must not be confused with the separate native 9.366 µm experiment.',
        },
    )


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('which', choices=('native', 'official'))
    arguments = parser.parse_args()
    (native_controls if arguments.which == 'native' else downsample_w00)()
