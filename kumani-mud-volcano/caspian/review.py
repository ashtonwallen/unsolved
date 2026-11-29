"""Show the visible image and the spectral detections for selected passes."""

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import rasterio
from rasterio.enums import Resampling

from screen import pixels


def panel(path, item):
    with np.load(path) as image:
        transform = rasterio.Affine(*image['transform'])
        crs = int(image['crs'])
        shade, land = pixels(image)
        bounds = rasterio.transform.array_bounds(*shade.shape, transform)
    with rasterio.Env(GDAL_DISABLE_READDIR_ON_OPEN='EMPTY_DIR', GDAL_HTTP_TIMEOUT='20'):
        with rasterio.open(item['assets']['visual']['href']) as source:
            if source.crs.to_epsg() != crs:
                raise ValueError(f'Unexpected CRS for {path.stem}')
            rgb = source.read((1, 2, 3), window=source.window(*bounds),
                              out_shape=(3, *shade.shape), resampling=Resampling.nearest)
    width_km = (bounds[2] - bounds[0]) / 1000
    height_km = (bounds[3] - bounds[1]) / 1000
    extent = (-width_km / 2, width_km / 2, -height_km / 2, height_km / 2)
    return np.moveaxis(rgb, 0, -1), shade, land, extent


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('directory', type=Path)
    parser.add_argument('output', type=Path)
    parser.add_argument('dates', nargs='+')
    args = parser.parse_args()

    catalog = json.loads((args.directory / 'catalog.json').read_text(encoding='utf-8'))
    items = {item['id']: item for item in catalog}
    count = len(args.dates)
    figure, axes = plt.subplots(2, count, figsize=(3.3 * count, 6.05), squeeze=False)
    for column, day in enumerate(args.dates):
        paths = sorted(args.directory.glob(f'*_{day.replace("-", "")}_*.npz'))
        if not paths:
            raise ValueError(f'No downloaded frame for {day}')
        path = paths[0]
        rgb, clear, land, extent = panel(path, items[path.stem])
        axes[0, column].imshow(rgb, extent=extent)
        axes[0, column].set_title(day)
        axes[1, column].imshow(rgb, extent=extent, alpha=.63)
        overlay = np.zeros((*clear.shape, 4))
        overlay[land] = (.95, .65, .04, .8)
        overlay[~clear] = (.9, .9, .9, .5)
        axes[1, column].imshow(overlay, extent=extent)
        for ax in axes[:, column]:
            ax.tick_params(labelbottom=False, labelleft=False, length=0)
            ax.set_aspect('equal')
        axes[0, column].plot([extent[0] + .10, extent[0] + .60], [extent[2] + .09] * 2,
                             color='white', linewidth=2)
        axes[0, column].text(extent[0] + .10, extent[2] + .13, '500 m',
                             color='white', fontsize=8)
    axes[0, 0].set_ylabel('True color')
    axes[1, 0].set_ylabel('Spectral detections in yellow')
    figure.tight_layout()
    figure.savefig(args.output, dpi=175, bbox_inches='tight')


if __name__ == '__main__':
    main()
