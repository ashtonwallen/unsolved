from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

from render_target import VOLUME, Volume


def main():
    here = Path(__file__).parent
    downsample = 4
    volume = Volume(VOLUME[:-1] + '2', here / 'preview_chunks', 16)
    x0, y0, x1, y1 = 1600, 2500, 7000, 6600
    z_values = [11500, 12500, 13500, 14500, 15500, 16500]
    canvas = Image.new('RGB', (1180, 3 * 480), 'white')
    draw = ImageDraw.Draw(canvas)
    for i, z in enumerate(z_values):
        lo = np.array([z, y0, x0]) // downsample
        hi = np.array([z + downsample, y1, x1]) // downsample
        image = volume.read(lo, hi)[0]
        dark, bright = np.percentile(image[image > 0], [1, 99])
        image = np.uint8(np.clip((image.astype(float) - dark) / (bright - dark), 0, 1) * 255)
        image = Image.fromarray(image).resize((550, 415))
        left, top = i % 2 * 585 + 22, i // 2 * 480 + 23
        canvas.paste(image.convert('RGB'), (left, top))
        draw.text((left, top - 18), f'z = {z:,} | x {x0}–{x1} | y {y0}–{y1}', fill='black')
        for x in [2000, 3000, 4000, 5000, 6000, 7000]:
            xx = left + (x - x0) * 550 / (x1 - x0)
            draw.text((xx - 10, top + 421), str(x), fill='black')
        for y in [3000, 4000, 5000, 6000]:
            yy = top + (y - y0) * 415 / (y1 - y0)
            draw.text((left - 20, yy), str(y // 1000) + 'k', fill='black')
        print(z, image.size, (dark, bright), flush=True)
    canvas.save(here / 'pherc125_axial_preview.png')


if __name__ == '__main__':
    main()
