"""Plot the published 2023–24 Kumani emergence and loss on two radar tracks."""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from scipy import ndimage


HERE = Path(__file__).resolve().parent
DATES = (('2023-01-29', '2023-02-10', '2023-03-06', '2024-12-25'),
         ('2023-01-23', '2023-02-04', '2023-02-28', '2024-12-31'))


def main():
    fig, axes = plt.subplots(2, 4, figsize=(10.5, 5.4), constrained_layout=True)
    fig.suptitle('Kumani Bank was bright on both Sentinel-1 tracks after the 2023 emergence',
                 weight='bold', fontsize=15)
    for row, (dates, orbit) in enumerate(zip(DATES, (28, 108), strict=True)):
        for column, date in enumerate(dates):
            with np.load(HERE / 'kumani' / f'{date}-{orbit}.npz') as crop:
                db = ndimage.median_filter(crop['vv_db'], size=3)
            axis = axes[row, column]
            handle = axis.imshow(db, cmap='gray', vmin=-26, vmax=-8)
            axis.set_xticks([])
            axis.set_yticks([])
            axis.set_title(date, fontsize=11)
            if column == 0:
                axis.set_ylabel(f"{('Ascending', 'Descending')[row]}\nTrack {orbit}")
            if column == 3:
                axis.plot([132, 157], [162, 162], linewidth=2.2, color='white')
                axis.text(144.5, 158.5, '250 m', color='white', ha='center', fontsize=7)
    bar = fig.colorbar(handle, ax=axes, fraction=.034, pad=.02)
    bar.set_label('VV backscatter (dB)')
    fig.savefig(HERE / 'kumani-radar-control.png', dpi=170)


if __name__ == '__main__':
    main()
